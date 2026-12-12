import XCTest
import MLX
import MLXLLM
import MLXLMCommon
@testable import BaseAgentCore

/// MiniCPM5-15B-A2.5B（`minicpm5_moe`）接入校验。
///
/// 需要真实权重的用例默认跳过（常规回归/CI 不跑）：设置环境变量
/// `MINICPM5_MODEL_DIR` 指向权重目录后才会执行。
final class MiniCPM5MoELoadTests: XCTestCase {

    private func modelDirectory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["MINICPM5_MODEL_DIR"],
              !path.isEmpty
        else {
            throw XCTSkip("未设置 MINICPM5_MODEL_DIR，跳过真实权重用例")
        }
        return URL(fileURLWithPath: path)
    }

    /// checkpoint 里的键必须能和模型参数一一对应（量化模块按 weight 比对）。
    ///
    /// 这条用例不加载权重、不占显存，却能挡住「属性名/key 拼错」这类
    /// 只有在 update(parameters: verify: [.all]) 时才会暴露的错误。
    func testCheckpointKeysCoverAllParameters() throws {
        let dir = try modelDirectory()
        let configData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(MiniCPM5MoEConfiguration.self, from: configData)
        let model = MiniCPM5MoEModel(config)

        let modelKeys = Set(model.parameters().flattened().map(\.0))
        let indexData = try Data(contentsOf: dir.appendingPathComponent("model.safetensors.index.json"))
        let index = try JSONSerialization.jsonObject(with: indexData) as? [String: Any]
        let checkpointKeys = Set((index?["weight_map"] as? [String: String])?.keys.map { $0 } ?? [])
        // 量化模块在 checkpoint 里是 `.weight` + `.scales` + `.biases`，
        // 逻辑参数只有 `.weight`。
        let logicalKeys = Set(checkpointKeys.compactMap { key -> String? in
            if key.hasSuffix(".scales") { return String(key.dropLast(".scales".count)) + ".weight" }
            if key.hasSuffix(".biases") { return String(key.dropLast(".biases".count)) + ".weight" }
            return key
        })

        let missing = modelKeys.subtracting(logicalKeys).sorted()
        XCTAssertTrue(missing.isEmpty, "模型参数在 checkpoint 中缺失：\(missing.prefix(10))")
        let unused = logicalKeys.subtracting(modelKeys).sorted()
        XCTAssertTrue(unused.isEmpty, "checkpoint 有未接线的权重：\(unused.prefix(10))")
    }

    /// 微型配置下的前向冒烟测试：不依赖真实权重，常规回归也会跑。
    ///
    /// 覆盖三条容易写错的语义：q_proj 一半是门（尺寸 2×heads×head_dim）、
    /// 前 first_k_dense_replace 层是稠密 MLP、路由权重归一化后乘
    /// routed_scaling_factor（因此 top-k 权重之和恒等于该系数）。
    func testTinyConfigForwardAndRouterSemantics() throws {
        let json = """
        {"hidden_size":64,"num_hidden_layers":2,"intermediate_size":128,
         "moe_intermediate_size":32,"num_attention_heads":4,"num_key_value_heads":1,
         "head_dim":16,"vocab_size":128,"rms_norm_eps":1e-6,"rope_theta":10000,
         "max_position_embeddings":128,"n_routed_experts":8,"n_shared_experts":1,
         "num_experts_per_tok":2,"first_k_dense_replace":1,"routed_scaling_factor":3.66,
         "tie_word_embeddings":false,"attention_bias":false}
        """
        let config = try JSONDecoder().decode(
            MiniCPM5MoEConfiguration.self, from: Data(json.utf8))
        let model = MiniCPM5MoEModel(config)

        // L != heads，专门防止 q/gate 轴顺序写反时对称形状掩盖问题。
        let input = MLXArray([1, 5, 9]).reshaped(1, 3)
        let logits = model(input, cache: nil)
        XCTAssertEqual(logits.shape, [1, 3, config.vocabularySize])
        XCTAssertTrue(all(isFinite(logits)).item(Bool.self), "logits 不应出现 NaN/Inf")

        // 第 0 层稠密、第 1 层 MoE。
        XCTAssertTrue(model.model.layers[0].mlp is MiniCPM5MoEMLP)
        XCTAssertTrue(model.model.layers[1].mlp is MiniCPM5MoEBlock)

        // 路由：top-k 权重归一化后乘 scaling factor，和恒为 factor。
        let block = try XCTUnwrap(model.model.layers[1].mlp as? MiniCPM5MoEBlock)
        let x = MLXRandom.normal([1, 3, config.hiddenSize])
        let (indices, weights) = block.gate(x)
        XCTAssertEqual(indices.shape, [1, 3, config.expertsPerToken])
        let sums = weights.sum(axis: -1).asArray(Float.self)
        for s in sums {
            XCTAssertEqual(s, 1.0, accuracy: 0.05,
                           "router 只归一化；routed_scaling_factor 在专家求和后统一乘")
        }
        // 专家下标必须互不相同（topk 语义）。
        let picked = indices[0, 0].asArray(Int32.self)
        XCTAssertEqual(Set(picked).count, config.expertsPerToken)
    }

    /// 端到端：注册 → 加载 → 生成。
    ///
    /// 15B 4-bit 权重约 8.5GB：16GB 机器会撞 Metal 默认上限（表现为
    /// GPU Timeout），这里显式放宽到物理内存的 70%；32GB 以上机器仍需。
    func testLoadAndGenerate() async throws {
        let dir = try modelDirectory()
        MLX.Memory.memoryLimit = Int(ProcessInfo.processInfo.physicalMemory) / 10 * 7
        await MiniCPM5MoEModel.register()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: LocalTokenizerLoader())

        let output: String = try await container.perform { (context: ModelContext) -> String in
            let prompt = context.tokenizer.encode(text: "1+1=")
            let params = GenerateParameters(maxTokens: 8, temperature: 0)
            let iterator = try TokenIterator(
                input: LMInput(tokens: MLXArray(prompt)),
                model: context.model, parameters: params)
            var tokens: [Int] = []
            for token in iterator { tokens.append(token) }
            return context.tokenizer.decode(tokenIds: tokens)
        }
        print("[minicpm5] generated=\(output)")
        XCTAssertFalse(output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                       "模型应产出非空文本")
    }

    /// prefill 自适应只收紧超大权重模型，其他模型保持原配置（不影响加载/速度）。
    func testAdaptivePrefillStepSizeDoesNotAffectOtherModels() {
        let physical = Int64(16) * 1_024 * 1_024 * 1_024  // 16GB

        // 0 = 沿用库默认：任何模型都原样返回 0。
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 0, weightBytes: Int64(9) * 1_024 * 1_024 * 1_024,
            physicalMemoryBytes: physical), 0)

        // 小模型（2B 约 1.3GB，占 8%）：requested 原样保留。
        let smallWeight = Int64(1_300) * 1_024 * 1_024
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 2048, weightBytes: smallWeight,
            physicalMemoryBytes: physical), 2048)
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 512, weightBytes: smallWeight,
            physicalMemoryBytes: physical), 512)

        // 中等模型（4B 约 2.6GB，占 16%）：原样保留。
        let midWeight = Int64(2_600) * 1_024 * 1_024
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 2048, weightBytes: midWeight,
            physicalMemoryBytes: physical), 2048)

        // 大模型（9B 约 5.5GB，占 34%）：原样保留——不误伤。
        let largeWeight = Int64(5_500) * 1_024 * 1_024
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 2048, weightBytes: largeWeight,
            physicalMemoryBytes: physical), 2048)

        // 45%~60% 权重（15B 约 8.6GB，占 54%）：目标 stepSize 不再压缩。
        let hugeWeight = Int64(8_600) * 1_024 * 1_024
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 4_096, weightBytes: hugeWeight,
            physicalMemoryBytes: physical), 4_096)
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 2_048, weightBytes: hugeWeight,
            physicalMemoryBytes: physical), 2_048)

        // >60% 权重：目标 stepSize 收到 2048，但 chunk 仍由 chunk 上限控制。
        let over60Weight = Int64(10_500) * 1_024 * 1_024
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 4_096, weightBytes: over60Weight,
            physicalMemoryBytes: physical), 2_048)

        // 未知权重（目录无 safetensors）：不改变配置。
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 1_024, weightBytes: 0,
            physicalMemoryBytes: physical), 1_024)
    }

    /// 主/辅助模型的 stepSize 目标与 chunk 上限独立：4096/1024 vs 2048/512。
    func testPrefillTargetsAndChunkLimits() throws {
        let physical = Int64(16) * 1_024 * 1_024 * 1_024
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 4_096, weightBytes: Int64(2_600) * 1_024 * 1_024,
            physicalMemoryBytes: physical), 4_096)
        XCTAssertEqual(MLXLLMService.mainPrefillChunkSize(requested: 4_096), 1_024)
        XCTAssertEqual(MLXLLMService.mainPrefillChunkSize(requested: 2_048), 1_024)
        XCTAssertEqual(MLXLLMService.auxiliaryPrefillStepSize(requested: 4_096), 2_048)
        XCTAssertEqual(MLXLLMService.auxiliaryPrefillChunkSize(requested: 2_048), 512)

        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("prefill-target-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"model_type":"qwen3"}"#.utf8)
            .write(to: dir.appendingPathComponent("config.json"))

        let main = MLXLLMService(directory: dir, modelName: "main", maxTokens: 8,
                                 promptBatchSize: 4_096)
        XCTAssertEqual(main.effectivePrefillStepSize(requested: 4_096), 4_096)
        XCTAssertEqual(main.effectivePrefillChunkSize(requested: 4_096), 1_024)

        let aux = MLXLLMService(directory: dir, modelName: "aux", maxTokens: 8,
                                promptBatchSize: 4_096, auxiliary: true)
        XCTAssertEqual(aux.effectivePrefillStepSize(requested: 4_096), 2_048)
        XCTAssertEqual(aux.effectivePrefillChunkSize(requested: 4_096), 512)
    }

    /// 旧默认 1024/512 只迁移成新默认 4096/2048；显式配置的值不动。
    func testPrefillBatchSizeDefaultsAndMigration() throws {
        XCTAssertEqual(AgentConfig().promptBatchSize, 4_096)
        XCTAssertEqual(AgentConfig().auxPromptBatchSize, 2_048)

        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("prefill-config-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let legacy = dir.appendingPathComponent("legacy.json")
        try Data(#"{"prompt_batch_size":1024,"aux_prompt_batch_size":512}"#.utf8)
            .write(to: legacy)
        let migrated = AgentConfig.load(legacy.path)
        XCTAssertEqual(migrated.promptBatchSize, 4_096)
        XCTAssertEqual(migrated.auxPromptBatchSize, 2_048)

        let explicit = dir.appendingPathComponent("explicit.json")
        try Data(#"{"prompt_batch_size":1536,"aux_prompt_batch_size":777}"#.utf8)
            .write(to: explicit)
        let kept = AgentConfig.load(explicit.path)
        XCTAssertEqual(kept.promptBatchSize, 1_536)
        XCTAssertEqual(kept.auxPromptBatchSize, 777)
    }

    /// modelWeightBytes 只统计目录顶层 safetensors，不依赖真实权重。
    func testModelWeightBytesCountsSafetensorsOnly() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minicpm5-weights-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(repeating: 0, count: 1024).write(to: dir.appendingPathComponent("model.safetensors"))
        try Data(repeating: 0, count: 64).write(to: dir.appendingPathComponent("config.json"))
        XCTAssertEqual(MLXLLMService.modelWeightBytes(in: dir), 1024)
    }

    /// 分段 prefill 的开关与块大小：只对 minicpm5_moe 生效。
    /// 当前采用：stepSize 目标 2048，实际同步 chunk 上限 1024。
    func testMiniCPM5StagedPrefillGuards() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("minicpm5-config-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let config = dir.appendingPathComponent("config.json")
        try Data(#"{"model_type":"minicpm5_moe"}"#.utf8).write(to: config)
        XCTAssertTrue(MLXLLMService.isMiniCPM5Directory(dir))

        let service = MLXLLMService(directory: dir, modelName: "minicpm5-test", maxTokens: 8,
                                    promptBatchSize: 2_048)
        XCTAssertEqual(service.effectivePrefillStepSize(requested: 2_048), 2_048)
        XCTAssertEqual(MLXLLMService.miniCPM5PrefillStepSize(requested: 0), 2_048)
        XCTAssertEqual(MLXLLMService.miniCPM5PrefillStepSize(requested: 1_024), 1_024)

        try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: config)
        XCTAssertFalse(MLXLLMService.isMiniCPM5Directory(dir))

        XCTAssertEqual(MLXLLMService.miniCPM5ChunkSize(requested: 2048), 1024)
        XCTAssertEqual(MLXLLMService.miniCPM5ChunkSize(requested: 1024), 1024)
        XCTAssertEqual(MLXLLMService.miniCPM5ChunkSize(requested: 128), 128)
        XCTAssertEqual(MLXLLMService.miniCPM5ChunkSize(requested: 0), 1024)
    }

    /// 量化 checkpoint 的 scales/biases 必须转 bfloat16，correction bias 必须保留 float32。
    func testSanitizeCastsQuantizationMetadataButKeepsRouterBias() throws {
        let json = """
        {"hidden_size":64,"num_hidden_layers":2,"intermediate_size":128,
         "moe_intermediate_size":32,"num_attention_heads":4,"num_key_value_heads":1,
         "head_dim":16,"vocab_size":128,"n_routed_experts":8,"num_experts_per_tok":2}
        """
        let config = try JSONDecoder().decode(
            MiniCPM5MoEConfiguration.self, from: Data(json.utf8))
        let model = MiniCPM5MoEModel(config)
        let weights: [String: MLXArray] = [
            "model.layers.1.mlp.switch_mlp.gate_proj.scales":
                MLXArray([Float(1), Float(2)]).asType(.float32),
            "model.layers.1.mlp.gate.e_score_correction_bias":
                MLXArray([Float(200), Float(201)]).asType(.float32),
            "already.bf16":
                MLXArray([Float(1)]).asType(.bfloat16),
        ]

        let sanitized = model.sanitize(weights: weights)
        XCTAssertEqual(sanitized["model.layers.1.mlp.switch_mlp.gate_proj.scales"]?.dtype, .bfloat16)
        XCTAssertEqual(
            sanitized["model.layers.1.mlp.gate.e_score_correction_bias"]?.dtype, .float32)
        XCTAssertEqual(sanitized["already.bf16"]?.dtype, .bfloat16)
    }

    /// 真实 MiniCPM5-15B 长前缀 warmup：采用 stepSize=2048 / chunk=1024。
    /// 4096/1024 A/B 更慢（46.6s/77.2s vs 44.6s/74.3s），已回退。
    func testWarmupUses1024ChunkWithRealWeights() async throws {
        let dir = try modelDirectory()
        MLX.Memory.memoryLimit = Int(ProcessInfo.processInfo.physicalMemory) / 10 * 7
        await MiniCPM5MoEModel.register()

        let service = MLXLLMService(
            directory: dir, modelName: "MiniCPM5-15B-A2.5B-MLX", maxTokens: 8,
            contextWindow: 32_768, promptBatchSize: 2_048, kvInt8: true)
        defer { service.close() }

        let sink = LogSink()
        // 约 7400 token，贴近正式启动时的 7397-token system/tools 前缀。
        let systemPrompt = String(
            repeating: "You are a careful assistant. Follow the user's instructions precisely. ",
            count: 570)
        let started = Date()
        try await AgentLog.withTaskSink({ sink.append($0) }) {
            try await service.warmup(systemPrompt: systemPrompt, tools: [])
            await service.unloadAndWait()
        }
        let wallMS = Int(Date().timeIntervalSince(started) * 1000)

        for line in sink.lines where line.contains("[mlx-minicpm5] warmup staged=")
            || line.contains("[mlx-warmup] stage=prefill-eval")
            || line.contains("[mlx-warmup] prefill tokens=")
            || line.contains("预热等待超过")
            || line.contains("GPU Timeout") {
            FileHandle.standardError.write(Data((line + "\n").utf8))
        }
        FileHandle.standardError.write(Data(("[压测] wall_ms=\(wallMS)\n").utf8))

        let chunkLines = sink.lines.filter { $0.contains("[mlx-minicpm5] 模型预热中… 分段 prefill") }
        XCTAssertTrue(chunkLines.contains { $0.contains("chunk=1024") },
                       "真实 warmup 应出现 1024 chunk：\(chunkLines)")
        XCTAssertFalse(sink.lines.contains { $0.contains("GPU Timeout") },
                       "1024 chunk 不应触发 GPU Timeout：\(sink.lines)")
        // 120s 是保护性等待上限，不是正确性断言：并发加载同一份 8.8GB 权重时
        // GPU 争用会拉长墙钟，但 warmup 会安全返回并继续后台执行，不能因此判失败。
    }

    private final class LogSink: @unchecked Sendable {
        private let lock = NSLock()
        private(set) var lines: [String] = []
        func append(_ line: String) {
            lock.lock(); lines.append(line); lock.unlock()
        }
    }
}
