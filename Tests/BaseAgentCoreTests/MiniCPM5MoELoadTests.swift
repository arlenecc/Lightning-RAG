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

        let input = MLXArray([1, 5, 9, 12]).reshaped(1, 4)
        let logits = model(input, cache: nil)
        XCTAssertEqual(logits.shape, [1, 4, config.vocabularySize])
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
            XCTAssertEqual(s, config.routedScalingFactor, accuracy: 0.05,
                           "top-k 权重应归一化后乘 routed_scaling_factor")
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

        // 超大 MoE（15B 约 8.6GB，占 54%）：收紧到 512。
        let hugeWeight = Int64(8_600) * 1_024 * 1_024
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 2048, weightBytes: hugeWeight,
            physicalMemoryBytes: physical), 512)
        // 已经是最优的小 stepSize 不再收紧（256 < 512，保持 256）。
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 256, weightBytes: hugeWeight,
            physicalMemoryBytes: physical), 256)

        // 未知权重（目录无 safetensors）：不改变配置。
        XCTAssertEqual(MLXLLMService.adaptivePrefillStepSize(
            requested: 1024, weightBytes: 0,
            physicalMemoryBytes: physical), 1024)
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
}
