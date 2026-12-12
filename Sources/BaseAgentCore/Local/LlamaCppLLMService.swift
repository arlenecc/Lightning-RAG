import Foundation
import llama

/// 进程内 GGUF 主/辅 LLM。权重与 KV cache 常驻，不启动任何子进程。
public final class LlamaCppLLMService: LLMService, PreloadableLLMService,
                                       WarmupLLMService, ClosableLLMService,
                                       KVCacheInvalidating, @unchecked Sendable {
    public let identifier: String
    public let modelPath: String
    public let contextWindow: Int
    public let supportsTools = true

    private let maxTokens: Int
    private let topP: Double
    private let minP: Double
    private let topK: Int
    private let repetitionPenalty: Double
    private let enableThinking: Bool
    private let gpuLayers: Int
    /// 多模态投影文件（mmproj）。非空时以 mtmd 加载视觉能力，
    /// 聊天消息携带图像时走多模态 prefill。
    private let mmprojPath: String?
    /// 跨轮 KV/前缀复用开关（llm_kv_reuse）。关闭时每轮全量重建，
    /// 与 MLX 后端对齐。
    private let kvReuse: Bool
    /// KV cache int8 量化（ggml q8_0），KV 内存约减半。
    private let kvInt8: Bool
    /// 是否让 llama.cpp 强制启用 Flash Attention（可与 q8_0 KV 叠加）。
    private let flashAttention: Bool
    /// 工具调用 lazy grammar 开关（配置 guidedToolArguments）。
    private let guidedToolArguments: Bool

    /// 前缀 KV 快照上限：与 MLXLLMService.warmupSnapshotMaxTokens 对齐。
    /// 实测 system+13 工具前缀 8387 token，旧的 8192 会让 GGUF 跳过快照，
    /// 折叠/清空后只能重跑整段 prefill。
    private static let prefixSnapshotMaxTokens = 10_240
    /// 预热进度回调（UI 状态栏）。
    private var warmupProgressHandler: (@Sendable (String) -> Void)?

    public func setWarmupProgressHandler(_ handler: (@Sendable (String) -> Void)?) {
        lock.lock()
        warmupProgressHandler = handler
        lock.unlock()
    }

    private let gate = AsyncGate()
    private let lock = NSLock()
    private var loaded: Loaded?
    private var loadFailure: Error?
    private var cachedTokens: [llama_token] = []
    private var cachedToolsKey: String?
    /// 工具轮/长 assistant 轮的“消息边界续写”凭据。
    /// cachedTokens 在生成收尾时是 prompt + 本轮生成 token（KV 同样停在这里），
    /// 其中 assistant 原始输出与下一轮重新渲染的消息不会逐 token 相同，
    /// 所以不能靠 token 公共前缀/stale 长度判断是否可复用。
    /// 这里记录上一轮 prompt 的消息前缀签名 + 工具签名；下一轮只要该前缀
    /// 未变、新增消息都是 user/tool，就按消息边界追加增量，避免整段 prefill。
    private var cachedPromptSignature: String?
    private var cachedAssistantToolSignature: String?
    private var cachedEndsAtAssistant = false
    /// 上次成功预热的前缀签名。GGUF 无法像 MLX 那样复制 KV 快照，折叠后
    /// 必须重新 prefill 前缀；但缓存仍完好时的重复 warmup（配置切换/重复
    /// 调用）不该再算一遍整段 7k token。
    private var warmupSystemPrompt: String?
    private var warmupToolsKey: String?
    private var warmupTokens: [llama_token] = []
    /// 预热前缀的 KV 状态快照（`llama_state_seq_*`）。
    ///
    /// GGUF 无法像 MLX 那样复制 KV 对象，但可以把整个序列状态存成字节。
    /// 隔离请求（知识图谱抽取）每片 system 前缀相同，恢复快照后只需
    /// prefill 切片正文；混合 SSM（无法按位置裁剪）同样适用。
    private var warmupStateData: Data?
    /// 主对话专用的 system+tools 前缀状态快照（与 isolated 的 warmupStateData 分离，
    /// 避免两类请求交替时互相顶掉）。折叠/取消调用 invalidateKVCache() 时**不清**，
    /// 下一轮 rebuild 可恢复，省掉 7~8k token 的整段 prefill。
    private var mainPrefixStateData: Data?
    private var mainPrefixTokens: [llama_token] = []
    private var mainPrefixSignature = ""
    /// `llama_memory_seq_rm` 是否可用。llama.h 明确：partial sequence 裁剪
    /// 在 hybrid/recurrent memory 上会返回 false（只有删除整个序列才保证
    /// 成功）。Qwen3.5 等混合 SSM 模型因此每轮生成后的 `trim` 都会走到
    /// 这里；旧实现直接整段重建（实测 7~8k token prefill 需 7~8s）。
    /// 现在失败后改走消息级增量 append（不重渲染 assistant、只追加新
    /// user/tool 增量），首次失败后记住能力，后续不再白试 seq_rm。
    private var seqRmSupported = true

    init(modelPath: String,
         contextWindow: Int,
         maxTokens: Int,
         topP: Double,
         minP: Double,
         topK: Int,
         repetitionPenalty: Double,
         enableThinking: Bool,
         gpuLayers: Int,
         mmprojPath: String? = nil,
         kvReuse: Bool = true,
         kvInt8: Bool = true,
         flashAttention: Bool = true,
         guidedToolArguments: Bool = false) {
        self.modelPath = modelPath
        self.identifier = "llama.cpp:\((modelPath as NSString).lastPathComponent)"
        self.contextWindow = max(1_024, contextWindow)
        self.maxTokens = max(1, maxTokens)
        self.topP = topP
        self.minP = minP
        self.topK = topK
        self.repetitionPenalty = repetitionPenalty
        self.enableThinking = enableThinking
        self.gpuLayers = gpuLayers
        self.mmprojPath = mmprojPath
        self.kvReuse = kvReuse
        self.kvInt8 = kvInt8
        self.flashAttention = flashAttention
        self.guidedToolArguments = guidedToolArguments
    }

    // MARK: - LLMService

    public func chatStream(messages: [ChatMessage],
                           tools: [JSONValue],
                           temperature: Double) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        makeStream(messages: messages, tools: tools, temperature: temperature,
                   options: .default)
    }

    public func chatStream(messages: [ChatMessage],
                           tools: [JSONValue],
                           temperature: Double,
                           options: LLMRequestOptions) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        makeStream(messages: messages, tools: tools, temperature: temperature,
                   options: options)
    }

    private func makeStream(messages: [ChatMessage],
                            tools: [JSONValue],
                            temperature: Double,
                            options: LLMRequestOptions) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    try await self.run(messages: messages, tools: tools,
                                       temperature: temperature,
                                       enableThinking: options.enableThinking ?? self.enableThinking,
                                       isolated: options.isolated,
                                       continuation: continuation)
                    continuation.finish()
                } catch {
                    // 与 MLX 侧对齐：整轮被取消后不保留任何跨轮缓存，避免下一轮
                    // 从语义上已作废的会话前缀继续生成（取消可能发生在生成中途）。
                    if error is CancellationError {
                        invalidateKVCache()
                    }
                    continuation.finish(throwing: Self.mapError(error, modelPath: modelPath))
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    // MARK: - 加载

    public func preload() async throws {
        try await gate.withLock {
            lock.lock()
            defer { lock.unlock() }
            _ = try ensureLoadedLocked()
        }
    }

    public func close() {
        lock.lock()
        loaded = nil
        loadFailure = nil
        resetKVAccountingLocked()
        warmupSystemPrompt = nil
        warmupToolsKey = nil
        warmupTokens = []
        warmupStateData = nil
        mainPrefixStateData = nil
        mainPrefixTokens = []
        mainPrefixSignature = ""
        // 换模型后要重新探测：旧实例是混合 SSM，新实例可能是标准 attention。
        seqRmSupported = true
        lock.unlock()
    }

    public func invalidateKVCache() {
        lock.lock()
        defer { lock.unlock() }
        resetKVAccountingLocked()
        if let loaded, let memory = loaded.memory {
            llama_memory_clear(memory, true)
        }
    }

    private func ensureLoadedLocked() throws -> Loaded {
        if let loaded { return loaded }
        if let loadFailure { throw loadFailure }
        do {
            let value = try Loaded(modelPath: modelPath,
                                   contextWindow: contextWindow,
                                   gpuLayers: gpuLayers,
                                   mmprojPath: mmprojPath,
                                   kvInt8: kvInt8,
                                   flashAttention: flashAttention)
            loaded = value
            return value
        } catch {
            loadFailure = error
            throw error
        }
    }

    // MARK: - 预热

    /// 预填充 system + tools 前缀，不生成 token；正式请求可直接复用该段 KV。
    /// KV 复用关闭时预热无意义，直接跳过。
    public func warmup(systemPrompt: String, tools: [JSONValue]) async throws {
        guard kvReuse, !systemPrompt.isEmpty else { return }
        try await gate.withLock {
            try Task.checkCancellation()
            lock.lock()
            defer { lock.unlock() }

            let loaded = try ensureLoadedLocked()
            let toolsKey = Self.toolsKey(tools)
            let signature = Self.mainPrefixSignature(
                modelPath: modelPath, contextWindow: contextWindow,
                kvInt8: kvInt8, flashAttention: flashAttention,
                systemPrompt: systemPrompt, toolsKey: toolsKey)

            // 折叠/清空对话后 invalidateKVCache() 会清掉会话 KV；若主对话前缀
            // 字节快照仍在且签名一致，直接恢复它即可让缓存重新停在预热前缀，
            // 跳过 warmupLocked 的整段 7~8k token prefill（实测省 ~50s）。
            // 恢复失败或条件不满足时保持原状，回退到既有全量预热路径。
            var restored = false
            if cachedTokens.isEmpty,
               let snapshot = mainPrefixStateData,
               signature == mainPrefixSignature,
               !mainPrefixTokens.isEmpty,
               systemPrompt == warmupSystemPrompt,
               toolsKey == warmupToolsKey {
                llama_memory_clear(loaded.memory, true)
                if Self.restoreSequenceState(snapshot, context: loaded.context) {
                    cachedTokens = mainPrefixTokens
                    cachedToolsKey = toolsKey
                    cachedPromptSignature = nil
                    cachedAssistantToolSignature = nil
                    cachedEndsAtAssistant = false
                    restored = true
                    warmupProgressHandler?("模型预热中… 复用已有前缀快照（跳过全量 prefill）")
                    AgentLog.info("[gguf-warmup] 恢复主对话前缀快照 tokens=\(mainPrefixTokens.count) "
                        + "（跳过全量 prefill）")
                } else {
                    mainPrefixStateData = nil
                    resetKVAccountingLocked()
                    AgentLog.warning("[gguf-warmup] 前缀快照恢复失败，回退全量预热")
                }
            }
            if !restored {
                try warmupLocked(loaded: loaded, systemPrompt: systemPrompt, tools: tools)
            }
            // 主对话前缀快照：折叠/清空历史会 invalidateKVCache() 丢掉会话 KV，
            // 旧实现下一轮只能整段重建（实测 7~8k token prefill 需 7~8s）。
            // 这里在内存恰好停在预热前缀时抓一份字节快照，供 rebuild 时恢复。
            // 只在 ≤上限 token 时抓，避免常驻内存过大；与 isolated 快照分离。
            // warmupLocked 可能因前缀过短（<32）或模板不支持而跳过预热，
            // 此时 warmupTokens 为空/陈旧，绝不能抓快照（否则恢复空状态污染 KV）。
            if !restored, !warmupTokens.isEmpty,
               warmupTokens.count <= Self.prefixSnapshotMaxTokens,
               warmupSystemPrompt == systemPrompt,
               Self.toolsKey(tools) == warmupToolsKey,
               cachedTokens == warmupTokens,
               let snapshot = Self.captureSequenceState(context: loaded.context) {
                mainPrefixStateData = snapshot
                mainPrefixTokens = warmupTokens
                mainPrefixSignature = signature
                AgentLog.info("[gguf-warmup] 主对话前缀快照 tokens=\(warmupTokens.count)")
            }
        }
    }

    /// 快照签名：模型/context/KV 量化/FA/system/tools 任一变化都必须失效。
    /// 用完整内容做 FNV-1a，避免长度相同但内容不同的 system/tools 误命中。
    private static func mainPrefixSignature(modelPath: String, contextWindow: Int,
                                            kvInt8: Bool, flashAttention: Bool,
                                            systemPrompt: String, toolsKey: String) -> String {
        let raw = [modelPath, String(contextWindow), String(kvInt8), String(flashAttention),
                   systemPrompt, toolsKey].joined(separator: "|")
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in raw.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* 0x100000001b3
        }
        return String(hash, radix: 16)
    }

    /// 预填充 system + tools 前缀（调用方需持有 gate 与 lock）。
    ///
    /// 只包含永不变化的 system + tools；`<earlier_context>` 每次折叠都会变，
    /// 由 run() 的 token 级公共前缀复用处理，不作为预热前缀。
    private func warmupLocked(loaded: Loaded, systemPrompt: String,
                              tools: [JSONValue]) throws {
        let toolsKey = Self.toolsKey(tools)
        // 前缀签名一致且缓存里仍完整保留该前缀 → 无需再 prefill。
        // 折叠/清空历史后 invalidation 会清掉 cachedTokens：顶层 warmup()
        // 会先尝试恢复 mainPrefixStateData 字节快照（成功则不会走到这里）；
        // 恢复失败或签名变化时，重跑前缀仍是让下一轮 mode=append
        // 只算增量的可靠兜底。
        if systemPrompt == warmupSystemPrompt,
           toolsKey == warmupToolsKey,
           !warmupTokens.isEmpty,
           cachedTokens.count >= warmupTokens.count,
           Array(cachedTokens.prefix(warmupTokens.count)) == warmupTokens {
            AgentLog.info("[gguf-warmup] 复用已就绪前缀 tokens=\(warmupTokens.count) "
                + "（跳过全量 prefill）")
            return
        }
        resetKVAccountingLocked()

        // 部分模板要求至少有一条 user 消息；多渲染一条占位 user，
        // system+tools 前缀仍然可复用，正式请求会裁掉占位尾巴。
        let marker = "__WARMUP_\(UUID().uuidString)__"
        let rendered: String
        do {
            rendered = try LlamaCppPromptRenderer.render(
                template: loaded.model.chatTemplate,
                model: loaded.model,
                messages: [
                    ChatMessage(role: .system, content: systemPrompt),
                    ChatMessage(role: .user, content: marker),
                ],
                tools: tools,
                enableThinking: enableThinking,
                addGenerationPrompt: false)
        } catch {
            AgentLog.warning("[gguf-warmup] 模板不支持前缀预热，跳过："
                + error.localizedDescription)
            return
        }
        // 只保留到占位 user 内容之前：system + tools + user 头。
        // 正式请求的第一条 user 消息天然以这段为前缀，可精确续写，
        // 对混合 SSM 模型也无需回滚 KV。
        guard let markerRange = rendered.range(of: marker) else {
            AgentLog.warning("[gguf-warmup] 渲染结果缺少占位标记，跳过")
            return
        }
        let prompt = String(rendered[..<markerRange.lowerBound])
        let tokens = try loaded.model.tokenize(prompt, addSpecial: true)
        guard tokens.count >= 32, tokens.count <= contextWindow - 1_024 else {
            AgentLog.warning("[gguf-warmup] 跳过：前缀 token 数 \(tokens.count) 不适合预热")
            return
        }
        warmupProgressHandler?("模型预热中… 计算 system 前缀 \(tokens.count) tokens")
        llama_memory_clear(loaded.memory, true)
        try LlamaCppContext.decode(tokens: tokens,
                                   context: loaded.context,
                                   chunkSize: loaded.batchSize)
        cachedTokens = tokens
        cachedToolsKey = toolsKey
        cachedPromptSignature = nil
        cachedAssistantToolSignature = nil
        cachedEndsAtAssistant = false
        warmupSystemPrompt = systemPrompt
        warmupToolsKey = toolsKey
        warmupTokens = tokens
        AgentLog.info("[gguf-warmup] prefill tokens=\(tokens.count) tools=\(tools.count)")
    }

    /// 抓取序列 0 的完整 KV 状态（含混合 SSM 的递归状态）。
    private static func captureSequenceState(context: OpaquePointer) -> Data? {
        let size = llama_state_seq_get_size(context, 0)
        guard size > 0 else { return nil }
        var data = Data(count: size)
        let written = data.withUnsafeMutableBytes { buffer -> Int in
            guard let base = buffer.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                return 0
            }
            return llama_state_seq_get_data(context, base, size, 0)
        }
        guard written == size else { return nil }
        return data
    }

    /// 把快照恢复到序列 0；调用前需清空内存。
    private static func restoreSequenceState(_ data: Data, context: OpaquePointer) -> Bool {
        let written = data.withUnsafeBytes { buffer -> Int in
            guard let base = buffer.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                return 0
            }
            return llama_state_seq_set_data(context, base, data.count, 0)
        }
        return written == data.count
    }

    // MARK: - 生成

    private func run(messages: [ChatMessage],
                     tools: [JSONValue],
                     temperature: Double,
                     enableThinking: Bool,
                     isolated: Bool,
                     continuation: AsyncThrowingStream<LLMStreamEvent, Error>.Continuation) async throws {
        try await gate.withLock {
            try Task.checkCancellation()
            lock.lock()
            defer { lock.unlock() }

            let loaded = try ensureLoadedLocked()
            let model = loaded.model

            // 多模态分支：消息携带图像且模型已加载 mmproj 时，走 mtmd 多模态 prefill。
            let hasImages = messages.contains { ($0.images?.isEmpty ?? true) == false }
            if hasImages {
                guard let vision = loaded.vision else {
                    throw LlamaCppError.unsupported(
                        "聊天消息包含图像，但 \(modelPath) 未配置 mmproj，无法处理视觉输入")
                }
                try runMultimodal(loaded: loaded, vision: vision, messages: messages,
                                  tools: tools, enableThinking: enableThinking,
                                  temperature: temperature, continuation: continuation)
                return
            }

            // 只渲染一次带 generation prompt 的完整 prompt。
            // 旧实现额外渲染 addGenerationPrompt:false 的版本并计算 generationPrefix，
            // 但两者结果从未被使用（纯 CPU 浪费：7~8k token 模板的第二次 Jinja 渲染）。
            let prompt = try LlamaCppPromptRenderer.render(
                template: model.chatTemplate,
                model: model,
                messages: messages,
                tools: tools,
                enableThinking: enableThinking,
                addGenerationPrompt: true)
            let tokens = try model.tokenize(prompt, addSpecial: true)
            guard !tokens.isEmpty else {
                throw AgentError.llm("GGUF prompt 为空")
            }
            guard tokens.count <= contextWindow - 64 else {
                throw AgentError.llm(
                    "GGUF prompt \(tokens.count) tokens 超过上下文预算 \(contextWindow)")
            }

            let toolsKey = Self.toolsKey(tools)
            // 隔离请求的前缀复用（知识图谱抽取等）：system 前缀整轮不变。
            // 首次按需预热并抓取状态快照，之后每个请求恢复快照，
            // 只 prefill 切片正文；混合 SSM 无法裁剪也能用。
            let systemPrompt = messages.first(where: { $0.role == .system })?.content ?? ""
            var restoredPrefix = false
            var didWarmPrefix = false
            func prefixMatches() -> Bool {
                warmupToolsKey == toolsKey
                    && !warmupTokens.isEmpty
                    && tokens.count > warmupTokens.count
                    && Array(tokens.prefix(warmupTokens.count)) == warmupTokens
            }
            // 注意：隔离前缀复用与 kv_reuse 开关解耦（与 MLX 行为一致）。
            // 该开关管的是主对话跨轮缓存；抽取任务的 system 前缀整轮不变，
            // 快照按需生成/恢复、请求后账目清零，不依赖也不污染会话缓存。
            if isolated, !systemPrompt.isEmpty {
                // 快照缺失时也要重跑一次前缀预热：内存里可能还带着上次
                // 对话/生成的位置，无法直接抓出「干净的前缀」。
                if !prefixMatches()
                    || (warmupStateData == nil && cachedTokens != warmupTokens) {
                    try warmupLocked(loaded: loaded, systemPrompt: systemPrompt, tools: tools)
                    didWarmPrefix = true
                }
                if warmupStateData == nil, warmupToolsKey == toolsKey,
                   !warmupTokens.isEmpty, cachedTokens == warmupTokens,
                   warmupTokens.count <= Self.prefixSnapshotMaxTokens {
                    // 仅在内存恰好停在前缀（刚预热完）时抓快照，
                    // 避免把上轮生成的位置一并存进去导致恢复后错位。
                    warmupStateData = Self.captureSequenceState(context: loaded.context)
                }
                if prefixMatches() {
                    if didWarmPrefix {
                        // 预热后内存正好停在前缀，无需再恢复一遍。
                        cachedToolsKey = toolsKey
                        restoredPrefix = true
                    } else if let snapshot = warmupStateData {
                        llama_memory_clear(loaded.memory, true)
                        if Self.restoreSequenceState(snapshot, context: loaded.context) {
                            cachedTokens = warmupTokens
                            cachedToolsKey = toolsKey
                            cachedPromptSignature = nil
                            cachedAssistantToolSignature = nil
                            cachedEndsAtAssistant = false
                            restoredPrefix = true
                            AgentLog.info("[gguf-kv] 恢复前缀快照 tokens=\(warmupTokens.count) "
                                + "只 prefill \(tokens.count - warmupTokens.count)")
                        } else {
                            AgentLog.warning("[gguf-kv] 前缀快照恢复失败，回退整段重建")
                        }
                    }
                }
            }
            let reuseAllowed = kvReuse && !isolated
            // 主对话折叠/取消后 cachedTokens 被 invalidateKVCache() 清空，旧实现
            // 下一轮只能整段重建（7~8k token prefill 实测 7~8s）。这里在会话缓存
            // 为空、且签名/前缀都匹配时恢复预热快照，让后续自然走 append 增量。
            // 恢复失败或任一条件不满足 → 保持原状，回退到既有 rebuild 路径。
            let mainSignature = Self.mainPrefixSignature(
                modelPath: modelPath, contextWindow: contextWindow,
                kvInt8: kvInt8, flashAttention: flashAttention,
                systemPrompt: systemPrompt, toolsKey: toolsKey)
            if reuseAllowed, cachedTokens.isEmpty,
               let snapshot = mainPrefixStateData,
               mainSignature == mainPrefixSignature,
               !mainPrefixTokens.isEmpty,
               tokens.count > mainPrefixTokens.count,
               Array(tokens.prefix(mainPrefixTokens.count)) == mainPrefixTokens {
                llama_memory_clear(loaded.memory, true)
                if Self.restoreSequenceState(snapshot, context: loaded.context) {
                    cachedTokens = mainPrefixTokens
                    cachedToolsKey = toolsKey
                    cachedPromptSignature = nil
                    cachedAssistantToolSignature = nil
                    cachedEndsAtAssistant = false
                    AgentLog.info("[gguf-kv] 主对话恢复前缀快照 tokens=\(mainPrefixTokens.count) "
                        + "只 prefill \(tokens.count - mainPrefixTokens.count)")
                } else {
                    // 恢复失败：清账目，让既有 rebuild 路径整段重建（不破坏正确性）。
                    resetKVAccountingLocked()
                    mainPrefixStateData = nil
                    AgentLog.warning("[gguf-kv] 主对话快照恢复失败，回退整段重建")
                }
            }
            if !reuseAllowed && !restoredPrefix {
                // 关闭复用或一次性请求：丢弃上一轮缓存并整段重建，
                // 避免把其它分片/会话的 KV 当作当前 prompt 的前缀。
                llama_memory_clear(loaded.memory, true)
                resetKVAccountingLocked()
            }
            let toolsMatch = (reuseAllowed || restoredPrefix) && cachedToolsKey == toolsKey
            // 生成前缓存中实际存在的完整 token 序列；增量路径基于它续写。
            let prefixTokens = cachedTokens
            var common = toolsMatch
                ? LlamaCppContext.commonPrefix(prefixTokens, tokens) : 0
            if common == tokens.count {
                common = max(0, tokens.count - 1)
            }
            // 形态标注（对齐 [mlx-kv]）：
            // append = 缓存是严格前缀（形态①）；trim = 裁到公共前缀
            // （形态②新 prompt 更短 / ③中途分叉）；rebuild = 全量重建。
            var mode: String
            if common == 0 {
                mode = "rebuild"
            } else if common >= prefixTokens.count {
                mode = "append"
            } else {
                mode = "trim"
            }

            var deltaTokens: [llama_token]? = nil
            var messageBoundaryAppend = false
            // 工具结果轮/长 assistant 轮：assistant 原始生成 token 与下一轮
            // 重新渲染出的 assistant 必然不同，token-level commonPrefix 只能
            // 回到 system 段，stale 会很大。只要上一轮 prompt 的消息前缀和
            // 工具清单没变、新增消息都是 user/tool，就按消息边界安全续写。
            if reuseAllowed, toolsMatch,
               let delta = assistantContinuationDeltaTokens(
                   messages: messages, loaded: loaded, tools: tools, toolsKey: toolsKey) {
                deltaTokens = delta
                messageBoundaryAppend = true
                common = prefixTokens.count
                mode = "append"
                AgentLog.info("[gguf-kv] mode=append common=\(common) "
                    + "cached=\(prefixTokens.count) prompt=\(tokens.count) "
                    + "tools_match=true message-boundary=1")
                AgentLog.info("[gguf-kv] message-boundary append cached=\(common) "
                    + "delta=\(delta.count)（工具轮免整段重建）")
            } else {
                AgentLog.info("[gguf-kv] mode=\(mode) common=\(common) "
                    + "cached=\(prefixTokens.count) prompt=\(tokens.count) "
                    + "tools_match=\(toolsMatch)")
                if mode == "trim" {
                    var trimmed = false
                    if seqRmSupported, let memory = loaded.memory {
                        let removed = llama_memory_seq_rm(memory, 0, llama_pos(common), -1)
                        trimmed = removed
                        if !removed {
                            // 混合 SSM 等结构不支持按位置裁剪 KV；记住能力，
                            // 后续不再白试，改走消息级增量。
                            AgentLog.warning("[gguf-kv] seq_rm(\(common)) 失败，"
                                + "改用消息级增量 append")
                            seqRmSupported = false
                        }
                    }
                    if !trimmed {
                        let stale = prefixTokens.count - common
                        if let delta = makeDeltaTokens(
                            messages: messages, loaded: loaded, tools: tools, stale: stale) {
                            deltaTokens = delta
                        } else {
                            common = 0
                            AgentLog.warning("[gguf-kv] 增量不可用，回退整段重建")
                        }
                    }
                }
            }
            if let delta = deltaTokens {
                // 不清内存：上一轮 assistant 的原始输出仍在缓存里，
                // 直接把新消息增量接在后面，等于形态① append。
                common = prefixTokens.count
                if !messageBoundaryAppend {
                    AgentLog.info("[gguf-kv] delta-append cached=\(common) "
                        + "delta=\(delta.count)（免整段重建）")
                }
            } else if common == 0 {
                llama_memory_clear(loaded.memory, true)
            }

            let suffix = deltaTokens ?? Array(tokens[common...])
            let effectiveTokens = deltaTokens.map { prefixTokens + $0 } ?? tokens
            let prefillStart = Date()
            do {
                try LlamaCppContext.decode(tokens: suffix,
                                           context: loaded.context,
                                           chunkSize: loaded.batchSize)
            } catch {
                // prefill 中途失败/取消：内存已写入部分新后缀，但账目仍是旧前缀，
                // 不清会让下一轮前缀匹配撞上半截 KV（generateLoop 的失败路径
                // 已有同样清理，这里补上 prefill 段）。
                if let memory = loaded.memory {
                    llama_memory_clear(memory, true)
                }
                resetKVAccountingLocked()
                throw error
            }
            let prefillMilliseconds = Int(Date().timeIntervalSince(prefillStart) * 1_000)
            let cachedPromptTokens = common

            // prompt 挤满上下文时生成预算趋近 0：继续生成只会产出空/半截
            // 正文，被内核判 retry 后反复空转（2026-11-08 cnn.com 事故）。
            // 抛 context 错误交给内核 resetForFreshContext 收缩历史后重试。
            guard contextWindow - effectiveTokens.count >= 200 else {
                throw AgentError.llm("GGUF 生成预算不足：prompt 已占 "
                    + "\(effectiveTokens.count)/\(contextWindow)（context window），"
                    + "需要收缩历史后重试")
            }
            let generationBudget = max(1, min(maxTokens,
                contextWindow - effectiveTokens.count - 8))
            let startInThink = prompt
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .hasSuffix("<think>")
            let allowedToolNames = Set(tools.compactMap {
                $0["function"]?["name"]?.stringValue
            })
            let (rawContent, generated): (String, [llama_token])
            // 计时起点必须在生成循环之前：旧实现把它放在 catch 之后，
            // elapsed 只剩工具解析的零点几毫秒，tps 被打成几万，性能日志
            // 完全失真，无法据此判断某轮是否真的变慢。
            let generationStart = Date()
            let guidedGrammar = guidedToolArguments
                ? QwenXMLToolGrammar.makeGBNFAfterTrigger(tools: tools) : nil
            do {
                (rawContent, generated) = try generateLoop(
                    context: loaded.context, model: model,
                    temperature: temperature, startPast: llama_pos(effectiveTokens.count),
                    budget: generationBudget, startInThink: startInThink,
                    allowedToolNames: allowedToolNames, grammar: guidedGrammar,
                    continuation: continuation)
            } catch {
                // prefill / 生成失败后缓存可能停在半截位置（生成循环内部已
                // 清过一次），这里统一清内存并重置账目，避免残留 KV 占内存、
                // 也避免下次前缀匹配撞上半截缓存。
                if let memory = loaded.memory {
                    llama_memory_clear(memory, true)
                }
                resetKVAccountingLocked()
                throw error
            }

            let toolCalls = LocalToolCallParser.extract(
                raw: rawContent, allowedNames: allowedToolNames)
            let elapsed = max(0.001, Date().timeIntervalSince(generationStart))
            let usage: [String: Int] = [
                "prompt_tokens": effectiveTokens.count,
                "completion_tokens": generated.count,
                "total_tokens": effectiveTokens.count + generated.count,
                "tokens_per_second": Int(Double(generated.count) / elapsed),
                "cached_prompt_tokens": cachedPromptTokens,
            ]
            AgentLog.info("[gguf] prompt=\(effectiveTokens.count) cached=\(cachedPromptTokens) "
                + "generated=\(generated.count) prefill_ms=\(prefillMilliseconds) "
                + "tps=\(usage["tokens_per_second"] ?? 0)")

            if !isolated {
                cachedTokens = effectiveTokens + generated
                cachedToolsKey = toolsKey
                // 生成后 KV 停在本轮 assistant 末尾；记录本轮 prompt 的
                // 消息签名，下一轮工具结果即可走消息边界续写，不再被 stale 卡住。
                cachedPromptSignature = Self.promptSignature(
                    messages, toolsKey: toolsKey, enableThinking: enableThinking)
                cachedAssistantToolSignature = Self.toolCallSignature(toolCalls)
                cachedEndsAtAssistant = true
            } else {
                // 本轮生成了切片正文与输出，内存已偏离前缀快照；
                // 账目标记为未知，下次隔离请求从快照恢复。
                resetKVAccountingLocked()
            }
            continuation.yield(LLMStreamEvent(
                kind: .done,
                toolCalls: toolCalls,
                usage: usage,
                rawContent: rawContent))
        }
    }

    /// 消息边界续写：校验上一轮 prompt 的消息前缀未被改写，且新消息都是
    /// user/tool，然后按 chat template 生成这些新消息自身的 token 增量。
    /// 这样缓存可以停在上一个 assistant 的原始生成 token 上不动，
    /// 与 stale（生成长度）彻底解耦。
    private func assistantContinuationDeltaTokens(
        messages: [ChatMessage], loaded: Loaded,
        tools: [JSONValue], toolsKey: String
    ) -> [llama_token]? {
        guard cachedEndsAtAssistant,
              let signature = cachedPromptSignature,
              let lastAssistant = messages.lastIndex(where: { $0.role == .assistant })
        else { return nil }

        // 上一轮 prompt 就是「本轮最后一个 assistant 之前」的全部消息。
        let prefix = Array(messages[..<lastAssistant])
        guard signature == Self.promptSignature(
            prefix, toolsKey: toolsKey, enableThinking: enableThinking) else {
            AgentLog.info("[gguf-kv] message-boundary reject: prompt-prefix-changed")
            return nil
        }
        let delta = Array(messages[(lastAssistant + 1)...])
        guard !delta.isEmpty else {
            AgentLog.info("[gguf-kv] message-boundary reject: no-new-messages")
            return nil
        }
        guard delta.allSatisfy({ $0.role == .user || $0.role == .tool }) else {
            AgentLog.info("[gguf-kv] message-boundary reject: roles="
                + delta.map(\.role.rawValue).joined(separator: ","))
            return nil
        }
        if let expected = cachedAssistantToolSignature, !expected.isEmpty {
            // 生成过工具调用时，工具 ID/名字/参数必须逐字段一致；
            // 上一轮纯文本回复（expected 为空）不再强制比对注入的调用，
            // 否则内核补发工具结果会被误判为历史改写。
            let actual = Self.toolCallSignature(messages[lastAssistant].toolCalls ?? [])
            guard actual == expected else {
                AgentLog.info("[gguf-kv] message-boundary reject: tool-call-changed")
                return nil
            }
        }
        // stale 不传：此路径已通过消息前缀签名校验，生成长度不该限制复用。
        return makeDeltaTokens(messages: messages, loaded: loaded, tools: tools, stale: nil)
    }

    /// 混合 SSM / recurrent memory 无法按位置裁剪 KV（`llama_memory_seq_rm`
    /// 对 partial sequence 返回 false），旧路径只能整段重建 7~8k token。
    /// 这里改用消息级增量：缓存里已经完整保留上一轮 assistant 的原始输出
    /// （含 EOS），只需把本轮新追加的 user/tool 消息按同一 chat template
    /// 渲染成增量 token 接在后面，就能继续 `mode=append`，生成质量不变。
    ///
    /// 增量用「锚点差分」求：渲染 head（真实 system + 占位 user + 占位
    /// assistant）得 a，再渲染 head + 新消息得 b；a 去掉尾部空白后，b 剩下
    /// 的部分正是「消息尾 + 新消息 + generation prompt」。任何一步不匹配
    /// 都返回 nil，调用方回退到 seq_rm / 全量重建，不会破坏正确性。
    private func makeDeltaTokens(messages: [ChatMessage], loaded: Loaded,
                                 tools: [JSONValue], stale: Int?) -> [llama_token]? {
        func reject(_ why: String, quiet: Bool = false) -> [llama_token]? {
            if !quiet { AgentLog.info("[gguf-kv] delta-reject \(why)") }
            return nil
        }
        // 未经过消息前缀签名校验的兜底路径仍保留保守阈值；
        // assistantContinuationDeltaTokens 传 nil，长工具回复不受此限制。
        if let stale, stale > 1_024 { return reject("stale=\(stale)") }
        guard messages.first?.role == .system else { return reject("no-system") }
        // 首轮还没有 assistant，本来就该走 rebuild，不必刷日志。
        guard let lastAssistant = messages.lastIndex(where: { $0.role == .assistant })
        else { return reject("no-assistant", quiet: true) }
        let delta = Array(messages[(lastAssistant + 1)...])
        guard !delta.isEmpty else { return reject("no-new-messages") }
        guard delta.allSatisfy({ $0.role == .user || $0.role == .tool })
        else { return reject("roles=" + delta.map(\.role.rawValue).joined(separator: ",")) }
        let model = loaded.model
        let sentinel = "__DELTA_\(UUID().uuidString)__"
        let head: [ChatMessage] = [
            messages[0],
            ChatMessage(role: .user, content: sentinel + "_u1"),
            ChatMessage(role: .assistant, content: "A"),
            // Qwen3.5 模板只给「最后一条 assistant」加 <think>…</think> 块。
            // 让占位 assistant 在 a / b 里都不是最后一条，两次渲染的 head
            // 才会逐字节相同；末尾这条占位 user 属于锚点，不会进增量。
            ChatMessage(role: .user, content: sentinel + "_u2"),
        ]
        do {
            let a = try LlamaCppPromptRenderer.render(
                template: model.chatTemplate, model: model, messages: head,
                tools: tools, enableThinking: enableThinking,
                addGenerationPrompt: false)
            let b = try LlamaCppPromptRenderer.render(
                template: model.chatTemplate, model: model, messages: head + delta,
                tools: tools, enableThinking: enableThinking,
                addGenerationPrompt: true)
            // a 末尾的换行是模板给 assistant 消息加的，但模型生成到
            // EOS(<|im_end|>) 就停，缓存里没有它；把它留给增量才能严格拼接。
            let anchor = a.replacingOccurrences(
                of: "\\s+$", with: "", options: .regularExpression)
            guard !anchor.isEmpty, b.hasPrefix(anchor)
            else { return reject("template-prefix-mismatch") }
            let tail = String(b.dropFirst(anchor.count))
            guard !tail.isEmpty else { return reject("empty-tail") }
            let ids = try model.tokenize(tail, addSpecial: false)
            return ids.isEmpty ? reject("empty-tokens") : ids
        } catch {
            return reject("render-error=\(error.localizedDescription)")
        }
    }

    // MARK: - 生成 / 多模态

    /// 自回归生成循环（文本与多模态 prefill 之后共用）。
    /// 从 `startPast` 位置继续 decode，返回拼接后的原文与生成的 token 序列。
    private func generateLoop(
        context: OpaquePointer,
        model: LlamaCppModel,
        temperature: Double,
        startPast: llama_pos,
        budget: Int,
        startInThink: Bool,
        allowedToolNames: Set<String>,
        grammar: String?,
        continuation: AsyncThrowingStream<LLMStreamEvent, Error>.Continuation
    ) throws -> (rawContent: String, generated: [llama_token]) {
        // 不用 llama.cpp 的 lazy grammar：实测它的 trigger token/regex 都会把
        // 触发串重新喂给 grammar，和 Qwen tool-call 模板组合会抛
        // `Unexpected empty grammar stack` 并 abort。
        // 这里改为 app 自己检测 `<tool_call>`；检测到后换成一个普通
        // （非 lazy）grammar sampler，grammar 入口从 `<function=` 开始。
        func makeSampler(applyGrammar: Bool) -> LlamaCppSampler {
            let sampling = LlamaCppSampling(
                temperature: temperature, topK: topK, topP: topP,
                minP: minP, repetitionPenalty: repetitionPenalty,
                grammar: applyGrammar ? grammar : nil,
                triggerTokens: [], triggerPatterns: [])
            return LlamaCppSampler(vocab: model.vocab,
                                   vocabSize: model.vocabSize, config: sampling)
        }
        var sampler = makeSampler(applyGrammar: false)
        var grammarActive = false
        var thinkSplitter = ThinkSplitter(startInThink: startInThink)
        // 与 MLX 侧同源的跨 chunk 内容净化器：MiniCPM5 把 <function ...> 切成碎块，
        // 旧 ToolTagSplitter 逐 chunk 匹配不到完整起始标签，XML 会泄漏到正文。
        var contentSanitizer = ContentSanitizer()
        var decoder = LlamaCppUTF8StreamDecoder()
        var rawContent = ""
        // 增量触发检测：只保留「触发串长度 - 1」个尾部字符，避免每个 token
        // 都对整个 rawContent 做 contains 扫描（长回复会变成 O(n²)）。
        let trigger = QwenXMLToolGrammar.trigger
        let triggerTailCapacity = max(0, trigger.count - 1)
        var triggerScan = ""
        var generated: [llama_token] = []
        var nPast = startPast

        func emit(_ text: String) {
            rawContent += text
            for piece in thinkSplitter.feed(text) {
                if piece.reasoning {
                    if !piece.text.isEmpty {
                        continuation.yield(LLMStreamEvent(
                            kind: .reasoning, content: piece.text))
                    }
                } else {
                    for visible in contentSanitizer.feed(piece.text) where !visible.isEmpty {
                        continuation.yield(LLMStreamEvent(
                            kind: .content, content: visible))
                    }
                }
            }
        }

        do {
            while generated.count < budget {
                try Task.checkCancellation()
                if Int(nPast) >= contextWindow { break }
                let token = sampler.sample(context: context)
                let bytes = model.pieceBytes(token)
                let text = bytes.isEmpty ? "" : decoder.feed(bytes)
                if !text.isEmpty { emit(text) }

                // 只在触发串刚完整出现时切换 grammar；触发 token 本身不喂给
                // grammar（GBNF 入口已经是 `<function=`），避免二次消费。
                var triggerFound = false
                if grammar != nil, !grammarActive, !text.isEmpty {
                    triggerScan += text
                    if triggerScan.contains(trigger) {
                        triggerFound = true
                    } else {
                        triggerScan = String(triggerScan.suffix(triggerTailCapacity))
                    }
                }
                if triggerFound {
                    grammarActive = true
                    triggerScan = ""
                    sampler = makeSampler(applyGrammar: true)
                    AgentLog.info("[gguf-guided] 检测到 \(trigger)，启用工具 grammar")
                } else {
                    sampler.accept(token)
                }

                generated.append(token)
                try LlamaCppContext.decode(token: token, context: context)
                nPast += 1
                if model.isEndOfGeneration(token) { break }
            }

            let tail = decoder.flush()
            if !tail.isEmpty { emit(tail) }
            for piece in thinkSplitter.flush() {
                if piece.reasoning {
                    if !piece.text.isEmpty {
                        continuation.yield(LLMStreamEvent(
                            kind: .reasoning, content: piece.text))
                    }
                } else {
                    for visible in contentSanitizer.feed(piece.text) where !visible.isEmpty {
                        continuation.yield(LLMStreamEvent(
                            kind: .content, content: visible))
                    }
                }
            }
            for visible in contentSanitizer.flush() where !visible.isEmpty {
                continuation.yield(LLMStreamEvent(kind: .content, content: visible))
            }
        } catch {
            llama_memory_clear(llama_get_memory(context), true)
            throw error
        }
        return (rawContent, generated)
    }

    /// 多模态 prefill：把带图消息里的图像占位符经 mtmd 注入视觉特征，
    /// 再用 mtmd 分词 + 评估写入 KV，之后交给通用生成循环续写。
    /// 多模态请求禁用跨轮 KV 复用（mtmd 的视觉 prefill 与纯文本缓存不兼容）。
    private func runMultimodal(
        loaded: Loaded,
        vision: OpaquePointer,
        messages: [ChatMessage],
        tools: [JSONValue],
        enableThinking: Bool,
        temperature: Double,
        continuation: AsyncThrowingStream<LLMStreamEvent, Error>.Continuation
    ) throws {
        let model = loaded.model
        let marker = String(cString: mtmd_default_marker())

        // 在每条带图用户消息前插入与「成功解码的图像数」一致的占位符，并记录
        // bitmap。解码失败的图像连同占位符一起跳过——mtmd_tokenize 要求
        // 文本中的媒体标记数量与 bitmap 数组严格一致。
        var bitmaps: [OpaquePointer] = []
        defer { for bitmap in bitmaps { mtmd_bitmap_free(bitmap) } }
        var decodeFailures = 0
        let injected = messages.map { message -> ChatMessage in
            guard let images = message.images, !images.isEmpty else { return message }
            var markers = ""
            for data in images {
                let bitmap = data.withUnsafeBytes { buffer -> OpaquePointer? in
                    guard let base = buffer.bindMemory(to: UInt8.self).baseAddress else { return nil }
                    let opt = mtmd_helper_init_opt_default()
                    return mtmd_helper_bitmap_init_from_buf(
                        vision, base, buffer.count, false, opt).bitmap
                }
                if let bitmap {
                    bitmaps.append(bitmap)
                    markers += marker + "\n"
                } else {
                    decodeFailures += 1
                }
            }
            guard !markers.isEmpty else { return message }
            var copy = message
            copy.content = markers + message.content
            return copy
        }
        if decodeFailures > 0 {
            AgentLog.warning("[gguf-vlm] \(decodeFailures) 张图像解码失败，已跳过")
        }
        guard !bitmaps.isEmpty else {
            throw LlamaCppError.decode("图像解码失败（mtmd 未生成 bitmap）")
        }

        let formatted = try LlamaCppPromptRenderer.render(
            template: model.chatTemplate, model: model, messages: injected,
            tools: tools, enableThinking: enableThinking, addGenerationPrompt: true)
        guard formatted.contains(marker) else {
            throw LlamaCppError.template("chat template 丢失了媒体占位符 \(marker)")
        }

        llama_memory_clear(loaded.memory, true)
        guard let chunks = mtmd_input_chunks_init() else {
            throw LlamaCppError.decode("mtmd_input_chunks_init 失败")
        }
        defer { mtmd_input_chunks_free(chunks) }

        var text = mtmd_input_text(text: nil, text_len: 0, add_special: true, parse_special: true)
        var bitmapsArray = bitmaps.map { $0 as OpaquePointer? }
        let tokenizeResult: Int32 = formatted.withCString { pointer in
            text.text = pointer
            text.text_len = formatted.utf8.count
            return bitmapsArray.withUnsafeBufferPointer { buffer in
                mtmd_tokenize(vision, chunks, &text, buffer.baseAddress!, bitmapsArray.count)
            }
        }
        guard tokenizeResult == 0 else {
            throw LlamaCppError.decode("mtmd_tokenize 返回 \(tokenizeResult)")
        }

        var nPast: llama_pos = 0
        let evalResult = mtmd_helper_eval_chunks(
            vision, loaded.context, chunks, 0, 0, Int32(loaded.batchSize), true, &nPast)
        guard evalResult == 0 else {
            throw LlamaCppError.decode("mtmd 图像编码失败（\(evalResult)）")
        }

        let budget = max(1, min(maxTokens, contextWindow - Int(nPast) - 8))
        let allowedToolNames = Set(tools.compactMap {
            $0["function"]?["name"]?.stringValue
        })
        // 与文本路径一致：thinking 模板的渲染结果以 <think> 结尾时，
        // 生成内容从思考开始，避免推理内容漏进正文。
        let startInThink = formatted
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .hasSuffix("<think>")
        let generationStart = Date()
        let guidedGrammar = guidedToolArguments
            ? QwenXMLToolGrammar.makeGBNF(tools: tools) : nil
        let (rawContent, generated) = try generateLoop(
            context: loaded.context, model: model, temperature: temperature,
            startPast: nPast, budget: budget, startInThink: startInThink,
            allowedToolNames: allowedToolNames, grammar: guidedGrammar,
            continuation: continuation)

        let toolCalls = LocalToolCallParser.extract(
            raw: rawContent, allowedNames: allowedToolNames)
        let elapsed = max(0.001, Date().timeIntervalSince(generationStart))
        let usage: [String: Int] = [
            "prompt_tokens": Int(nPast),
            "completion_tokens": generated.count,
            "total_tokens": Int(nPast) + generated.count,
            "tokens_per_second": Int(Double(generated.count) / elapsed),
            "cached_prompt_tokens": 0,
        ]
        AgentLog.info("[gguf-vlm] prefill=\(nPast) images=\(bitmaps.count) "
            + "think=\(startInThink) generated=\(generated.count)")
        continuation.yield(LLMStreamEvent(
            kind: .done, toolCalls: toolCalls, usage: usage, rawContent: rawContent))
    }

    // MARK: - 状态

    private final class Loaded {
        let model: LlamaCppModel
        let context: OpaquePointer
        let memory: OpaquePointer?
        let batchSize: Int
        /// mtmd 多模态上下文（mmproj 投影）。无 mmproj 时为 nil。
        let vision: OpaquePointer?

        init(modelPath: String, contextWindow: Int, gpuLayers: Int,
             mmprojPath: String?, kvInt8: Bool, flashAttention: Bool) throws {
            model = try LlamaCppModel(path: modelPath, gpuLayers: gpuLayers)
            batchSize = min(2_048, max(64, contextWindow))
            context = try LlamaCppContext.make(
                model: model,
                contextWindow: contextWindow,
                batchSize: batchSize,
                embeddings: false,
                kvInt8: kvInt8,
                flashAttention: flashAttention)
            memory = llama_get_memory(context)
            let modelPointer = model.raw

            if let mmprojPath, !mmprojPath.isEmpty {
                var params = mtmd_context_params_default()
                params.use_gpu = llama_supports_gpu_offload()
                params.print_timings = false
                params.warmup = false
                params.n_threads = Int32(max(4, min(8,
                    ProcessInfo.processInfo.activeProcessorCount - 2)))
                guard let created = mmprojPath.withCString({ path in
                    mtmd_init_from_file(path, modelPointer, params)
                }) else {
                    llama_free(context)
                    throw LlamaCppError.mmproj(
                        "mtmd_init_from_file 返回空：\(mmprojPath)")
                }
                vision = created
            } else {
                vision = nil
            }
        }

        deinit {
            if let vision { mtmd_free(vision) }
            llama_free(context)
        }
    }

    /// 消息边界续写凭据：只包含「上一轮 prompt 的消息」+ tools + thinking。
    /// 下一轮工具结果里这些消息必须逐字段相同；assistant 由服务端生成，
    /// 不参与签名（其 KV 已在缓存里）。
    private static func promptSignature(
        _ messages: [ChatMessage], toolsKey: String, enableThinking: Bool
    ) -> String {
        var fields = [enableThinking ? "think" : "nothink", toolsKey]
        for message in messages {
            let calls = (message.toolCalls ?? []).map {
                "\($0.id)\u{1}\($0.name)\u{1}\(JSONValue.object($0.arguments).jsonString())"
            }.joined(separator: "\u{2}")
            fields.append([
                message.role.rawValue, message.name ?? "", message.toolCallID ?? "",
                message.content, calls,
            ].joined(separator: "\u{1}"))
        }
        return fields.joined(separator: "\u{3}")
    }

    private static func toolCallSignature(_ calls: [ToolCall]) -> String {
        calls.map {
            "\($0.id)\u{1}\($0.name)\u{1}\(JSONValue.object($0.arguments).jsonString())"
        }.joined(separator: "\u{2}")
    }

    /// 统一的 KV 账目重置：所有清 cachedTokens 的路径都必须同时清掉
    /// 消息边界凭据，否则下一轮可能把“已失效”的缓存当成可续写前缀。
    private func resetKVAccountingLocked() {
        cachedTokens = []
        cachedToolsKey = nil
        cachedPromptSignature = nil
        cachedAssistantToolSignature = nil
        cachedEndsAtAssistant = false
    }

    /// toolsKey 用于 KV 前缀签名：必须与工具内容逐字节一致，
    /// 任何基于 count/身份的缓存都可能在 MCP 动态变更时误判并破坏 KV 复用。
    /// 保持每次精确序列化（成本 ~0.1ms，远小于其守护的正确性）。
    private static func toolsKey(_ tools: [JSONValue]) -> String {
        tools.map { $0.jsonString() }.joined(separator: "\n")
    }

    private static func mapError(_ error: Error, modelPath: String) -> Error {
        if error is CancellationError { return AgentError.cancelled }
        if let agentError = error as? AgentError { return agentError }
        return AgentError.llm(
            "本地 GGUF 模型 \((modelPath as NSString).lastPathComponent) 推理失败："
            + error.localizedDescription)
    }
}
