import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXGuidedGeneration

/// 本地 MLX LLM 服务（Qwen3 系）。
///
/// 通过 `ChatSession` 持有跨轮 KV cache：新一轮只把新增消息喂给会话，
/// 历史被折叠/回滚时由内核调用 `invalidateKVCache()` 丢弃缓存。
/// 模型权重通过 `ModelContainer` 单例复用；调用串行由 Agent 保证。
public final class MLXLLMService: LLMService, PreloadableLLMService,
    WarmupLLMService, ClosableLLMService, KVCacheInvalidating,
    AsyncUnloadableLLMService, @unchecked Sendable {
    public let identifier: String
    public let supportsTools = true
    public let contextWindow: Int
    /// `isolated` 请求会创建共享权重、独立 KV 的轻量副本，可安全并行。
    public var supportsConcurrentIsolatedRequests: Bool { true }
    public let directory: URL
    public let modelName: String
    /// MiniCPM5-15B MoE 在 16GB 机器上需要分段同步 prefill；其他模型保持库默认路径。
    private let isMiniCPM5: Bool
    /// 辅助主模型：目标 stepSize 2048、实际 chunk 512；主模型为 4096 / 1024。
    private let isAuxiliary: Bool

    private let maxTokens: Int
    private let topP: Float
    private let minP: Float
    private let topK: Int
    private let repetitionPenalty: Float
    private let enableThinking: Bool
    /// prefill 每次前向的 token 上限；0 表示使用 MLX 默认值。
    private let promptBatchSize: Int
    /// 跨轮 KV/前缀复用开关（llm_kv_reuse）。关闭时每轮全量重建，
    /// 与 GGUF 后端对齐。
    private let kvReuse: Bool
    /// KV cache int8 量化（QuantizedKVCache kvBits=8），KV 内存约减半。
    private let kvInt8: Bool
    /// 工具调用约束解码开关（配置 guidedToolArguments）。只在有 tools 的生成里生效。
    private let guidedToolArguments: Bool
    /// 编译好的工具调用语法状态机按 EBNF 源码缓存；vendored xgrammar 不支持
    /// clone，靠 GuidedConstraintState 在每轮 prompt() 时回滚到初始状态后复用。
    private let guidedLock = NSLock()
    private var guidedConstraint: GuidedConstraintState?
    private var guidedGrammarKey: String?
    private var guidedVocabSize = 0
    /// 模型容器共享给同一模型的轻量副本；容器内是只读权重。
    private let state: LLMLoadState
    /// 跨轮 KV cache 与模型状态。MLX 调用由 Agent 串行驱动。
    private var rawCache: [KVCache]?
    private var rawState: LMOutput.State?
    /// 缓存中实际已处理的 token 数（含生成部分）；MambaCache 的 offset 不增长，
    /// 不能直接读 cache.first.offset。
    private var cachedTokenCount = 0
    /// 缓存当前表示的完整 token 序列（prompt + 生成），用于下一轮 token 级
    /// 严格前缀匹配。仅在缓存可裁剪（isTrimmable）时有意义；不可裁剪的
    /// 混合缓存（Qwen3.5 MambaCache）走消息级匹配，此数组保持为空。
    private var cachedTokens: [Int] = []
    /// 已经消费/生成的完整消息轨迹（含内核折叠掉的中间工具步）。
    private var sessionTranscript: [ChatMessage] = []
    /// 上一次生成是否产出了一个尚未在外部消息里消费的 assistant 消息。
    private var pendingGeneratedAssistant = false
    /// 缓存前缀对应的 tools 指纹；工具清单变化时必须重建，否则 system 前缀不一致。
    private var cachedToolsKey: String?
    /// 稳定 system + tools 前缀的原始快照。历史折叠/滑窗导致必须重建时，
    /// 从这里复制前缀，只 prefill 动态历史，避免重新计算 4~5k token。
    private var warmupCacheSnapshot: [KVCache]?
    private var warmupStateSnapshot: LMOutput.State?
    private var warmupTokens: [Int] = []
    private var warmupToolsKey: String?
    /// 上次成功预热对应的 system prompt。折叠边界会用新冻结的 prompt 再次
    /// 请求预热；逐字节相同时只需丢弃会话 KV，前缀快照可直接给下一轮的
    /// prefix-reuse 使用，不必重跑 7k token 的 GPU prefill（实测 18~21s）。
    private var warmupSystemPrompt: String?
    /// 正在进行的预热任务。启动期间发出的请求先等它完成，就能直接复用刚
    /// prefill 好的前缀；否则并发 prefill 会踩踏 GPU 并让首轮全量重建。
    private let warmupLock = NSLock()
    private var activeWarmup: Task<Void, Error>?
    /// 在途预热对应的签名（system prompt + tools）。同一实例内并发调用若签名
    /// 相同就直接复用在途 Task，不再另起一段 prefill。
    private var activeWarmupSignature: String?
    /// 进程级预热串行门：知识同步按分区逐个卸载/加载主模型时，每次恢复都会
    /// 新建 MLXLLMService 并各自预热。实例锁挡不住跨实例并发，三段 7k-token
    /// prefill 同时压进 GPU 会把单次 60s 拖到 10~18 分钟（实测日志）。所有
    /// 实例共享这把 gate，保证同一时刻全进程只有一段预热 GPU 工作在执行。
    private static let warmupGate = AsyncGate()
    /// 预热进度回调（UI 状态栏）；只在 warmup 关键 stage 调用。
    private var warmupProgressHandler: (@Sendable (String) -> Void)?

    /// 会话级生成硬屏障：同一 service（同一 KV cache/会话）内，新一轮 prefill
    /// 必须等上一轮 generation Task 真正退出才能开始。此前只靠"Agent 串行驱动"
    /// 的注释约定，但取消是协作式的：AppModel.isRunning 在底层 Task 退出前就会
    /// 重置，新一轮 prefill 与上一轮 decode 可并发踩同一模型数组状态，触发
    /// MLX "[eval] Attempting to eval an array without a primitive" 崩溃。
    /// 只在本实例内串行——隔离副本是不同实例，其并发 decode 是设计允许的。
    private let generationGateLock = NSLock()
    private var activeGeneration: Task<Void, Never>?

    private func registerGeneration(_ task: Task<Void, Never>) {
        generationGateLock.lock()
        activeGeneration = task
        generationGateLock.unlock()
    }

    private func waitForPreviousGeneration() async {
        generationGateLock.lock()
        let previous = activeGeneration
        generationGateLock.unlock()
        _ = await previous?.value
    }
    /// 请求级 thinking 覆盖用的持久副本（按 thinking 值缓存）。
    /// 旧实现每次 options 调用都新建副本且 `kvReuse=false`：连续 3 次空正文
    /// 重试就是 3 次全量 prefill（4B 模型真机实测约 80s/次）。副本与主服务
    /// 各自持有独立 KV/轨迹，缓存它不会污染常驻会话。
    private let thinkingCopyLock = NSLock()
    private var thinkingCopies: [Bool: MLXLLMService] = [:]

    /// 复用稳定 system 前缀的隔离副本池。
    ///
    /// 知识图谱抽取的 system prompt 整轮不变，但每个切片都是一次独立请求。
    /// 旧实现每个请求新建副本（没有预热快照），导致每片都要重新 prefill
    /// system 段。这里按「system prompt + tools + thinking」缓存已预热的副本：
    /// 首次借出时预热一次，之后每个请求从快照复制，只 prefill 切片正文。
    private struct IsolatedPoolKey: Hashable {
        let systemPrompt: String
        let toolsKey: String
        let thinking: Bool
    }
    private var isolatedPool: [IsolatedPoolKey: [MLXLLMService]] = [:]
    private let isolatedPoolLock = NSLock()
    /// 每个前缀最多保留的空闲副本数：并发路数上限 4，留 2 个足够周转。
    private static let maxIdleIsolatedCopies = 2
    /// 预热时保留「未推进前缀 KV 快照」的最大 token 数。历史折叠/滑窗重建缓存时
    /// 从这份快照复制，只 prefill 动态历史，避免重算整段 system+tools。
    /// 快照是常驻 KV 副本，上限是「折叠重建速度」与「常驻内存翻倍」的取舍。
    private static let warmupSnapshotMaxTokens = 10_240

    private func setActiveWarmup(_ task: Task<Void, Error>?, signature: String? = nil) {
        warmupLock.lock()
        activeWarmup = task
        activeWarmupSignature = signature
        warmupLock.unlock()
    }

    private func currentWarmup() -> Task<Void, Error>? {
        warmupLock.lock(); defer { warmupLock.unlock() }
        return activeWarmup
    }

    /// 若已有同签名的在途预热，返回它供调用方直接 await（不另起 GPU prefill）。
    private func matchingWarmup(signature: String) -> Task<Void, Error>? {
        warmupLock.lock(); defer { warmupLock.unlock() }
        guard activeWarmupSignature == signature, let task = activeWarmup else { return nil }
        return task
    }

    public init(
        directory: URL,
        modelName: String,
        maxTokens: Int,
        topP: Double = 0.95,
        minP: Double = 0.05,
        topK: Int = 20,
        repetitionPenalty: Double = 1.0,
        enableThinking: Bool = true,
        contextWindow: Int = 32768,
        promptBatchSize: Int = 0,
        kvReuse: Bool = true,
        kvInt8: Bool = true,
        guidedToolArguments: Bool = false,
        auxiliary: Bool = false
    ) {
        self.directory = directory
        self.modelName = modelName
        self.isMiniCPM5 = Self.isMiniCPM5Directory(directory)
        self.isAuxiliary = auxiliary
        self.identifier = "local:mlx:\(modelName)"
        self.maxTokens = max(1, maxTokens)
        self.contextWindow = max(1024, contextWindow)
        self.topP = Float(max(0, min(1, topP)))
        self.minP = Float(max(0, min(1, minP)))
        self.topK = max(0, topK)
        self.repetitionPenalty = Float(max(0, repetitionPenalty))
        self.enableThinking = enableThinking
        self.promptBatchSize = max(0, promptBatchSize)
        self.kvReuse = kvReuse
        self.kvInt8 = kvInt8
        self.guidedToolArguments = guidedToolArguments
        self.state = LLMLoadState()
    }

    /// 共享已加载权重的轻量副本：独立持有 KV/session，用于并行的一次性请求。
    ///
    /// 只有 `state` 共享；`rawCache`、会话轨迹等仍各自独立，因此不会互相污染。
    private init(sharing other: MLXLLMService, enableThinking: Bool,
                 kvReuse: Bool = false) {
        self.directory = other.directory
        self.modelName = other.modelName
        self.isMiniCPM5 = other.isMiniCPM5
        self.isAuxiliary = other.isAuxiliary
        self.identifier = other.identifier
        self.maxTokens = other.maxTokens
        self.topP = other.topP
        self.minP = other.minP
        self.topK = other.topK
        self.repetitionPenalty = other.repetitionPenalty
        self.enableThinking = enableThinking
        self.contextWindow = other.contextWindow
        self.promptBatchSize = other.promptBatchSize
        // 一次性并行请求不能复用其它分片的 KV；持久的 thinking 副本则允许
        // 在自己独立的轨迹上跨轮复用。
        self.kvReuse = kvReuse
        self.kvInt8 = other.kvInt8
        self.guidedToolArguments = other.guidedToolArguments
        self.state = other.state
    }

    // MARK: - LLMService

    public func chatStream(
        messages: [ChatMessage],
        tools: [JSONValue],
        temperature: Double
    ) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        makeChatStream(messages: messages, tools: tools,
                       temperature: temperature, completion: nil)
    }

    /// 带「生成任务真正结束」信号的内部实现。
    ///
    /// 隔离池在归还副本前会调用 `resetSessionForPool()`；如果只等
    /// `continuation.finish()`（消费者恢复）就重置，底层 MLX 生成可能仍在
    /// 另一个线程收尾，`rawCache` 的释放会与生成并发，实测触发
    /// `resetSessionForPool` 内 SIGSEGV。`completion` 在生成 Task 完全退出后
    /// 才 signal，隔离池据此实现「先停稳，再重置」。
    func makeChatStream(
        messages: [ChatMessage],
        tools: [JSONValue],
        temperature: Double,
        completion: StreamCompletion?
    ) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let directory = self.directory
            let isMiniCPM5 = self.isMiniCPM5
            let enableThinking = self.enableThinking
            let maxTokens = self.maxTokens
            let topP = self.topP
            let minP = self.minP
            let topK = self.topK
            let repetitionPenalty = self.repetitionPenalty
            let modelName = self.modelName
            let contextWindow = self.contextWindow
            let kvReuse = self.kvReuse
            let kvInt8 = self.kvInt8
            let promptBatchSize = self.promptBatchSize
            let state = self.state
            // 文本兜底只接受本请求声明过的工具名，避免模型把普通 JSON
            // （例如回答里的 {"name": ...}）误判成工具调用。
            let allowedToolNames = Set(tools.compactMap {
                $0["function"]?["name"]?.stringValue
            })

            // 取消时直接终止底层 MLX 生成，避免用户点「终止」后还要等下一个 token。
            let innerTask = InnerTaskBox()
            let task = Task {
                defer { completion?.signal() }
                // 生成中断抢救记账：截断/取消发生时，prompt 段的 KV 仍然
                // 有效（内核重试只在历史末尾追加纠错提示）。可裁剪缓存
                // 裁掉已生成部分保留 prompt，重试的 prefill 只剩增量；
                // 不可裁剪缓存（Qwen3.5 MambaCache）无法撤销生成段，
                // 只能整体丢弃（维持旧行为）。
                var activeCache: [KVCache]?
                var activePromptTokens = 0
                var activePromptTokenIDs: [Int]?
                var activeTranscript: [ChatMessage] = []
                var activeToolsKey: String?
                var activeIterator: StatefulTokenIterator?
                do {
                    try Task.checkCancellation()
                    // 启动期间发出的请求排队等预热完成：预热已把 system+tools
                    // 前缀算好，这里就能直接增量续写，不必全量 prefill 20s。
                    if let warmup = self.currentWarmup() {
                        try? await warmup.value
                    }
                    // 会话级硬屏障：等上一轮的 MLX generation Task 真正退出，再进入
                    // 本轮 prefill/tokenize。避免取消协作式导致的"旧轮 decode 未退、
                    // 新轮 prefill 已入"并发踩踏（本次 SIGTRAP 崩溃的根因）。
                    await self.waitForPreviousGeneration()
                    try Task.checkCancellation()
                    let container = try await state.container(directory: directory)
                    let probe = try await state.templateProbe(
                        container: container,
                        enableThinking: enableThinking
                    )

                    let mlxMessages = Self.makeChatMessages(messages)
                    let toolSpecs = Self.makeToolSpecs(tools)
                    let toolsKey = Self.toolsKey(tools)
                    let thinkingContext: [String: any Sendable] = [
                        "enable_thinking": enableThinking
                    ]

                    var transcriptAfter: [ChatMessage] = []
                    var deltaMlx: [Chat.Message] = []
                    var hasDelta = false
                    var common = 0
                    var rebuild = !kvReuse || rawCache == nil || sessionTranscript.isEmpty
                    var rebuildReason = !kvReuse ? "kv-reuse-disabled"
                        : rawCache == nil ? "no-cache" : "no-transcript"

                    var prepared: LMInput?
                    var totalPromptTokens = 0
                    var cachedPromptTokens = 0
                    var reuseCache = false
                    var prefixReuse = false

                    // ---- Token 级前缀匹配（可裁剪缓存：形态①②③统一） ----
                    // 把新 prompt 渲染成完整 token 序列，与缓存当前表示的序列
                    // （prompt + 生成）做严格前缀对比：缓存是新 prompt 的前缀 →
                    // 只预填增量（①，常态多轮追加）；新 prompt 更短（回退/收缩
                    // 重试）或中途分叉（动态上下文改写历史）→ 裁到公共前缀复用，
                    // 只重算其后的一小段（②③）。相比消息级匹配，assistant 段
                    // 逐 token 验证，不再依赖「生成内容已在缓存」的消息级假设。
                    // 不可裁剪的混合缓存（Qwen3.5 MambaCache 等）走下方消息级匹配。
                    var tokenReused = false
                    var prerenderedInput: LMInput?
                    var prerenderedTokens: [Int] = []
                    // 提交缓存时记录「本轮实际喂入的完整 prompt token 序列」，
                    // 供下一轮 token 级前缀匹配；消息级 delta 路径拿不到完整
                    // 序列，置空（该路径只用于不可裁剪缓存，序列本来就不参与）。
                    var promptTokensForCache: [Int]? = nil
                    if kvReuse, rawState == nil,
                       let existing = rawCache, !existing.isEmpty,
                       cachedToolsKey == toolsKey, !cachedTokens.isEmpty,
                       existing.allSatisfy({ $0.isTrimmable }) {
                        do {
                            let full = try await container.prepare(input: UserInput(
                                chat: mlxMessages, tools: toolSpecs,
                                additionalContext: thinkingContext))
                            let tokens = full.text.tokens.asArray(Int.self)
                            prerenderedInput = full
                            prerenderedTokens = tokens
                            let commonTokens = Self.commonTokenPrefix(tokens, cachedTokens)
                            // 完全相等 = 没有新消息，放弃复用走重建（保持既有语义）。
                            if commonTokens > 0, commonTokens < tokens.count {
                                let stale = cachedTokens.count - commonTokens
                                if stale > 0 { _ = existing.map { $0.trim(stale) } }
                                let reuseLen = existing.first?.offset ?? 0
                                // 裁剪结果与预期不符（窗口淘汰等）→ 弃用走重建。
                                if reuseLen == commonTokens,
                                   tokens.count <= contextWindow - 512 {
                                    prepared = LMInput(tokens: full.text.tokens[reuseLen...])
                                    totalPromptTokens = tokens.count
                                    cachedPromptTokens = reuseLen
                                    reuseCache = true
                                    tokenReused = true
                                    promptTokensForCache = tokens
                                    // 轨迹与消息列表同步：回退消息级匹配时前缀
                                    // 仍然成立，不会误判 unexpected-assistant。
                                    transcriptAfter = messages
                                    common = reuseLen
                                    AgentLog.info("[mlx-kv] token-reuse cached=\(reuseLen) "
                                        + "delta=\(tokens.count - reuseLen) "
                                        + "stale=\(stale)")
                                } else {
                                    AgentLog.info("[mlx-kv] token-trim-rejected "
                                        + "expect=\(commonTokens) offset=\(reuseLen)")
                                }
                            }
                        } catch {
                            // 渲染失败：回退消息级匹配/重建。
                            prerenderedInput = nil
                            prerenderedTokens = []
                        }
                    }

                    // ---- 消息级匹配（不可裁剪缓存的形态①） ----
                    // 判断能否在已有 raw KV cache 上继续追加。只追加 user/tool
                    // 消息：assistant 已经由上一轮生成并存在于缓存里。
                    if !tokenReused {
                    // 工具清单参与 template 的 system 前缀渲染；变化后不能复用旧缓存。
                    if !rebuild, let cachedToolsKey, cachedToolsKey != toolsKey {
                        rebuild = true
                        rebuildReason = "tools-changed"
                    }
                    if !rebuild {
                        common = Self.commonPrefixLength(messages, sessionTranscript)
                        if common < min(messages.count, sessionTranscript.count) {
                            // 前缀在轨迹中段分叉：本应走 delta 追加的调用被迫
                            // 全量重建。输出分叉点两侧消息便于定位改写历史的调用方。
                            let a = messages[common], b = sessionTranscript[common]
                            AgentLog.warning("[mlx-kv] prefix-mismatch at \(common): "
                                + "msg=\(a.role.rawValue)|\(String(a.content.prefix(120))) "
                                + "vs cached=\(b.role.rawValue)|\(String(b.content.prefix(120)))")
                        }
                        if common == 0 {
                            rebuild = true
                            rebuildReason = "no-common-prefix"
                        } else {
                            transcriptAfter = sessionTranscript
                            var feedStart = common
                            if pendingGeneratedAssistant,
                               common < messages.count,
                               messages[common].role == .assistant {
                                transcriptAfter.append(messages[common])
                                feedStart = common + 1
                            }
                            if feedStart < messages.count {
                                let rest = Array(messages[feedStart...])
                                // 出现未缓存的 assistant 说明轨迹错位；直接重建，
                                // 否则后续 tool 结果会失去对应的调用消息。
                                if rest.contains(where: { $0.role == .assistant }) {
                                    rebuild = true
                                    rebuildReason = "unexpected-assistant"
                                } else if let rewritten = Self.makeDeltaMessages(
                                    Array(mlxMessages[feedStart...])), !rewritten.isEmpty {
                                    deltaMlx = rewritten
                                    hasDelta = true
                                    transcriptAfter.append(contentsOf: rest)
                                    if cachedTokenCount + Self.estimateTranscript(rest)
                                        > contextWindow - 512 {
                                        rebuild = true
                                        rebuildReason = "context-limit"
                                    }
                                } else {
                                    rebuild = true
                                    rebuildReason = "empty-delta"
                                }
                            } else {
                                rebuild = true
                                rebuildReason = "no-new-messages"
                            }
                        }
                    }
                    }

                    let model = await container.perform {
                        UncheckedSendableBox($0.model)
                    }.value
                    let tokenizer = await container.tokenizer
                    let modelConfiguration = await container.configuration
                    // 只有 opt-in 且本轮带 tools 时才挂载约束；其余路径零开销。
                    let guided = guidedComponents(tokenizer: tokenizer, tools: tools)

                    if !rebuild, hasDelta, !tokenReused {
                        do {
                            let deltaInput = try await container.prepare(input: UserInput(
                                chat: deltaMlx,
                                tools: nil,
                                additionalContext: thinkingContext))
                            let deltaTokens = deltaInput.text.tokens.size
                            let cacheTokens = cachedTokenCount
                            if cacheTokens + deltaTokens <= contextWindow - 512 {
                                prepared = deltaInput
                                totalPromptTokens = cacheTokens + deltaTokens
                                cachedPromptTokens = cacheTokens
                                reuseCache = true
                            }
                        } catch {
                            reuseCache = false
                        }
                    }
                    if prepared == nil || !reuseCache {
                        // token 级匹配已渲染过完整输入时直接复用，避免二次渲染。
                        let fullInput: LMInput
                        let fullTokens: [Int]
                        if let pre = prerenderedInput, !prerenderedTokens.isEmpty,
                           pre.text.tokens.size == prerenderedTokens.count {
                            fullInput = pre
                            fullTokens = prerenderedTokens
                        } else {
                            let rendered = try await container.prepare(input: UserInput(
                                chat: mlxMessages,
                                tools: toolSpecs,
                                additionalContext: thinkingContext))
                            fullInput = rendered
                            fullTokens = rendered.text.tokens.asArray(Int.self)
                        }
                        transcriptAfter = messages
                        totalPromptTokens = fullTokens.count
                        promptTokensForCache = fullTokens
                        // 硬性上下文保护：宁可本轮明确报错，也不让 KV 无限增长。
                        guard fullTokens.count <= contextWindow - 512 else {
                            throw AgentError.llm(
                                "prompt \(fullTokens.count) tokens 超过上下文预算 \(contextWindow)")
                        }
                        cachedPromptTokens = 0
                        // 历史折叠/滑窗会改写消息前缀，但 system+tools 前缀没变。
                        // 命中快照时只 prefill 动态历史，避免再次花几十秒算 4~5k token。
                        if warmupCacheSnapshot != nil,
                           warmupToolsKey == toolsKey,
                           !warmupTokens.isEmpty,
                           fullTokens.count > warmupTokens.count,
                           Array(fullTokens.prefix(warmupTokens.count)) == warmupTokens {
                            prefixReuse = true
                            cachedPromptTokens = warmupTokens.count
                            prepared = LMInput(
                                tokens: fullInput.text.tokens[warmupTokens.count...])
                            AgentLog.info("[mlx-kv] prefix-reuse cached=\(warmupTokens.count) "
                                + "delta=\(fullTokens.count - warmupTokens.count)")
                        } else {
                            prepared = fullInput
                            // 真正的全量重建才报 rebuild；warmup 快照命中时只
                            // 预填动态历史，不算重建。
                            AgentLog.info("[mlx-kv] rebuild reason=\(rebuildReason) "
                                + "messages=\(messages.count) common=\(common) "
                                + "cached=\(cachedTokenCount) transcript=\(sessionTranscript.count)")
                        }
                    }
                    guard let input = prepared else {
                        throw AgentError.llm("本地输入准备失败")
                    }

                    // 生成预算不足时抛 context 错误交给内核收缩历史，
                    // 而不是用 max(256,…) 硬撑：KV 越界 + 空正文反复重试。
                    let remainingContext = contextWindow - totalPromptTokens - 64
                    guard remainingContext >= 256 else {
                        throw AgentError.llm("MLX 生成预算不足：prompt 已占 "
                            + "\(totalPromptTokens)/\(contextWindow)（context window），"
                            + "需要收缩历史后重试")
                    }
                    let tokenBudget = remainingContext
                    let parameters = Self.parameters(
                        maxTokens: min(maxTokens, tokenBudget),
                        temperature: temperature, topP: topP, topK: topK,
                        minP: minP, repetitionPenalty: repetitionPenalty,
                        promptBatchSize: effectivePrefillChunkSize(requested: promptBatchSize),
                        kvInt8: kvInt8)

                    let cache: [KVCache]
                    let state: LMOutput.State?
                    if prefixReuse, let snapshot = warmupCacheSnapshot {
                        // 每次重建都从原始快照复制，不能推进快照本身。
                        cache = snapshot.map { $0.copy() }
                        state = warmupStateSnapshot
                    } else if reuseCache, let existing = rawCache {
                        cache = existing
                        state = rawState
                    } else {
                        cache = Self.stabilizeQuantizedCache(
                            try model.newCache(parameters: parameters),
                            kvInt8: kvInt8)
                        state = nil
                    }

                    // MiniCPM5 + 16GB：库默认 prepare 把整段 prompt 的多个 chunk
                    // 异步排进 GPU 队列后才统一 eval，单个 command buffer 会触发
                    // Metal GPU Timeout。这里改成每块同步排空；只用 MiniCPM5 的
                    // 隐藏态前向，跳过从未使用的 lm_head，降低临时显存峰值。
                    var stagedProcessed = 0
                    var stagedMS = 0
                    var iteratorInput = input
                    var iteratorState = state
                    if isMiniCPM5 {
                        let tokens = input.text.tokens.asArray(Int.self)
                        let staged = try withError {
                            try stagedMiniCPM5Prefill(
                                tokens: tokens, model: model, cache: cache,
                                stepSize: promptBatchSize,
                                reserveLast: 1)
                        }
                        stagedProcessed = staged.processed
                        stagedMS = Int(staged.elapsed * 1000)
                        if stagedProcessed > 0 {
                            iteratorInput = LMInput(
                                tokens: input.text.tokens[stagedProcessed...])
                        }
                    }

                    // prefill 阶段的 TokenIterator.init 内部走裸 eval()，MLX 底层错误
                    // （如与上一轮 decode 并发时的 "eval an array without a primitive"）
                    // 若不经 task-local handler 就会落到全局 fatalError 直接杀进程。
                    // 用 withError 把这段同步求值包起来，转成可捕获的 Swift 错误，
                    // 交由下方 catch 统一取消生成/丢弃缓存，而不是崩溃。
                    let iterator = try withError {
                        try TokenIterator(
                            input: iteratorInput, model: model, cache: cache, state: iteratorState,
                            parameters: parameters,
                            components: guided?.components ?? GenerationComponents())
                    }
                    let wrapped = StatefulTokenIterator(iterator: iterator)
                    // 预填充后、生成前的状态，供下一次调用接续。
                    rawState = wrapped.state
                    activeCache = cache
                    activePromptTokens = totalPromptTokens
                    activePromptTokenIDs = promptTokensForCache
                    activeTranscript = transcriptAfter
                    activeToolsKey = toolsKey
                    activeIterator = wrapped

                    // MLX 生成线程里 GrammarLogitProcessor.didSample 会调用
                    // token.item(Int.self)，它在 MLX 底层走同步 eval；一旦底层报错
                    // 而没有 task-local handler，就会落到全局 fatalError 直接杀进程。
                    // generateTask 内部用 Task {} 继承 task-local，所以在这里安装
                    // 生成期专用 handler：记录错误 + 立刻取消生成，随后由流末尾的
                    // check() 抛给现有 catch 统一丢弃 KV/失败，而不是崩溃。
                    let mlxGenerationError = MLXGenerationErrorBox()
                    let generated = withErrorHandler({ message in
                        AgentLog.error("[mlx] generation eval error: \(message)")
                        mlxGenerationError.record(message)
                        innerTask.cancel()
                    }) {
                        MLXLMCommon.generateTask(
                            promptTokenCount: stagedProcessed + iteratorInput.text.tokens.size,
                            modelConfiguration: modelConfiguration,
                            tokenizer: tokenizer,
                            iterator: wrapped,
                            tools: toolSpecs,
                            toolCallPolicy: parameters.toolCallPolicy)
                    }
                    let stream = generated.0
                    let generationTask = generated.1
                    innerTask.task = generationTask
                    // 极小概率：生成任务在挂载前就报错，handler 时 innerTask 还是空的；
                    // 这里补一次 check，保证错误不会被当成正常收尾。
                    try mlxGenerationError.check()
                    // 登记到会话级屏障：下一轮 prefill 前会 await 它真正退出。
                    self.registerGeneration(generationTask)
                    // 竞态兜底：外层取消可能发生在生成任务挂载之前。
                    try Task.checkCancellation()
                    AgentLog.info("[mlx-kv] reuse=\(reuseCache || prefixReuse) cached=\(cachedPromptTokens) "
                        + "delta=\(totalPromptTokens - cachedPromptTokens) "
                        + "prefill_ms=\(Int(wrapped.promptPrefillTime * 1000)) "
                        + "staged_ms=\(stagedMS) staged=\(stagedProcessed) "
                        + "common=\(common) transcript=\(sessionTranscript.count)")

                    var thinkSplitter = ThinkSplitter(startInThink: probe.startInThink)
                    var contentSanitizer = ContentSanitizer()
                    var rawContent = probe.generationPrefix
                    var collectedCalls: [ToolCall] = []
                    var rejectedDetail: String?
                    /// 仅 `.glm4` 格式：上游 parser 会把零参数调用误拒，
                    /// 库在 rawTextPreview 里保留了原文，收尾时按 GLM47 恢复。
                    var glm4RejectedPreviews: [String] = []
                    var rejectedTextPreviews: [String] = []
                    var usage: [String: Int] = [:]

                    for await generation in stream {
                        try Task.checkCancellation()
                        try mlxGenerationError.check()
                        switch generation {
                        case .chunk(let text):
                            rawContent += text
                            for piece in thinkSplitter.feed(text) {
                                if piece.reasoning {
                                    if !piece.text.isEmpty {
                                        continuation.yield(LLMStreamEvent(
                                            kind: .reasoning,
                                            content: piece.text
                                        ))
                                    }
                                } else {
                                    for visible in contentSanitizer.feed(piece.text) where !visible.isEmpty {
                                        continuation.yield(LLMStreamEvent(
                                            kind: .content,
                                            content: visible
                                        ))
                                    }
                                }
                            }

                        case .toolCall(let call):
                            collectedCalls.append(Self.toToolCall(call))

                        case .rejectedToolCall(let rejected):
                            // 不立即失败：部分模型的工具调用只出现在文本里，
                            // 先记录，流结束后再尝试文本解析兜底。
                            let name = rejected.toolName.map { "（工具：\($0)）" } ?? ""
                            rejectedDetail = name + (rejected.detail ?? rejected.reason.rawValue)
                            // GLM4 的零参数恢复沿用既有路径；其它格式的原文一并收集，
                            // 供收尾时做通用文本兜底（MiniCPM 等裸 <function> 方言）。
                            if rejected.format == .glm4 {
                                glm4RejectedPreviews.append(rejected.rawTextPreview)
                            } else if !rejected.rawTextPreview.isEmpty {
                                rejectedTextPreviews.append(rejected.rawTextPreview)
                            }
                            AgentLog.info("[mlx] rejectedToolCall format=\(rejected.format) "
                                + "tool=\(name) preview=\(String(rejected.rawTextPreview.prefix(120)))")

                        case .reasoning(let text):
                            // 3.33+ 把 think 段作为独立事件发出（无分隔符）。
                            if !text.isEmpty {
                                continuation.yield(LLMStreamEvent(
                                    kind: .reasoning, content: text))
                            }
                        case .steering:
                            break
                        case .info(let info):
                            let promptTokens = cachedPromptTokens + info.promptTokenCount
                            let total = promptTokens + info.generationTokenCount
                            usage = [
                                "prompt_tokens": promptTokens,
                                "completion_tokens": info.generationTokenCount,
                                "total_tokens": total,
                                "tokens_per_second": Int(info.tokensPerSecond),
                                "cached_prompt_tokens": cachedPromptTokens,
                            ]
                            AgentLog.info(
                                "[mlx] prompt=\(promptTokens) "
                                + "cached=\(cachedPromptTokens) "
                                + "generated=\(info.generationTokenCount) "
                                + "tps=\(Int(info.tokensPerSecond))")
                        }
                    }

                    // 收尾：输出剩余缓冲；若仍处于 tool 标签内则丢弃未完成的块。
                    for piece in thinkSplitter.flush() {
                        let events: [LLMStreamEvent]
                        if piece.reasoning {
                            events = piece.text.isEmpty ? [] : [
                                LLMStreamEvent(kind: .reasoning, content: piece.text)
                            ]
                        } else {
                            events = contentSanitizer.feed(piece.text).map {
                                LLMStreamEvent(kind: .content, content: $0)
                            }
                        }
                        for event in events where !event.content.isEmpty {
                            continuation.yield(event)
                        }
                    }
                    for visible in contentSanitizer.flush() where !visible.isEmpty {
                        continuation.yield(LLMStreamEvent(kind: .content, content: visible))
                    }

                    // 框架没解析出结构化 tool call 时，尝试从原始文本提取
                    // <tool_call>{...}</tool_call> / 裸 <function> / JSON 围栏。
                    var finalCalls = collectedCalls
                    if finalCalls.isEmpty {
                        finalCalls = Self.extractTextToolCalls(
                            rawContent, allowedNames: allowedToolNames)
                    }
                    // MiniCPM 等方言被框架 reject 时，原文只在 rawTextPreview 里，
                    // rawContent 未必含完整调用——从被拒原文再兜底一次。
                    if finalCalls.isEmpty {
                        for preview in rejectedTextPreviews {
                            finalCalls.append(contentsOf: Self.extractTextToolCalls(
                                preview, allowedNames: allowedToolNames))
                        }
                        if !finalCalls.isEmpty {
                            AgentLog.info("[mlx] 从 rejected 原文恢复工具调用 "
                                + "count=\(finalCalls.count)")
                        }
                    }
                    // 诊断：本轮生成尾部与解析结果（排查新模型工具方言）。
                    if finalCalls.isEmpty, !rawContent.isEmpty {
                        AgentLog.info("[mlx] 工具调用诊断 rawTail=\(String(rawContent.suffix(300)))")
                    }
                    // 仅 GLM4：上游 GLM4ToolCallParser 要求至少一个 <arg_key>，
                    // Spark-X2.6 的零参数工具（<tool_call>name</tool_call>）会被
                    // 误判为 malformedSyntax。库把完整 payload 保留在
                    // RejectedToolCall.rawTextPreview，这里按 GLM47 方言恢复；
                    // 恢复成功即 truncated=false，内核不再注入「工具调用被截断」
                    // 的误导提示，也不会关思考、清空 KV 重复全量 prefill。
                    if finalCalls.isEmpty, !glm4RejectedPreviews.isEmpty {
                        for preview in glm4RejectedPreviews {
                            finalCalls.append(contentsOf: LocalToolCallParser.recoverGLM4(
                                from: preview, allowedNames: allowedToolNames))
                        }
                        if !finalCalls.isEmpty {
                            AgentLog.info("[mlx] glm4 恢复零参数工具调用 "
                                + "count=\(finalCalls.count)")
                        }
                    }
                    // 框架拒绝了工具调用、文本兜底也提不出完整调用时，视为生成被
                    // 截断：不直接失败终止本轮，交给内核按「截断」重试。
                    let truncated = finalCalls.isEmpty && rejectedDetail != nil
                    if truncated {
                        AgentLog.warning("[mlx] 工具调用未完成（\(rejectedDetail ?? "?")），请求重新生成")
                    }

                    _ = await innerTask.task?.value
                    try mlxGenerationError.check()
                    // 释放已完成的底层生成任务，避免服务长期持有其闭包与流。
                    innerTask.task = nil
                    if truncated {
                        // 半截工具调用不会进入消息轨迹，继续复用这段缓存会让
                        // 下一轮从残缺 payload 之后接着生成。但 prompt 段的 KV
                        // 仍然有效：可裁剪缓存裁掉已生成的部分保留 prompt，
                        // 内核重试（相同历史 + 末尾追加纠错提示）经 token 级
                        // 前缀匹配命中整段 prompt，重试 prefill 只剩增量。
                        let generated = activeIterator?.tokenCount ?? 0
                        if let salvage = activeCache, generated > 0,
                           salvage.allSatisfy({ $0.isTrimmable }) {
                            let trimmed = salvage.map { $0.trim(generated) }
                            if trimmed.allSatisfy({ $0 == generated }) {
                                rawCache = salvage
                                rawState = nil
                                cachedTokenCount = activePromptTokens
                                cachedTokens = activePromptTokenIDs ?? []
                                sessionTranscript = activeTranscript
                                pendingGeneratedAssistant = false
                                cachedToolsKey = activeToolsKey
                                AgentLog.info("[mlx-kv] truncated 抢救：保留 "
                                    + "prompt=\(activePromptTokens) 裁生成=\(generated)")
                            } else {
                                invalidateKVCache()
                            }
                        } else {
                            // 不可裁剪缓存（Qwen3.5 MambaCache）无法撤销生成段。
                            invalidateKVCache()
                        }
                    } else {
                        // 成功后才提交缓存与轨迹；下一次调用可直接在其后追加。
                        rawCache = cache
                        rawState = wrapped.state
                        cachedTokenCount = totalPromptTokens + wrapped.tokenCount
                        // token 级前缀匹配需要「prompt + 生成」的完整 token 序列；
                        // 拿不到完整序列（消息级 delta 路径）时置空，下一轮回退
                        // 消息级匹配。
                        if let promptTokens = promptTokensForCache {
                            cachedTokens = promptTokens + wrapped.generatedTokens
                        } else {
                            cachedTokens = []
                        }
                        sessionTranscript = transcriptAfter
                        pendingGeneratedAssistant = true
                        cachedToolsKey = toolsKey
                    }

                    continuation.yield(LLMStreamEvent(
                        kind: .done,
                        toolCalls: finalCalls,
                        usage: usage,
                        rawContent: rawContent,
                        truncated: truncated
                    ))
                    continuation.finish()
                } catch {
                    // 取消/失败也要先等生成 Task 真正退出，再裁剪/丢弃缓存；
                    // 否则可能与仍在收尾的 MLX 生成并发释放 KV cache
                    //（SIGSEGV 于 objc_destructInstance / resetSessionForPool）。
                    let pendingGeneration = innerTask.task
                    innerTask.cancel()
                    _ = await pendingGeneration?.value
                    innerTask.task = nil
                    // 取消/失败时缓存已部分推进。prompt 段 KV 仍然有效：
                    // 可裁剪缓存裁掉已生成的部分保留 prompt（内核重试/下一轮
                    // 消息 = 原历史 + 新输入，token 级前缀命中 prompt，只补
                    // 增量）；不可裁剪缓存只能整体丢弃重建。
                    let generated = activeIterator?.tokenCount ?? 0
                    if let salvage = activeCache, generated > 0,
                       salvage.allSatisfy({ $0.isTrimmable }) {
                        let trimmed = salvage.map { $0.trim(generated) }
                        if trimmed.allSatisfy({ $0 == generated }) {
                            rawCache = salvage
                            rawState = nil
                            cachedTokenCount = activePromptTokens
                            cachedTokens = activePromptTokenIDs ?? []
                            sessionTranscript = activeTranscript
                            pendingGeneratedAssistant = false
                            cachedToolsKey = activeToolsKey
                            AgentLog.info("[mlx-kv] 中断抢救：保留 prompt=\(activePromptTokens) "
                                + "裁生成=\(generated)（\(String(describing: type(of: error))))")
                            continuation.finish(throwing: Self.mapError(error, modelName: modelName))
                            return
                        }
                    }
                    AgentLog.warning("[mlx-kv] 中断丢弃缓存重建: "
                        + "\(String(describing: type(of: error))) "
                        + "\(String(describing: error).prefix(160))")
                    rawCache = nil
                    rawState = nil
                    cachedTokenCount = 0
                    cachedTokens = []
                    sessionTranscript = []
                    pendingGeneratedAssistant = false
                    cachedToolsKey = nil
                    continuation.finish(throwing: Self.mapError(error, modelName: modelName))
                }
            }
            continuation.onTermination = { _ in
                innerTask.cancel()
                task.cancel()
            }
        }
    }

    public func chatStream(
        messages: [ChatMessage],
        tools: [JSONValue],
        temperature: Double,
        options: LLMRequestOptions
    ) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        let thinking = options.enableThinking ?? enableThinking
        // 覆盖 thinking 或要求独立会话时，用共享权重的副本跑一次完整请求：
        // 既不会改动常驻会话的 KV，也能让多个摘要分片真正并行。
        guard options.isolated || thinking != enableThinking else {
            return chatStream(messages: messages, tools: tools, temperature: temperature)
        }
        if options.isolated {
            let systemPrompt = messages.first(where: { $0.role == .system })?.content ?? ""
            // 没有 system 前缀可复用（描述归纳、关键词抽取）：维持一次性副本，
            // 这类请求的 user 段各不相同，复用同一份缓存没有收益。
            guard !systemPrompt.isEmpty else {
                let isolated = MLXLLMService(sharing: self, enableThinking: thinking)
                return isolated.chatStream(messages: messages, tools: tools,
                                           temperature: temperature)
            }
            // 抽取类请求：system prompt 整轮稳定，复用预热好的前缀快照。
            return isolatedSessionStream(messages: messages, tools: tools,
                                         temperature: temperature,
                                         systemPrompt: systemPrompt,
                                         thinking: thinking)
        }
        // 仅覆盖 thinking（空正文重试等）：复用持久副本。它与主服务各自
        // 持有独立 KV/轨迹，但副本内部允许跨轮前缀复用，避免每次重试都
        // 重跑整段 prefill。
        thinkingCopyLock.lock()
        let copy: MLXLLMService
        if let existing = thinkingCopies[thinking] {
            copy = existing
        } else {
            copy = MLXLLMService(sharing: self, enableThinking: thinking,
                                 kvReuse: true)
            thinkingCopies[thinking] = copy
        }
        thinkingCopyLock.unlock()
        return copy.chatStream(messages: messages, tools: tools,
                               temperature: temperature)
    }

    /// 复用稳定 system 前缀的隔离会话流。
    ///
    /// 借出副本时它已经预热过 system 前缀；请求结束只丢弃本轮生成段
    /// （`invalidateKVCache` 保留预热快照），再把副本归还池中。
    private func isolatedSessionStream(
        messages: [ChatMessage],
        tools: [JSONValue],
        temperature: Double,
        systemPrompt: String,
        thinking: Bool
    ) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        let key = IsolatedPoolKey(systemPrompt: systemPrompt,
                                  toolsKey: Self.toolsKey(tools),
                                  thinking: thinking)
        return AsyncThrowingStream { continuation in
            let task = Task { [self] in
                do {
                    let copy = try await borrowIsolatedCopy(
                        key: key, systemPrompt: systemPrompt,
                        tools: tools, thinking: thinking)
                    let completion = StreamCompletion()
                    for try await event in copy.makeChatStream(
                        messages: messages, tools: tools, temperature: temperature,
                        completion: completion) {
                        continuation.yield(event)
                    }
                    // 必须等底层生成 Task 完全退出后再重置：消费者在
                    // `continuation.finish()` 后可能先于生成 Task 收尾恢复，
                    // 此时复位 rawCache 会与 MLX 生成线程并发释放缓存
                    //（1.3.20 实测 SIGSEGV 于 resetSessionForPool）。
                    await completion.wait()
                    // 只清本轮生成段与轨迹，预热快照仍在，下个切片直接复用。
                    copy.resetSessionForPool()
                    returnIsolatedCopy(copy, key: key)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func borrowIsolatedCopy(
        key: IsolatedPoolKey,
        systemPrompt: String,
        tools: [JSONValue],
        thinking: Bool
    ) async throws -> MLXLLMService {
        isolatedPoolLock.lock()
        let pooled = isolatedPool[key]?.popLast()
        isolatedPoolLock.unlock()
        if let pooled { return pooled }
        let copy = MLXLLMService(sharing: self, enableThinking: thinking,
                                 kvReuse: true)
        try await copy.warmup(systemPrompt: systemPrompt, tools: tools)
        // 预热会把 rawCache 指向 system 段缓存。若直接发首个请求，会走
        // 「消息级增量」路径：它按消息边界切分 user 段，而预热缓存里已含
        // `<|im_start|>user` 头，会重复渲染导致质量下降（2B 实测有效关系
        // 6→2）。清掉会话缓存、只留预热快照，让每个请求统一走逐 token
        // 前缀比对，只 prefill 精确的剩余片段。
        copy.resetSessionForPool()
        return copy
    }

    private func returnIsolatedCopy(_ copy: MLXLLMService, key: IsolatedPoolKey) {
        isolatedPoolLock.lock(); defer { isolatedPoolLock.unlock() }
        var list = isolatedPool[key] ?? []
        guard list.count < Self.maxIdleIsolatedCopies else { return }
        list.append(copy)
        isolatedPool[key] = list
    }

    /// 归还池前只丢弃本轮会话与生成段，保留预热好的 system 前缀快照。
    /// 不复用 `invalidateKVCache`：那条路径会为每片打一行日志，几百片太吵。
    private func resetSessionForPool() {
        rawCache = nil
        rawState = nil
        cachedTokenCount = 0
        cachedTokens = []
        sessionTranscript = []
        pendingGeneratedAssistant = false
        cachedToolsKey = nil
    }

    // MARK: - 加载 / 卸载

    /// 主动加载权重与 chat template，供配置窗口的「加载模型」使用。
    public func preload() async throws {
        let container = try await state.container(directory: directory)
        _ = try await state.templateProbe(container: container,
                                         enableThinking: enableThinking)
    }

    public func setWarmupProgressHandler(_ handler: (@Sendable (String) -> Void)?) {
        warmupLock.lock()
        warmupProgressHandler = handler
        warmupLock.unlock()
    }

    /// 用稳定 system prompt（含工具清单）预热 KV cache。
    ///
    /// 只做 prefill、不进入解码；缓存的是正式请求的第一段前缀，因此不能包含
    /// generation prompt。工具清单参与该前缀渲染，所以也必须一起传入。
    /// **不包含** `<earlier_context>`：它每次折叠都变，会击穿快照复用。
    public func warmup(systemPrompt: String, tools: [JSONValue]) async throws {
        // 签名 = system prompt + tools 指纹；同签名预热可安全复用。
        let signature = systemPrompt + "\u{0}" + Self.toolsKey(tools)
        // 同一实例已有同签名预热在跑：直接等它，不另起第二段 prefill。
        // 知识同步恢复/折叠边界可能在极短时间内对同一 service 连发多次 warmup。
        if let existing = matchingWarmup(signature: signature) {
            do {
                try await Self.awaitWarmupTask(existing, seconds: 120)
            } catch is WarmupTimeout {
                AgentLog.warning("[mlx-warmup] 预热等待超过 120s，GPU 工作仍在后台执行")
            }
            return
        }
        // 预热放在独立 Task：它要跑完整段 prefill（首次还含 Metal shader 编译），
        // chatStream 通过 currentWarmup() 等它结束，就能让启动期间发出的第一句
        // 排队复用刚建好的前缀，而不是被 UI 丢弃或与预热并发踩踏 GPU。
        // 注册与创建放在同一把锁内：chatStream 可能在启动瞬间读取
        // currentWarmup()，先建 Task 后注册会漏掉这次等待，导致正式请求与
        // 预热并发踩踏 GPU。Task 体异步调度，不会在锁内同步执行。
        warmupLock.lock()
        // 双检：加锁期间另一个调用可能刚注册了同签名 Task。
        if activeWarmupSignature == signature, let existing = activeWarmup {
            warmupLock.unlock()
            do {
                try await Self.awaitWarmupTask(existing, seconds: 120)
            } catch is WarmupTimeout {
                AgentLog.warning("[mlx-warmup] 预热等待超过 120s，GPU 工作仍在后台执行")
            }
            return
        }
        let task = Task {
            try await self.performWarmup(systemPrompt: systemPrompt, tools: tools)
        }
        activeWarmup = task
        activeWarmupSignature = signature
        warmupLock.unlock()
        // GPU 工作不可取消（Metal command buffer 一旦提交只能等它结束），但
        // 调用方不能被拖死：大模型在内存紧张时 prefill 可能触发驱动超时，
        // 错误到达前阻塞数分钟。这里给等待加墙钟上限，超时后记录警告并让
        // 上层继续；Task 本身仍在后台跑完并自行清理缓存。
        do {
            try await Self.awaitWarmupTask(task, seconds: 120)
        } catch is WarmupTimeout {
            AgentLog.warning("[mlx-warmup] 预热等待超过 120s，GPU 工作仍在后台执行")
        }
    }

    struct WarmupTimeout: Error {}

    /// 给预热等待加墙钟超时。**不取消**预热 Task（GPU command buffer 一旦
    /// 提交无法取消，取消只会让 Swift 侧提前抛错、引用提前释放，反而更危险）。
    /// 用一个独立的 sleep Task 竞速：预热先完成就取消 sleep；sleep 先到就
    /// 返回超时，让调用方继续，预热 Task 仍在后台跑完并自行 defer 清理。
    static func awaitWarmupTask(
        _ task: Task<Void, Error>, seconds: Double
    ) async throws {
        let timeoutTask = Task {
            try await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
        }
        defer { timeoutTask.cancel() }
        let winner = await withTaskGroup(of: Int.self) { group in
            group.addTask {
                do { try await task.value; return 0 } catch { return 1 }
            }
            group.addTask {
                do { try await timeoutTask.value; return 2 } catch { return 1 }
            }
            let first = await group.next() ?? 1
            // 关键：先取消 timeoutTask 再 cancelAll。TaskGroup 退出时会隐式
            // await 所有子任务结束；若只 cancelAll，取消的是「await timeoutTask
            // 的子任务」而非 timeoutTask 本身，那个 sleep 不会被打断，group
            // 仍要等满整个超时窗口（实测 120s 预热每次都被拖到超时才返回）。
            // 直接取消 timeoutTask 让它的 sleep 立刻抛 CancellationError，
            // 等待子任务随之返回，group 才能马上退出。
            timeoutTask.cancel()
            group.cancelAll()
            return first
        }
        if winner == 2 { throw WarmupTimeout() }
        // winner==0 成功；winner==1 预热自身抛错，重新 await 以传播原始错误。
        if winner == 1 { try await task.value }
    }

    private func performWarmup(systemPrompt: String, tools: [JSONValue]) async throws {
        // 外层 preload Task 被取消时，这个 GPU 工作仍需跑完并释放引用；
        // 只在自身结束时清，保证在途请求一定会等到它。
        defer { setActiveWarmup(nil) }
        guard !systemPrompt.isEmpty else { return }
        let toolsKey = Self.toolsKey(tools)
        // 历史折叠/滑窗会丢弃会话 KV，但 system + tools 前缀通常没变。
        // 此时已有前缀快照可供 chatStream 的 prefix-reuse 复制，重跑整段
        // prefill 纯属重复劳动：每 8 轮折叠就多花 ~18s，正是「时快时慢」
        // 的主因。签名一致时只丢会话缓存、保留快照，本轮零 GPU 开销。
        if systemPrompt == warmupSystemPrompt,
           toolsKey == warmupToolsKey,
           warmupCacheSnapshot != nil, !warmupTokens.isEmpty {
            invalidateKVCache()
            AgentLog.info("[mlx-warmup] 复用已有前缀快照 tokens=\(warmupTokens.count) "
                + "（system/tools 未变，跳过全量 prefill）")
            return
        }
        // 进程级串行：真正要跑 GPU prefill 了才占 gate。跨实例并发预热（知识
        // 同步逐个分区卸载/加载）曾让三段 7k-token prefill 同时压进 GPU，单次
        // 从 60s 劣化到 10~18 分钟；这里保证同一时刻全进程只有一段预热。
        // 快速复用快照的路径在上面已 return，不会占用 gate。
        await Self.warmupGate.acquire()
        defer { Self.warmupGate.release() }
        let warmupStarted = Date()
        let progress = warmupProgressHandler
        func stage(_ name: String, label: String) {
            AgentLog.info("[mlx-warmup] stage=\(name) "
                + "ms=\(Int(Date().timeIntervalSince(warmupStarted) * 1000))")
            progress?(label)
        }
        // 预热失败/取消时不能留下旧缓存，否则正式请求会接着旧前缀生成。
        invalidateKVCache()
        warmupCacheSnapshot = nil
        warmupStateSnapshot = nil
        warmupTokens = []
        warmupToolsKey = nil
        warmupSystemPrompt = nil
        try Task.checkCancellation()
        let container = try await state.container(directory: directory)
        let tokenizer = await container.tokenizer
        guard let bridge = tokenizer as? MLXTokenizerBridge else {
            // 诊断：container 的 tokenizer 若不是应用的 bridge 包装，预热静默失效。
            AgentLog.warning("[mlx-warmup] 跳过：tokenizer 类型 \(type(of: tokenizer)) "
                + "不是 MLXTokenizerBridge")
            return
        }

        let toolSpecs = Self.makeToolSpecs(tools)
        let context: [String: any Sendable] = ["enable_thinking": enableThinking]

        let model = await container.perform {
            UncheckedSendableBox($0.model)
        }.value
        let parameters = Self.parameters(
            maxTokens: 1, temperature: 0, topP: topP, topK: topK,
            minP: minP, repetitionPenalty: repetitionPenalty,
            promptBatchSize: effectivePrefillChunkSize(requested: promptBatchSize),
            kvInt8: kvInt8)
        try Task.checkCancellation()
        let cache = Self.stabilizeQuantizedCache(
            try model.newCache(parameters: parameters),
            kvInt8: kvInt8)

        // system-only 渲染被模板拒绝（Qwen3.5 等要求消息里有 user）时，
        // 用两条不同占位 user 渲染并差分求出 system 段 token 边界。
        // 【关键】prefill 只喂公共前缀段（system 段），从不 prefill 占位
        // 内容再裁剪——旧实现依赖 KVCache.trim，把 MambaCache（Qwen3.5 的
        // SSM 递归状态不可回退）整体挡在预热之外；改为按边界 prefill 后，
        // 可裁剪与不可裁剪缓存统一适用，且省掉占位段的多余计算。
        var tokens: [Int]
        var keepCount: Int
        do {
            let rawMessages = DefaultMessageGenerator().generate(
                messages: [.system(systemPrompt)])
            let rendered = try bridge.applyChatTemplate(
                messages: rawMessages, tools: toolSpecs,
                additionalContext: context, addGenerationPrompt: false)
            tokens = rendered
            keepCount = rendered.count
        } catch {
            func render(_ dummy: String) throws -> [Int] {
                try bridge.applyChatTemplate(
                    messages: DefaultMessageGenerator().generate(messages: [
                        .system(systemPrompt), .user(dummy),
                    ]),
                    tools: toolSpecs, additionalContext: context,
                    addGenerationPrompt: false)
            }
            let renderedA = try render("AA")
            let renderedB = try render("BBBB BBBB BBBB")
            tokens = renderedA
            keepCount = Self.commonTokenPrefix(renderedA, renderedB)
            if keepCount < renderedA.count {
                AgentLog.info("[mlx-warmup] 模板需要 user 消息：占位差分 system 段 "
                    + "\(keepCount)/\(renderedA.count) tokens")
            }
        }
        stage("render", label: "模型预热中… 渲染前缀 1/3")
        guard keepCount >= 32, keepCount <= contextWindow - 1024 else {
            AgentLog.warning("[mlx-warmup] 跳过：前缀 token 数 \(keepCount) 不适合预热")
            return
        }

        // 只预填前缀段：缓存推进长度精确等于 keepCount，快照与正式请求
        // 的前缀逐 token 对齐，无需任何 trim。
        let prefixTokens = Array(tokens.prefix(keepCount))
        // 【GPU 错误兜底】聊天路径已用 withError 保护 TokenIterator.prepare 里的裸
        // asyncEval，预热此前漏了：Metal 命令缓冲超时（GPU Timeout Error）经
        // _mlx_error 会落到全局 fatalError → SIGTRAP 直接杀进程。转成 Swift 错误
        // 后由上层按「预热失败」退化成冷缓存，而不是崩溃。
        // MiniCPM5 的 7k-token 前缀在 16GB 机器上走库默认整段异步 prefill 必超时；
        // 这里按 256 token 分块、每块 eval + synchronize，避免单个巨型 command buffer。
        var wrapped: StatefulTokenIterator?
        var stagedProcessed = 0
        var stagedMS = 0
        do {
            if isMiniCPM5 {
                let staged = try withError { errorBox in
                    let result = try stagedMiniCPM5Prefill(
                        tokens: prefixTokens, model: model, cache: cache,
                        stepSize: promptBatchSize,
                        reserveLast: 0, progress: progress)
                    try errorBox.check()
                    return result
                }
                stagedProcessed = staged.processed
                stagedMS = Int(staged.elapsed * 1000)
            } else {
                wrapped = try withError { errorBox in
                    let iterator = try TokenIterator(
                        input: LMInput(tokens: MLXArray(prefixTokens)),
                        model: model, cache: cache, state: nil, parameters: parameters)
                    // 底层报错后不能继续 eval 已失效的 KV 数组。
                    try errorBox.check()
                    return StatefulTokenIterator(iterator: iterator)
                }
            }
        } catch {
            AgentLog.error("[mlx-warmup] prefill 失败：\(error.localizedDescription)")
            throw error
        }
        let stateSnapshot = wrapped?.state

        // MLX 惰性求值：TokenIterator.prepare()/next() 内部只用 asyncEval（异步提交），
        // cache.copy() 也只是惰性切片。若此时就返回，状态栏会提前显示「预热结束」，
        // 而首句要现场补做 prefill、并首次编译 decode/sampler 路径的 Metal kernel
        // （实测首句额外 20~30s，Metal 缓存到启动后 85s 才落盘）。
        // 因此预热必须把 GPU 工作真正做完再返回。
        // 1) 强制求值：让「已 prefill」的 KV 状态不再是欠条。
        try withError { eval(cache.flatMap { $0.state }) }
        if stagedProcessed > 0 {
            AgentLog.info("[mlx-minicpm5] warmup staged=\(stagedProcessed)/\(prefixTokens.count) "
                + "ms=\(stagedMS)")
        }
        stage("prefill-eval", label: "模型预热中… 计算 system 前缀 2/3（最耗时）")

        // 2) 牺牲性 decode：从「已 prefill 的 system 前缀缓存」复制一份，追加
        //    一小段 user 形状的 token 再 decode 两步——编译的是首轮真实形状
        //    （长 KV 偏移 + 增量 prefill + decode/sampler）。旧实现用 2 token
        //    输入 + 独立空缓存，编译的是完全不同的 kernel，首句仍要现场编译
        //    20~30s。
        //    【必须 state: nil】主前缀的 LMOutput.State 里携带模型前向状态，
        //    MLXArray 是引用类型；把它交给 scratch 再跑几十步 decode 会写回并
        //    污染 warmupStateSnapshot / rawState，首轮虽用新缓存，模型侧残留
        //    状态仍可能把生成带偏。副本缓存 + 独立 state 才是真正的隔离。
        do {
            let inferParameters = Self.parameters(
                maxTokens: 2, temperature: 0.7, topP: topP, topK: topK,
                minP: minP, repetitionPenalty: repetitionPenalty,
                promptBatchSize: effectivePrefillChunkSize(requested: promptBatchSize),
                kvInt8: kvInt8)
            let decodeCache = cache.map { $0.copy() }
            let extra = Array(tokens.prefix(min(32, tokens.count)))
            // kernel 预热同样会走 asyncEval；包进 withError 后底层错误由下面
            // 已有的 catch 吞掉（预热失败不连累主前缀缓存），避免全局 fatalError。
            let steps = try withError {
                var scratch = try TokenIterator(
                    input: LMInput(tokens: MLXArray(extra)),
                    model: model, cache: decodeCache, state: nil,
                    parameters: inferParameters)
                var steps = 0
                while steps < extra.count + 2, scratch.next() != nil { steps += 1 }
                eval(decodeCache.flatMap { $0.state })
                return steps
            }
            AgentLog.info("[mlx-warmup] decode kernel 预热 shape=\(extra.count) "
                + "steps=\(steps)")
            progress?("模型预热中… 编译解码 kernel 3/3")
        } catch {
            // kernel 预热失败不该让整个预热失效：主前缀缓存仍可用。
            AgentLog.info("[mlx-warmup] decode kernel 预热跳过：\(error.localizedDescription)")
        }

        // 3) 等 GPU 队列排空（shader 编译、权重换入全部完成），状态栏才是真就绪。
        try withError { Stream.defaultStream.synchronize() }
        try Task.checkCancellation()

        // 保留一份未推进的前缀快照；历史折叠/滑窗需要重建时从它复制，
        // 只 prefill 动态历史，避免再次计算整段 system + tools。
        // 快照本身是常驻 KV：前缀过大时不再复制，避免内存直接翻倍。
        if keepCount <= Self.warmupSnapshotMaxTokens {
            warmupCacheSnapshot = cache.map { $0.copy() }
            warmupStateSnapshot = stateSnapshot
            warmupTokens = Array(tokens.prefix(keepCount))
            warmupToolsKey = toolsKey
            warmupSystemPrompt = systemPrompt
        } else {
            AgentLog.info("[mlx-warmup] 前缀 \(keepCount) tokens 超过快照上限，跳过副本")
        }

        rawCache = cache
        rawState = stateSnapshot
        cachedTokenCount = keepCount
        cachedTokens = Array(tokens.prefix(keepCount))
        sessionTranscript = [ChatMessage(role: .system, content: systemPrompt)]
        pendingGeneratedAssistant = false
        cachedToolsKey = toolsKey
        AgentLog.info("[mlx-warmup] prefill tokens=\(keepCount) kept=\(keepCount) "
            + "tools=\(tools.count) "
            + "gpu_ready_ms=\(Int(Date().timeIntervalSince(warmupStarted) * 1000))")
    }

    /// 释放本地权重；实际释放发生在所有引用消失后，同时清空 MLX 缓存。
    public func close() {
        Task { await unloadAndWait() }
    }

    /// 等待权重卸载与 GPU 工作收尾。退出流程必须用它：`close()` 只是发起
    /// 卸载，若进程随后退出，仍在执行的 asyncEval 会与 command encoder
    /// 销毁并发，触发 Metal 断言或 SIGSEGV。
    public func unloadAndWait() async {
        invalidateKVCache()
        thinkingCopyLock.lock()
        thinkingCopies.removeAll()
        thinkingCopyLock.unlock()
        warmupCacheSnapshot = nil
        warmupStateSnapshot = nil
        warmupTokens = []
        warmupToolsKey = nil
        warmupSystemPrompt = nil
        // 先排空 GPU 队列，再释放容器，最后再同步一次收尾。
        MLX.Stream.gpu.synchronize()
        await state.unload()
        MLX.Stream.gpu.synchronize()
    }

    /// 历史被折叠/回滚或换模型时丢弃跨轮会话与 KV cache。
    public func invalidateKVCache() {
        // 缓存非空时被清空意味着下一轮要全量重建（可能十几秒），留痕便于
        // 事后从日志定位「每句回复都慢」的触发源。
        if rawCache != nil || !sessionTranscript.isEmpty {
            AgentLog.info("[mlx-kv] invalidate 丢弃缓存 cached=\(cachedTokenCount) "
                + "transcript=\(sessionTranscript.count)")
        }
        rawCache = nil
        rawState = nil
        cachedTokenCount = 0
        cachedTokens = []
        sessionTranscript = []
        pendingGeneratedAssistant = false
        cachedToolsKey = nil
        // 历史被折叠/回滚/换模型时，副本的轨迹同样失效；副本字典为空，
        // 不会递归回主服务。
        thinkingCopyLock.lock()
        let copies = Array(thinkingCopies.values)
        thinkingCopyLock.unlock()
        for copy in copies { copy.invalidateKVCache() }
    }

    // MARK: - 批量摘要

    /// 把一组摘要请求合成单个 batch 生成，单线程跑 batched prefill + decode。
    ///
    /// 只支持 SSM 混合架构（newCache 产出 MambaCache 的 Qwen35 系）；
    /// 其余架构返回 nil，调用方回退到逐条路径。与聊天路径一样假设由
    /// Agent 串行调用，不与 chatStream 并发共享模型权重。
    public func generateSummariesBatch(
        requests: [(system: String, prompt: String)],
        temperature: Double,
        maxTokensPerRow: Int
    ) async throws -> [String]? {
        let container = try await state.container(directory: directory)
        let model = await container.perform {
            UncheckedSendableBox($0.model)
        }.value
        let tokenizer = await container.tokenizer
        let configuration = await container.configuration

        // 仅 Qwen35 类 SSM 混合模型：批量生成器依赖 MambaCache 的 leftPadding
        // 掩码语义与注意力掩码替换，其它架构未验证。
        guard try model.newCache(parameters: nil).contains(where: { $0 is MambaCache }) else {
            return nil
        }
        // 停止集合与生产循环（buildStopTokenIds）一致：模型 config eos +
        // tokenizer eos + extraEOSTokens；左 padding 用 eos 占位。
        var stopTokenIds = configuration.eosTokenIds
        if let id = tokenizer.eosTokenId {
            stopTokenIds.insert(id)
        }
        for token in configuration.extraEOSTokens {
            if let id = tokenizer.convertTokenToId(token) {
                stopTokenIds.insert(id)
            }
        }
        guard
            let padToken = tokenizer.eosTokenId ?? configuration.eosTokenIds.first,
            !stopTokenIds.isEmpty
        else {
            return nil
        }

        let thinkingContext: [String: any Sendable] = ["enable_thinking": false]
        var rows: [[Int]] = []
        rows.reserveCapacity(requests.count)
        for request in requests {
            let chat: [Chat.Message] = [.system(request.system), .user(request.prompt)]
            let input = try await container.prepare(
                input: UserInput(
                    chat: chat,
                    tools: nil,
                    additionalContext: thinkingContext))
            rows.append(input.text.tokens.asArray(Int.self))
        }

        guard
            let plan = BatchGenerationPlan.leftPad(rows: rows, padToken: padToken)
        else {
            return []
        }

        let generated = try BatchedMLXGenerator.generate(
            tokens: plan,
            model: model,
            stopTokenIds: stopTokenIds,
            padToken: padToken,
            maxTokensPerRow: maxTokensPerRow,
            temperature: temperature > 0.02 ? Float(temperature) : nil)

        var results: [String] = []
        results.reserveCapacity(generated.count)
        for tokens in generated {
            if tokens.isEmpty {
                results.append("")
                continue
            }
            let text = await container.decode(tokenIds: tokens)
            results.append(text.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return results
    }

    // MARK: - 消息 / 工具 schema 转换

    static func makeChatMessages(_ messages: [ChatMessage]) -> [Chat.Message] {
        messages.map { message in
            switch message.role {
            case .system:
                return .system(message.content)
            case .user:
                return .user(message.content)
            case .assistant:
                let calls = message.toolCalls?.map { toMLXToolCall($0) }
                return .assistant(message.content, toolCalls: calls)
            case .tool:
                return .tool(message.content, id: message.toolCallID, name: message.name)
            }
        }
    }

    /// 为携带工具schema的生成构造约束组件。开关关闭、没有工具、schema 无法
    /// 转成 Qwen XML 语法、或语法编译失败时一律返回 nil（完全走原路径）。
    private func guidedComponents(tokenizer: any MLXLMCommon.Tokenizer,
                                  tools: [JSONValue]) -> (components: GenerationComponents,
                                                          state: GrammarProcessorState)? {
        guard guidedToolArguments, !tools.isEmpty,
              let grammar = QwenXMLToolGrammar.make(tools: tools) else { return nil }
        guidedLock.lock()
        defer { guidedLock.unlock() }
        do {
            if guidedGrammarKey != grammar || guidedConstraint == nil {
                let vocab = TokenizerVocabExtractor.extractForGrammar(from: tokenizer)
                // 没有 EOS id 时 xgrammar 的终止判定不可靠，直接放弃约束。
                guard let eosID = tokenizer.eosTokenId else {
                    AgentLog.warning("[guided] tokenizer 无 EOS id，跳过工具约束")
                    return nil
                }
                let grammarTokenizer = try GrammarTokenizer(
                    vocab: vocab.vocab,
                    vocabType: vocab.vocabType,
                    eosTokenId: Int32(eosID))
                guidedConstraint = GuidedConstraintState(
                    constraint: try GrammarConstraint(
                        tokenizer: grammarTokenizer, grammar: grammar, rootRule: "root"))
                guidedGrammarKey = grammar
                guidedVocabSize = vocab.vocab.count
            }
            guard let constraint = guidedConstraint else { return nil }
            let state = GrammarProcessorState(
                constraintState: constraint,
                tokenizer: UnguardedTokenizer(tokenizer),
                vocabSize: guidedVocabSize,
                trigger: QwenXMLToolGrammar.trigger)
            let components = GenerationComponents(logitProcessorFactory: {
                GrammarLogitProcessor(state: state)
            })
            return (components, state)
        } catch {
            AgentLog.warning("[guided] 工具约束语法编译失败，退回无约束：\(error.localizedDescription)")
            return nil
        }
    }

    static func makeToolSpecs(_ tools: [JSONValue]) -> [[String: any Sendable]]? {
        guard !tools.isEmpty else { return nil }
        let specs: [[String: any Sendable]] = tools.compactMap { tool in
            guard let object = tool.objectValue else { return nil }
            var result: [String: any Sendable] = [:]
            for (key, value) in object {
                result[key] = toSendable(value)
            }
            return result
        }
        return specs.isEmpty ? nil : specs
    }

    private static func toMLXToolCall(_ call: ToolCall) -> MLXLMCommon.ToolCall {
        var arguments: [String: any Sendable] = [:]
        for (key, value) in call.arguments {
            arguments[key] = toSendable(value)
        }
        return MLXLMCommon.ToolCall(
            function: .init(name: call.name, arguments: arguments),
            id: call.id.isEmpty ? nil : call.id
        )
    }

    /// 从模型原始文本中提取 `<tool_call>{...}</tool_call>` 或 JSON 围栏。
    ///
    /// 只接受本次请求里声明过的工具名：模型在普通回答中输出
    /// `{"name": "...", ...}` 时不能凭空触发工具。
    static func extractTextToolCalls(_ raw: String,
                                     allowedNames: Set<String>) -> [ToolCall] {
        guard !raw.isEmpty, !allowedNames.isEmpty else { return [] }
        var payloads: [String] = []
        var seen = Set<String>()

        func collect(_ regex: String, group: Int = 1) {
            guard let re = try? NSRegularExpression(pattern: regex,
                                                    options: [.dotMatchesLineSeparators]) else { return }
            let range = NSRange(raw.startIndex..<raw.endIndex, in: raw)
            for match in re.matches(in: raw, options: [], range: range) {
                guard match.numberOfRanges > group,
                      let r = Range(match.range(at: group), in: raw) else { continue }
                let text = String(raw[r]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty, seen.insert(text).inserted { payloads.append(text) }
            }
        }

        collect("<tool_call>\\s*([\\s\\S]*?)\\s*</tool_call>")
        // MiniCPM5 裸 <function name=...>...</function>（可能 tokenizer 吞空格 → <functionname=）。
        // 收完整块交给 LocalToolCallParser.callsFromXML 解析（与 GGUF/ONNX 共用一套 XML 逻辑）。
        collect("(<function(?:\\s*name\\s*=|=)[\\s\\S]*?</function>)")
        collect("```(?:json)?\\s*([\\s\\S]*?)```")
        if payloads.isEmpty, let value = JSONValue.parse(raw), value.objectValue != nil {
            payloads.append(raw)
        }

        var calls: [ToolCall] = []
        var jsonHandled = Set<String>()
        for payload in payloads {
            guard let object = JSONValue.parse(payload)?.objectValue else { continue }
            let function = object["function"]?.objectValue
            let name = (object["name"]?.stringValue
                ?? object["tool"]?.stringValue
                ?? function?["name"]?.stringValue ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty, allowedNames.contains(name) else { continue }
            var arguments: [String: JSONValue] = [:]
            if let rawArgs = object["arguments"] ?? object["parameters"] ?? function?["arguments"] {
                if let text = rawArgs.stringValue, let parsed = JSONValue.parse(text)?.objectValue {
                    arguments = parsed
                } else if let obj = rawArgs.objectValue {
                    arguments = obj
                }
            }
            let id = object["id"]?.stringValue
                ?? "call_\(UUID().uuidString.prefix(8))"
            jsonHandled.insert(payload)
            calls.append(ToolCall(id: id, name: name, arguments: arguments,
                                  rawArguments: JSONValue.object(arguments).jsonString()))
        }
        // GLM47 / GLM4 方言：`name<arg_key>k</arg_key><arg_value>v</arg_value>`。
        // Spark-X2.6 的 chat template 就是这套；库的结构化 parser 要求至少
        // 一个 <arg_key>，零参数工具会解析失败，文本兜底里一并兼容。
        // GGUF / ONNX 侧通过 `LocalToolCallParser` 复用同一实现。
        for payload in payloads where !jsonHandled.contains(payload) {
            // MiniCPM 裸 <function>/<param>：用共享的 XML 解析（含 CDATA、吞空格兼容）。
            let xmlCalls = LocalToolCallParser.callsFromXML(payload, allowedNames: allowedNames)
            if !xmlCalls.isEmpty {
                calls.append(contentsOf: xmlCalls)
                jsonHandled.insert(payload)
                continue
            }
            guard let call = LocalToolCallParser.glm4Payload(
                payload, allowedNames: allowedNames) else { continue }
            calls.append(call)
        }
        return calls
    }

    static func toToolCall(_ call: MLXLMCommon.ToolCall) -> ToolCall {
        var arguments: [String: JSONValue] = [:]
        for (key, value) in call.function.arguments {
            arguments[key] = toJSON(value)
        }
        let id = call.id ?? "call_\(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12))"
        return ToolCall(
            id: id,
            name: call.function.name,
            arguments: arguments,
            rawArguments: JSONValue.object(arguments).jsonString()
        )
    }

    private static func toSendable(_ value: JSONValue) -> any Sendable {
        switch value {
        case .null:
            return Int?.none
        case .bool(let value):
            return value
        case .int(let value):
            return value
        case .double(let value):
            return value
        case .string(let value):
            return value
        case .array(let values):
            return values.map { toSendable($0) }
        case .object(let object):
            var result: [String: any Sendable] = [:]
            for (key, value) in object {
                result[key] = toSendable(value)
            }
            return result
        }
    }

    private static func toJSON(_ value: MLXLMCommon.JSONValue) -> JSONValue {
        switch value {
        case .null:
            return .null
        case .bool(let value):
            return .bool(value)
        case .int(let value):
            return .int(value)
        case .double(let value):
            return .double(value)
        case .string(let value):
            return .string(value)
        case .array(let values):
            return .array(values.map { toJSON($0) })
        case .object(let object):
            var result: [String: JSONValue] = [:]
            for (key, value) in object {
                result[key] = toJSON(value)
            }
            return .object(result)
        }
    }

    // MARK: MiniCPM5 分段 prefill

    /// 只按配置识别 MiniCPM5 MoE，避免误伤其他模型。
    public static func isMiniCPM5Directory(_ directory: URL) -> Bool {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let modelType = object["model_type"] as? String else { return false }
        return modelType == "minicpm5_moe"
    }

    /// MiniCPM5-15B 是 4bit MoE：总权重 8.8GB、激活约 2.5B。
    /// 真实 7417-token A/B：2048/1024 staged 44.6s、gpu_ready 74.3s；
    /// 4096/1024 staged 46.6s、gpu_ready 77.2s，且两者都无 GPU Timeout。
    /// 4096 没有收益，因此保留 stepSize 2048 + chunk 1024。
    public static let miniCPM5PrefillStepSizeLimit = 2_048
    public static let miniCPM5PrefillChunkLimit = 1_024

    /// GenerateParameters 使用的 prefill stepSize。requested<=0 时也明确给
    /// MiniCPM5 2048，避免退回库默认 512；其他模型不走这里。
    public static func miniCPM5PrefillStepSize(requested: Int) -> Int {
        guard requested > 0 else { return miniCPM5PrefillStepSizeLimit }
        return max(64, min(miniCPM5PrefillStepSizeLimit, requested))
    }

    /// 分段同步 prefill 的块大小。库默认 chunk 异步排队，16GB + 15B MoE
    /// 容易累积成超时 command buffer；这里每块显式 eval + synchronize，
    /// 上限 1024，确保单块不会重新变回 2048 那样的大图。
    public static func miniCPM5ChunkSize(requested: Int) -> Int {
        guard requested > 0 else { return miniCPM5PrefillChunkLimit }
        return max(64, min(miniCPM5PrefillChunkLimit, requested))
    }

    /// MiniCPM5 专用预填：每块单独 eval + synchronize，避免 Metal GPU Timeout。
    /// 返回实际处理的 token 数与耗时；调用方把剩余 token 交给 TokenIterator 产生 logits。
    private func stagedMiniCPM5Prefill(
        tokens: [Int],
        model: any LanguageModel,
        cache: [KVCache],
        stepSize: Int,
        reserveLast: Int,
        progress: ((String) -> Void)? = nil
    ) throws -> (processed: Int, elapsed: TimeInterval) {
        let started = Date()
        let chunkSize = Self.miniCPM5ChunkSize(requested: stepSize)
        var processed = 0
        while tokens.count - processed > reserveLast {
            let count = min(chunkSize, tokens.count - processed - reserveLast)
            guard count > 0 else { break }
            let chunk = MLXArray(Array(tokens[processed ..< processed + count]))[.newAxis]
            if let minicpm = model as? MiniCPM5MoEModel {
                // 隐藏态前向：跳过本轮从不消费的 lm_head，降低临时显存峰值。
                _ = minicpm.prefillHidden(chunk, cache: cache)
            } else {
                _ = model(chunk, cache: cache)
            }
            try withError {
                // 强制每块排空：asyncEval 只打包工作，驱动看到的单个 command buffer
                // 仍可能横跨整段 prompt 而超时。
                eval(cache.flatMap { $0.state })
                Stream.defaultStream.synchronize()
            }
            MLX.Memory.clearCache()
            processed += count
            let message = "模型预热中… 分段 prefill \(processed)/\(tokens.count)"
            AgentLog.info("[mlx-minicpm5] \(message) chunk=\(count)")
            progress?(message)
        }
        return (processed, Date().timeIntervalSince(started))
    }

    // MARK: prefill 自适应

    /// 根据模型权重大小与物理内存，给出安全的 prefill stepSize。
    ///
    /// 大 MoE 模型（如 MiniCPM5-15B-A2.5B，4bit 权重约 8.6GB）在 16GB 机器上
    /// 权重 + KV + 激活几乎顶满 MLX 内存上限（默认 9.6GB）。此时 2048 token 的
    /// 单块 prefill 会让 Metal command buffer 执行超时
    /// （kIOGPUCommandBufferCallbackErrorTimeout），且 GPU 工作不可取消，
    /// 错误到来前会阻塞数分钟。按剩余内存比例压低 stepSize 可显著缩短单块
    /// 执行时间，避免触发驱动超时。
    public func effectivePrefillStepSize(requested: Int) -> Int {
        let weightBytes = Self.modelWeightBytes(in: directory)
        let effective: Int
        if isMiniCPM5 {
            effective = Self.miniCPM5PrefillStepSize(requested: requested)
        } else if isAuxiliary {
            effective = Self.auxiliaryPrefillStepSize(requested: requested)
        } else {
            effective = Self.adaptivePrefillStepSize(requested: requested,
                                                    weightBytes: weightBytes,
                                                    physicalMemoryBytes: Int64(
                                                        ProcessInfo.processInfo.physicalMemory))
        }
        if effective != requested {
            let kind = isMiniCPM5 ? "MiniCPM5 MoE" : isAuxiliary ? "辅助模型" : "主模型"
            AgentLog.info("[mlx] \(kind) prefill stepSize：\(requested) → \(effective)"
                + "（权重 \(weightBytes / 1_024 / 1_024)MB）")
        }
        return effective
    }

    /// 真正传给 `GenerateParameters.prefill.stepSize` 的 chunk 上限。
    /// stepSize 是目标/账目口径，chunk 是单次前向的显存峰值口径：
    /// 主模型 4096/1024、>60% 权重主模型 2048/1024、辅助 2048/512、MiniCPM5 4096/1024。
    public func effectivePrefillChunkSize(requested: Int) -> Int {
        let target = effectivePrefillStepSize(requested: requested)
        guard target > 0 else { return 0 }
        let chunk: Int
        if isMiniCPM5 {
            chunk = Self.miniCPM5ChunkSize(requested: target)
        } else if isAuxiliary {
            chunk = Self.auxiliaryPrefillChunkSize(requested: target)
        } else {
            chunk = Self.mainPrefillChunkSize(requested: target)
        }
        if chunk != target {
            AgentLog.info("[mlx] prefill chunk：stepSize \(target) → \(chunk)")
        }
        return chunk
    }

    /// 主模型目标 stepSize：默认 4096；权重 >60% 物理内存时降到 2048。
    /// 45%~60% 不再压缩到 512/256——MoE 激活参数较小，限制 chunk 即可控峰值。
    public static func adaptivePrefillStepSize(requested: Int, weightBytes: Int64,
                                                physicalMemoryBytes: Int64) -> Int {
        guard requested > 0 else { return 0 }
        let base = max(64, requested)
        guard weightBytes > 0, physicalMemoryBytes > 0 else { return base }
        let ratio = Double(weightBytes) / Double(physicalMemoryBytes)
        guard ratio > 0.60 else { return base }
        return min(base, 2_048)
    }

    /// 辅助模型目标 stepSize 上限 2048。
    public static func auxiliaryPrefillStepSize(requested: Int) -> Int {
        guard requested > 0 else { return 0 }
        return min(max(64, requested), 2_048)
    }

    /// 主模型实际 chunk 上限 1024。
    public static func mainPrefillChunkSize(requested: Int) -> Int {
        guard requested > 0 else { return 0 }
        return min(max(64, requested), 1_024)
    }

    /// 辅助模型实际 chunk 上限 512。
    public static func auxiliaryPrefillChunkSize(requested: Int) -> Int {
        guard requested > 0 else { return 0 }
        return min(max(64, requested), 512)
    }

    /// 模型目录内 safetensors 权重的总字节数（只统计 .safetensors 文件）。
    public static func modelWeightBytes(in directory: URL) -> Int64 {
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
        return files.reduce(Int64(0)) { total, url in
            guard url.pathExtension == "safetensors",
                  let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize else {
                return total
            }
            return total + Int64(size)
        }
    }

    // MARK: KV cache 辅助

    private static func parameters(
        maxTokens: Int,
        temperature: Double,
        topP: Float,
        topK: Int,
        minP: Float,
        repetitionPenalty: Float,
        promptBatchSize: Int,
        kvInt8: Bool
    ) -> GenerateParameters {
        var prefill = PrefillParameters()
        if promptBatchSize > 0 {
            prefill.stepSize = max(64, promptBatchSize)
        }
        return GenerateParameters(
            maxTokens: maxTokens,
            // KV cache int8 量化：newCache 按 kvBits 建 QuantizedKVCache，
            // KV 内存约减半，生成质量几乎无损。
            kvBits: kvInt8 ? 8 : nil,
            temperature: Float(temperature),
            topP: topP,
            topK: topK,
            minP: minP,
            // 1.0 等价于无惩罚：传 1.0 只会多挂一个每 token 白跑的 logit processor。
            repetitionPenalty: repetitionPenalty > 1.0 ? repetitionPenalty : nil,
            prefill: prefill
        )
    }

    /// 把标准 KV 缓存预转换成量化缓存（与 kvBits=8 / groupSize=64 配置一致）。
    ///
    /// 库的动态压缩设计是「prefill 用 fp16 存储、首个 decode 步压缩」，压缩
    /// 会**替换缓存数组元素**——外部持有的引用从此过时，生成 token 的 KV 全部
    /// 写进新对象，跨轮 KV 复用（token 级前缀匹配依赖 offset 与 trim）失效。
    /// 预转换后压缩 plan 无对象可换（leaf 非 simple → no-op），引用全程有效。
    /// MambaCache 等非 simple 缓存不受影响，原样保留。
    private static func stabilizeQuantizedCache(
        _ cache: [KVCache], kvInt8: Bool
    ) -> [KVCache] {
        guard kvInt8 else { return cache }
        return cache.map { entry in
            if let simple = entry as? KVCacheSimple {
                return (try? simple.toQuantized(groupSize: 64, bits: 8)) ?? entry
            }
            return entry
        }
    }

    private static func commonPrefixLength(_ lhs: [ChatMessage],
                                           _ rhs: [ChatMessage]) -> Int {
        var index = 0
        while index < lhs.count, index < rhs.count, lhs[index] == rhs[index] {
            index += 1
        }
        return index
    }

    /// 两个 token 序列的严格公共前缀长度（token 级前缀匹配用）。
    /// internal：单元测试直接验证匹配语义。
    static func commonTokenPrefix(_ lhs: [Int], _ rhs: [Int]) -> Int {
        var index = 0
        let limit = min(lhs.count, rhs.count)
        while index < limit, lhs[index] == rhs[index] {
            index += 1
        }
        return index
    }

    /// tools 在 chat template 中的渲染顺序必须与缓存一致，因此按原顺序拼接。
    private static func toolsKey(_ tools: [JSONValue]) -> String {
        tools.map { $0.jsonString() }.joined(separator: "\n")
    }

    /// 把增量中的 tool 结果改写成 `<tool_response>` 包裹的 user 消息。
    ///
    /// 只渲染增量时，chat template 看不到前一条消息，`tool` 分支会漏掉
    /// `<|im_start|>user` 头，导致复用后的上下文错位、模型输出异常。全量渲染
    /// 中 tool 结果本来就渲染成 `user + <tool_response>`，这里按同样形态改写；
    /// 连续多个 tool 结果必须合成一条 user 消息，否则会多出 `<|im_end|>`。
    private static func makeDeltaMessages(_ messages: [Chat.Message]) -> [Chat.Message]? {
        var result: [Chat.Message] = []
        var toolRun: [String] = []

        func flushToolRun() {
            guard !toolRun.isEmpty else { return }
            let blocks = toolRun.enumerated().map { index, content in
                let lead = index == 0 ? "" : "\n"
                return "\(lead)<tool_response>\n\(content)\n</tool_response>"
            }
            result.append(.user(blocks.joined()))
            toolRun.removeAll()
        }

        for message in messages {
            switch message.role {
            case .tool:
                toolRun.append(message.content)
            case .assistant:
                return nil
            default:
                flushToolRun()
                result.append(message)
            }
        }
        flushToolRun()
        return result
    }

    /// 粗略估算会话轨迹的 token 数（用于判断累积缓存是否该回退到裁剪视图）。
    private static func estimateTranscript(_ messages: [ChatMessage]) -> Int {
        var text = ""
        for message in messages {
            text += message.content
            if let calls = message.toolCalls {
                for call in calls {
                    text += call.name
                    text += call.rawArguments
                }
            }
        }
        return TokenEstimator.estimate(text)
    }

    private static func mapError(_ error: Error, modelName: String) -> Error {
        if error is CancellationError {
            return AgentError.cancelled
        }
        if let agentError = error as? AgentError {
            return agentError
        }
        return AgentError.llm("本地 MLX 模型 \(modelName) 推理失败：\(error.localizedDescription)")
    }
}

// MARK: - 生成辅助

/// 跨 actor 传递非 Sendable 的模型引用。
final class UncheckedSendableBox<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}

/// 生成 Task 完成信号：隔离池归还副本前必须等底层 MLX 生成真正退出，
/// 否则 `resetSessionForPool()` 会与仍在运行的生成并发释放 KV cache。
final class StreamCompletion: @unchecked Sendable {
    private let lock = NSLock()
    private var finished = false
    private var waiter: CheckedContinuation<Void, Never>?

    func signal() {
        lock.lock()
        finished = true
        let pending = waiter
        waiter = nil
        lock.unlock()
        pending?.resume()
    }

    func wait() async {
        await withCheckedContinuation { continuation in
            lock.lock()
            if finished {
                lock.unlock()
                continuation.resume()
                return
            }
            waiter = continuation
            lock.unlock()
        }
    }
}

/// 生成期 MLX 错误收集盒。`withErrorHandler` 的 handler 可能在生成线程回调，
/// 所以这里用锁保护；消费流时调用 `check()` 把错误转成 Swift throw。
final class MLXGenerationErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var firstMessage: String?

    /// 仅供回归测试观察第一条错误。
    var firstMessageForTesting: String? {
        lock.lock(); defer { lock.unlock() }
        return firstMessage
    }

    func record(_ message: String) {
        lock.lock()
        if firstMessage == nil { firstMessage = message }
        lock.unlock()
    }

    func check() throws {
        lock.lock()
        let message = firstMessage
        lock.unlock()
        if let message { throw MLXError.caught(message) }
    }
}

/// 让 `onTermination`（@Sendable、同步）能够取消底层 MLX 生成任务。
private final class InnerTaskBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: Task<Void, Never>?

    var task: Task<Void, Never>? {
        get {
            lock.lock()
            defer { lock.unlock() }
            return storage
        }
        set {
            lock.lock()
            storage = newValue
            lock.unlock()
        }
    }

    func cancel() {
        lock.lock()
        let current = storage
        lock.unlock()
        current?.cancel()
    }
}

/// `generateTask` 会消费 TokenIterator；用引用类型包一层，生成结束后仍能读到最终 state。
/// 同时记录每个生成 token 的 id：跨轮 token 级前缀匹配需要「prompt + 生成」
/// 的完整 token 序列才能与下一轮的模板渲染结果对齐。
private final class StatefulTokenIterator: TokenIteratorProtocol {
    private var iterator: TokenIterator
    private(set) var generatedTokens: [Int] = []

    init(iterator: TokenIterator) {
        self.iterator = iterator
    }

    var maxTokens: Int? { iterator.maxTokens }
    var tokenCount: Int { iterator.tokenCount }
    var promptPrefillTime: TimeInterval { iterator.promptPrefillTime }
    var state: LMOutput.State? { iterator.state }

    func makeIterator() -> StatefulTokenIterator { self }

    func next() -> Int? {
        guard let token = iterator.next() else { return nil }
        generatedTokens.append(token)
        return token
    }

    func discardGeneratedToken() {
        // 不移除 generatedTokens：stop token 在返回它的 next() 里已被 feed
        // 进缓存（step 先于返回执行），下一轮渲染的 assistant 段同样含终止
        // 符 —— 记录必须与缓存实际内容逐 token 一致。
        iterator.discardGeneratedToken()
    }
}

// MARK: - 流式标签切分

/// think 标签流式切分。`startInThink` 由 chat template 尾部是否带思考起始标签决定。
/// 兼容两种方言：`<think>…</think>`（Qwen3/GLM4 等）与
/// `<thinking>…</thinking>`（Ternary-Bonsai 等）；两种关闭标签对任一开启标签都收，
/// 避免模型开/闭方言不一致时思考漏进对话气泡。
struct ThinkSplitter {
    private static let openTags = ["<think>", "<thinking>"]
    private static let closeTags = ["</think>", "</thinking>"]
    private var inThink: Bool
    private var buffer = ""

    init(startInThink: Bool) {
        self.inThink = startInThink
    }

    mutating func feed(_ chunk: String) -> [(reasoning: Bool, text: String)] {
        buffer += chunk
        var output: [(reasoning: Bool, text: String)] = []

        while true {
            let tags = inThink ? Self.closeTags : Self.openTags
            // 取位置最靠前的标签；同位置时长的优先，避免 `<think>` 抢在
            // `<thinking>` 前被误识别。
            var best: (range: Range<String.Index>, tag: String)?
            for tag in tags {
                guard let r = buffer.range(of: tag, options: [.caseInsensitive]) else { continue }
                if best == nil || r.lowerBound < best!.range.lowerBound
                    || (r.lowerBound == best!.range.lowerBound && tag.count > best!.tag.count) {
                    best = (r, tag)
                }
            }
            if let pick = best {
                let before = String(buffer[..<pick.range.lowerBound])
                if !before.isEmpty {
                    output.append((inThink, before))
                }
                buffer.removeSubrange(..<pick.range.upperBound)
                inThink.toggle()
                continue
            }
            // 仅当 buffer 尾部确实是某标签的真前缀时才保留，否则整段吐出。
            // 旧实现无条件保留 tag.count-1 个字符，会把普通正文（如
            // "<function name=..."）切碎、工具 XML 片段漏进正文，且延迟到下个 chunk。
            var keep = 0
            for tag in tags {
                let maxKeep = min(tag.count - 1, buffer.count)
                for n in stride(from: maxKeep, through: keep + 1, by: -1) {
                    if String(buffer.suffix(n)).caseInsensitiveCompare(String(tag.prefix(n)))
                        == .orderedSame {
                        keep = n
                        break
                    }
                }
            }
            let split = buffer.index(buffer.endIndex, offsetBy: -keep)
            let ready = String(buffer[..<split])
            if !ready.isEmpty {
                output.append((inThink, ready))
            }
            buffer = String(buffer[split...])
            break
        }
        return output
    }

    mutating func flush() -> [(reasoning: Bool, text: String)] {
        let text = buffer
        buffer = ""
        return text.isEmpty ? [] : [(inThink, text)]
    }
}

/// 增量内容净化器：跨 chunk 累积正文，只放行"确定安全"的部分。
/// MiniCPM5 的 tokenizer 把 `<function name="x">` 切成 `<function name` / `="x">` 等碎块，
/// 且 `<function...>` 与其 `</function>` 之间可能夹杂 reasoning piece，逐 chunk 的状态机
/// 无法可靠识别起始标签。这里改为：累积内容 → 剥掉完整工具块 → 只输出最后一个未完成
/// `<` 之前的安全文本，未闭合的标签尾巴留在 buffer 等后续 chunk 补齐。
struct ContentSanitizer {
    private var buffer = ""

    mutating func feed(_ chunk: String) -> [String] {
        buffer += chunk
        // 短路：绝大多数 token 是普通正文（不含 '<'）。此时不可能有工具标签或
        // 半截标签，直接放行，跳过正则匹配与全 buffer 扫描。只有出现 '<' 才走
        // 完整检测，避免长输出下每 token 的 O(buffer) 字符串操作。
        if !buffer.contains("<") {
            let out = buffer
            buffer = ""
            return out.isEmpty ? [] : [out]
        }
        let cleaned = ToolTagSplitter.stripFunctionBlocks(buffer)
        // 若有未闭合的工具起始标签（<function...> / <tool_call>），整段留在 buffer
        // 等 </function> 到达后一起剥掉，绝不提前放行。
        if Self.hasUnclosedToolTag(cleaned) {
            buffer = cleaned
            return []
        }
        // 普通正文：若尾部有未闭合的 '<'（半截标签），留 buffer 等下一 chunk。
        guard let lastLt = cleaned.lastIndex(of: "<") else {
            let out = cleaned
            buffer = ""
            return out.isEmpty ? [] : [out]
        }
        let afterLt = cleaned[cleaned.index(after: lastLt)...]
        if afterLt.contains(">") {
            let out = cleaned
            buffer = ""
            return out.isEmpty ? [] : [out]
        }
        let safe = String(cleaned[..<lastLt])
        buffer = String(cleaned[lastLt...])
        return safe.isEmpty ? [] : [safe]
    }

    mutating func flush() -> [String] {
        var cleaned = ToolTagSplitter.stripFunctionBlocks(buffer)
        // flush 时若仍有未闭合工具标签，把半截标签整段丢弃，不泄漏到正文。
        if Self.hasUnclosedToolTag(cleaned) { cleaned = "" }
        buffer = ""
        return cleaned.isEmpty ? [] : [cleaned]
    }

    /// 是否含未闭合的工具标签起始（<function...> 或 <tool_call>）。
    private static func hasUnclosedToolTag(_ text: String) -> Bool {
        func hasUnclosed(_ open: String, _ close: String) -> Bool {
            var searchStart = text.startIndex
            while let r = text.range(of: open, range: searchStart..<text.endIndex) {
                let after = text.index(after: r.lowerBound)
                if text.range(of: close, range: after..<text.endIndex) == nil { return true }
                searchStart = r.upperBound
            }
            return false
        }
        return hasUnclosed("<function", "</function>") || hasUnclosed("<tool_call", "</tool_call>")
    }
}

/// 剥离工具调用标记，避免结构化工具调用同时污染正文。
/// 支持两类方言：
/// - `<tool_call>...</tool_call>`（Qwen / GLM4 / Spark / JSON）
/// - `<function name="...">...</function>`（MiniCPM5 等裸 function 格式）
struct ToolTagSplitter {
    private let toolCallOpen = "<tool_call>"
    private let toolCallClose = "</tool_call>"
    private let functionClose = "</function>"
    /// 当前正在剥的闭合标签；nil 表示不在工具块内。
    private var activeClose: String?
    private var buffer = ""

    mutating func feed(_ chunk: String) -> [String] {
        buffer += chunk
        var output: [String] = []

        while true {
            if let close = activeClose {
                guard let range = buffer.range(of: close) else {
                    // 保留可能被拆散的闭合标签前缀。
                    let keep = close.count - 1
                    if buffer.count > keep {
                        buffer = String(buffer[buffer.index(buffer.endIndex,
                                                            offsetBy: -keep)...])
                    }
                    break
                }
                buffer.removeSubrange(..<range.upperBound)
                activeClose = nil
            } else {
                // 找最早的起始标签：<tool_call> 或 <function name=/<function=
                let tcRange = buffer.range(of: toolCallOpen)
                let fnRange = Self.functionOpenRange(in: buffer)
                let chosen: (range: Range<String.Index>, close: String)?
                switch (tcRange, fnRange) {
                case (let a?, let b?):
                    chosen = a.lowerBound <= b.lowerBound
                        ? (a, toolCallClose) : (b, functionClose)
                case (let a?, nil):
                    chosen = (a, toolCallClose)
                case (nil, let b?):
                    chosen = (b, functionClose)
                case (nil, nil):
                    chosen = nil
                }
                guard let pick = chosen else {
                    // 仅当 buffer 尾部确实是某个起始标签的真前缀时才保留，
                    // 否则整段吐出（旧实现无条件保留 18 字符会切碎正文）。
                    let candidates = ["<tool_call>", "<function"]
                    var keep = 0
                    for tag in candidates {
                        let maxKeep = min(tag.count - 1, buffer.count)
                        for n in stride(from: maxKeep, through: 1, by: -1) {
                            if String(buffer.suffix(n)) == String(tag.prefix(n)) {
                                keep = max(keep, n)
                                break
                            }
                        }
                    }
                    let split = buffer.index(buffer.endIndex, offsetBy: -keep)
                    let ready = String(buffer[..<split])
                    if !ready.isEmpty { output.append(ready) }
                    buffer = String(buffer[split...])
                    break
                }
                let before = String(buffer[..<pick.range.lowerBound])
                if !before.isEmpty { output.append(before) }
                buffer.removeSubrange(..<pick.range.upperBound)
                activeClose = pick.close
            }
        }
        // 兜底：流式状态机可能因跨 chunk 边界漏剥完整的工具块，输出前再统一清一遍，
        // 确保任何 <function>...</function> 都不污染对话正文。
        return output.map { Self.stripFunctionBlocks($0) }
    }

    /// 剥掉文本里完整的工具调用 XML 块：
    /// - MiniCPM 裸 `<function ...>...</function>`
    /// - Qwen / GLM4 / Spark 的 `<tool_call>...</tool_call>`（JSON / arg_key 方言）
    /// 预编译一次：流式净化器每收到一个 token chunk 都会调用本方法，
    /// 旧实现每次重建两条 NSRegularExpression（长输出下是显著 CPU 开销）。
    private static let toolBlockRegexes: [NSRegularExpression] = [
        #"<function(?:\s*name\s*=|=)[^>]*>[\s\S]*?</function>"#,
        #"<tool_call>[\s\S]*?</tool_call>"#,
    ].compactMap {
        try? NSRegularExpression(pattern: $0, options: [.dotMatchesLineSeparators])
    }

    static func stripToolBlocks(_ text: String) -> String {
        var result = text
        for regex in Self.toolBlockRegexes {
            let range = NSRange(result.startIndex..<result.endIndex, in: result)
            result = regex.stringByReplacingMatches(in: result, options: [], range: range,
                                                   withTemplate: "")
        }
        return result
    }

    /// 兼容旧名（ToolTagSplitter 内部调用）。
    static func stripFunctionBlocks(_ text: String) -> String { stripToolBlocks(text) }

    /// 定位裸 `<function name="...">` 或 `<function=...>` 起始标签。
    /// 只匹配带 name 属性的调用形式，避免把正文里的普通 XML `<function>` 误剥。
    private static let functionOpenRegex = try? NSRegularExpression(
        pattern: #"<function(?:\s*name\s*=|=)[^>]*>"#)

    private static func functionOpenRange(in text: String) -> Range<String.Index>? {
        guard let regex = Self.functionOpenRegex else { return nil }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        guard let match = regex.firstMatch(in: text, options: [], range: range) else { return nil }
        return Range(match.range, in: text)
    }

    mutating func flush() -> [String] {
        let text = buffer
        buffer = ""
        guard activeClose == nil, !text.isEmpty else { return [] }
        let cleaned = Self.stripFunctionBlocks(text)
        return cleaned.isEmpty ? [] : [cleaned]
    }
}

// MARK: - 加载状态

/// chat template 探针结果。
private struct TemplateProbe: Sendable {
    /// 模板是否已经以思考起始标签结尾（生成内容直接从思考开始）。
    /// 兼容 `<think>` / `<thinking>` 两种方言。
    var startInThink: Bool
    /// 最后一个 assistant 标记之后的模板文本，用于重建 rawContent。
    var generationPrefix: String
}

/// 模型容器只加载一次；失败后缓存错误，避免重复加载大模型。
private actor LLMLoadState {
    private var container: ModelContainer?
    private var failure: AgentError?
    /// 模板探针按 thinking 开关分别缓存：同一模型可能同时服务摘要（关闭）
    /// 与前台对话（开启），两种模板尾部的生成前缀不同。
    private var probes: [Bool: TemplateProbe] = [:]

    func container(directory: URL) async throws -> ModelContainer {
        if let container { return container }
        if let failure { throw failure }

        do {
            // Spark-X2.6（config.json 的 model_type = spark2_5）是自定义架构，
            // mlx-swift-lm 内置表里没有；必须在 loadContainer 之前注册 creator，
            // 否则 ModelTypeRegistry 会抛 unsupportedModelType。注册幂等，
            // 对其它 model_type 无副作用。
            await SparkModel.register()
            // MiniCPM5-15B-A2.5B（model_type = minicpm5_moe）同理：MoE + gated
            // attention 架构不在内置表里，注册后才能加载；注册幂等。
            await MiniCPM5MoEModel.register()
            let container = try await LLMModelFactory.shared.loadContainer(
                from: directory,
                using: LocalTokenizerLoader()
            )
            self.container = container
            return container
        } catch {
            let wrapped = AgentError.llm(
                "MLX 模型加载失败（\(directory.path)）：\(error.localizedDescription)"
            )
            failure = wrapped
            throw wrapped
        }
    }

    func unload() {
        container = nil
        probes = [:]
        failure = nil
    }

    func templateProbe(container: ModelContainer, enableThinking: Bool) async throws -> TemplateProbe {
        if let probe = probes[enableThinking] { return probe }

        let tokens = try await container.perform { context in
            try context.tokenizer.applyChatTemplate(
                messages: [["role": "user", "content": "ping"]],
                tools: nil,
                additionalContext: ["enable_thinking": enableThinking]
            )
        }
        let rendered = await container.decode(tokenIds: tokens)
        let startInThink = templateStartsInThink(rendered)

        var prefix = ""
        if let range = rendered.range(of: "<|im_start|>assistant", options: .backwards) {
            prefix = String(rendered[range.upperBound...])
        }

        let result = TemplateProbe(startInThink: startInThink, generationPrefix: prefix)
        probes[enableThinking] = result
        return result
    }
}
