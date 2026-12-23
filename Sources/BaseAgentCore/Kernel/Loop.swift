import Foundation

// MARK: - 内核注入的能力

/// 内核只做控制流：LLM、工具、取消与日志全部通过闭包注入。
///
/// 这样内核不依赖 `Agent` 类，也不持有任何工具实现。
public struct KernelRuntime {
    public typealias StreamFunction = ([ChatMessage], [JSONValue], Double)
        -> AsyncThrowingStream<LLMStreamEvent, Error>
    public typealias ExecuteFunction = ([ToolCall]) async throws -> [ToolResult]

    /// 发起一次流式 LLM 调用：(messages, tools, temperature)。
    public var stream: StreamFunction
    /// 请求级覆盖版 stream（如空正文重试时关闭 thinking 让模型直接作答）。
    /// nil 时回退 `stream`（兼容测试 mock 与未迁移的构造方）。
    public var streamWithOptions: (([ChatMessage], [JSONValue], Double, LLMRequestOptions)
        -> AsyncThrowingStream<LLMStreamEvent, Error>)?
    /// 分发一批工具调用，返回与调用顺序一致的结果。
    public var execute: ExecuteFunction
    /// 工具 schema（对应 Python dispatcher.schemas()）。
    public var schemas: () throws -> [JSONValue]
    /// 协作式取消轮询。
    public var shouldCancel: () -> Bool
    /// 历史被改写时丢弃本地后端的跨轮 KV 缓存（HTTP 后端为空）。
    public var invalidateKV: (() -> Void)?
    /// 内核日志。
    public var log: (String) -> Void

    public init(stream: @escaping StreamFunction,
                streamWithOptions: (([ChatMessage], [JSONValue], Double, LLMRequestOptions)
                    -> AsyncThrowingStream<LLMStreamEvent, Error>)? = nil,
                execute: @escaping ExecuteFunction,
                schemas: @escaping () throws -> [JSONValue] = { [] },
                shouldCancel: @escaping () -> Bool = { false },
                invalidateKV: (() -> Void)? = nil,
                log: @escaping (String) -> Void = { _ in }) {
        self.stream = stream
        self.streamWithOptions = streamWithOptions
        self.execute = execute
        self.schemas = schemas
        self.shouldCancel = shouldCancel
        self.invalidateKV = invalidateKV
        self.log = log
    }
}

/// 最近一次工具失败（工具名 + 错误摘要）。
public struct ToolFailure: Sendable, Equatable {
    public var name: String
    public var error: String
    public init(name: String, error: String) {
        self.name = name
        self.error = error
    }
}

/// 失败上下文快照，供上层在「自动续跑」的段之间传递。
public struct FailureSnapshot: Sendable {
    public var failedTotal: Int
    public var lastFail: ToolFailure?
    public var failSigs: [String]
    public var failStreak: Int
    public var finishNudge: Int
    public var planFinishNudge: Int
    public var blockNudge: Int
    public var emptyRetry: Int
    public var reaskGuard: Int
    public var planNudged: Int
    public var didWork: Bool
    /// 自动续跑跨段保留：步骤内失败数与重复调用检测。
    public var stepFails: Int
    public var repeatStreak: Int
    public var lastCallSigs: [String]
    /// 跨段保留：意图空转与上下文超长重试的已用额度。旧实现每段都重新
    /// 发放完整配额，等于把上限放大到段数倍。
    public var intentStall: Int
    public var shrinkGuard: Int
    /// 跨段保留：已成功调用的重发拦截 + 同一计划原样重建拦截。
    /// 旧实现每段 run() 都清空，自动续跑第 2/3 段从零开始，模型得以把上段
    /// 已成功执行过的调用/计划原样重跑一遍 → 验收再次打回 → 3 段耗尽白跑。
    /// 与 failSigs / repeatStreak 一样跨段传递，让拦截在续跑段继续生效。
    public var successSigs: [String]
    public var goalSuccessSigs: [String]
    public var planCreateGoals: [String: Int]
    /// 被截断结果的回读句柄，必须与上面的签名一起跨段传递：否则续跑段
    /// 命中 successSigs 拦截时拿不到句柄，模型被推进「结果见上轮」的死路。
    public var spillNotes: [String: String]
    public var goalSpillNotes: [String: String]

    public init(failedTotal: Int = 0, lastFail: ToolFailure? = nil,
                failSigs: [String] = [], failStreak: Int = 0,
                finishNudge: Int = 0, planFinishNudge: Int = 0,
                blockNudge: Int = 0, emptyRetry: Int = 0,
                reaskGuard: Int = 0, planNudged: Int = 0,
                didWork: Bool = false, stepFails: Int = 0,
                repeatStreak: Int = 0, lastCallSigs: [String] = [],
                intentStall: Int = 0, shrinkGuard: Int = 0,
                successSigs: [String] = [], goalSuccessSigs: [String] = [],
                planCreateGoals: [String: Int] = [:],
                spillNotes: [String: String] = [:],
                goalSpillNotes: [String: String] = [:]) {
        self.failedTotal = failedTotal
        self.lastFail = lastFail
        self.failSigs = failSigs
        self.failStreak = failStreak
        self.finishNudge = finishNudge
        self.planFinishNudge = planFinishNudge
        self.blockNudge = blockNudge
        self.emptyRetry = emptyRetry
        self.reaskGuard = reaskGuard
        self.planNudged = planNudged
        self.didWork = didWork
        self.stepFails = stepFails
        self.repeatStreak = repeatStreak
        self.lastCallSigs = lastCallSigs
        self.intentStall = intentStall
        self.shrinkGuard = shrinkGuard
        self.successSigs = successSigs
        self.goalSuccessSigs = goalSuccessSigs
        self.planCreateGoals = planCreateGoals
        self.spillNotes = spillNotes
        self.goalSpillNotes = goalSpillNotes
    }
}

// MARK: - 常量（对齐 Python loop.py）

private let maxEmptyRetry = 3
private let llmRetryBaseDelay = 1.5
private let maxLLMRetries = 2
private let l0HardCap = 20_000

private let truncationMarks = ["[!!! 流异常中断", "!!!Error:", "max_tokens !!!]"]
private let codeBlockPattern = "```[a-zA-Z0-9_]*\\n[\\s\\S]{50,}?```"
private let tagStripPattern = "<(thinking|think|summary)>[\\s\\S]*?</\\1>"

private let planNudgeMax = 3
private let multistepHintPattern =
    "(步骤|计划|规划|先做|先要|然后|接着|依次|分别|逐个|多个|多项|"
    + "第[一二三四五六七八九十\\d]+步|^\\s*\\d+[\\.、\\)]|一、|二、|首先|其次|最后|"
    + "以下任务|分别做|依次做|分步)"
private let multistepVerbPattern =
    "(重构|重写|批量|全部|所有|每个|一系列|整套|完整|"
    + "部署|迁移|搭建|改造|升级|替换|整合|拆分|合并|"
    + "整理|归档|备份|还原|恢复|排查|定位并|分析并|"
    + "获取|查询|搜索|读取|抓取|下载|"
    + "制定|实现|开发|配置|初始化|生成报告|写一份|做一份)"

private let planFinishHint = """
[System] 你既没有调用 update_plan 把计划写入执行计划（Session.working['plan'] 为空），也没有发出任何实际工具调用——任务等于什么都没做，哪怕你在文本里给出了结论也只是猜测。
请立即：1) 需要外部信息时直接发出第一步的实际工具调用（如 web_scan 获取页面、rag_tools(op=\"search\") 查询知识库）并持续推进；2) 或用 update_plan(op='create', goal=..., steps=[...]) 先登记计划，紧接着发出第一步调用。
禁止只在文本里描述计划或给出来自猜测的结论——每一步都必须真正调用工具，拿到真实结果后再总结。
"""

private let finishNudgeMax = 2
/// 反思门上限。实测一次多步任务可被放大到 29 次 LLM 调用 / 108s，
/// 每次提醒都会让模型再多生成一轮并把提示累积进上下文；收紧到能
/// 纠偏即可，失败场景也别无限重试。
private let finishNudgeFailMax = 4
private let finishNudgePlanMax = 3
/// 「只声明要做什么、却一次工具都不发」最多容忍几轮。小模型会把
/// `update_plan` 协议复述成文字，内核再提示「先建计划」就会形成正反馈，
/// 计划与第一步永远不推进；两次之后必须收敛，不能无限提示。
private let maxIntentStall = 2
private let maxFailSigs = 8
/// 跨段传递的成功调用/计划签名上限。成功调用数量通常远多于失败，给 32
/// 足够覆盖一次请求内的真实调用，同时防止签名集合无限膨胀。
private let maxReplayGuardSigs = 32
private let minAttemptsBeforeBlock = 3
private let blockNudgeMax = 2
private let repeatCallWarn = 1
private let repeatCallLimit = 3
/// 成果核验反思的最多打回次数：以资深专家身份审视最终结果，质量不达标
/// 最多打回完善 2 次，之后无论是否完美都收下，避免无限自我批评死循环。
private let reviewMax = 2
/// 单次大纲（rag_tools(op="outline")）之后允许的 rag_tools(op="search") 次数硬上限。
/// 超过后内核直接把多余检索预置为失败，逼模型基于已有结果 + 大纲摘要作答，
/// 杜绝「同一问题反复换关键词 scatter 检索」的无效搜索。
private let maxRagSearchesPerOutline = 5

private let askUserPattern =
    "(请(提供|告诉|告知|说明|补充|指定|确认)|需要(你|您)(提供|告诉|确认|补充)|"
    + "能否(提供|告诉|说明)|麻烦(提供|告诉)|"
    + "(哪个|哪些)(文件|目录|路径|项目|模块|分支|环境)|"
    + "想?要我(先)?(做|处理|修改|改)|希望我(做|先做)|你希望|你想要)"

/// 只在一段内核循环的**首轮**注入一次。旧实现每个 THINK 轮都 `pending +=`
/// 一遍（约 200 字），而 pending 会随 userText 写进 `rec.prompt` 永久留在
/// 历史里，于是每重试一轮上下文就多一段重复训诫，prefill 单调变长。
private let planGateHint = """

[System] 非平凡任务先 update_plan(op="create", goal=..., steps=[...]) 登记 2~7 步；计划与首个工具调用可同轮发出。登记后立即执行，每步完成用 update_plan(op="patch", status="done") 收尾，不要只登记计划就停下。
"""

// MARK: - KernelLoop

/// 三态自动机主循环：THINK → ACT →（CONSOLIDATE）→ THINK。
///
/// 它不拥有工具实现、不拥有记忆、不拥有 RAG —— 那些都是注入的能力。
public final class KernelLoop {
    public private(set) var state: KernelState = .think
    public let session: Session
    public let budget: ContextBudget
    public let consolidateEvery: Int
    public let maxToolChars: Int
    /// RAG 工具结果进历史的收紧上限（字符）。0 表示不额外收紧，沿用 L1 的
    /// `maxToolChars`。见 `AgentConfig.kernelRagHistoryChars`。
    public let ragHistoryChars: Int
    public var maxTurns: Int
    public private(set) var distillRequested = false

    private let runtime: KernelRuntime
    private let callbacks: AgentCallbacks
    private let config: AgentConfig
    private let systemPrompt: () -> String
    /// 动态上下文（命中技能/知识库状态），追加到当前轮 user 消息尾部。
    private let dynamicContext: () async -> String
    private let hooks: KernelHooks

    private var schemasCache: [JSONValue]?
    private var schemaTokens = 0
    private var emptyRetry = 0
    /// 最近一次 THINK 的输出被截断（工具调用未生成完整）。
    private var truncated = false
    private var shrinkGuard = 0
    private var reaskGuard = 0
    private var turnsUsed = 0
    private var lastConsolidatedTurn = -1
    /// 同一轮只做一次「提前折叠」，避免单轮内容本身就超顶时死循环。
    private var lastEarlyFoldTurn = -1
    private var totalTokens = 0
    private var finishNudge = 0
    /// 请求级预算账本（由 Agent 注入，跨自动续跑各段共享）。
    /// nil = 不启用任何请求级护栏，行为与旧版完全一致。
    public var ledger: RequestLedger?

    // ---- 失败恢复记账（每次 run() 重置）----
    private var failStreak = 0
    private var failedTotal = 0
    private var lastFail: ToolFailure?
    private var failSigs: [String] = []
    private var stepFails = 0
    private var blockNudge = 0
    private var didWork = false
    /// 本段是否至少有一次「真正成功」的工具结果。preset 预置失败、调度异常
    /// 都不算；成果核验反思只能建立在真实数据之上，不能因为「发过工具调用」
    /// 就把幻觉结论核验通过。
    private var hasToolSuccess = false
    /// 意图空转耗尽后由内核代发过一次 web_scan（一段只兜底一次）。
    private var didFallbackFetch = false
    /// 意图空转耗尽后由内核代发过一次 web_search（一段只兜底一次）。
    private var didFallbackSearch = false
    /// 意图空转耗尽后由内核代发过一次 long_memory(op="search")。
    private var didFallbackMemorySearch = false
    /// 问「知识库里有什么」时内核代发 rag_tools(status) 的兜底（只发一次）。
    private var didFallbackKBStatus = false
    /// 兜底抓取拿到的真实内容：模型若仍不给正文，失败说明里也要交付它。
    private var fallbackToolText = ""
    private var planNudged = 0
    private var planFinishNudge = 0
    /// 本段内 update_plan(create) 调用失败的次数。工具层已兼容缺 op 的旧
    /// 格式，这里的失败通常是 goal/steps 缺失等真实错误；纠正提示先于
    /// 内核代建生效，避免一失败就把计划锁死成固定的两步模板。
    private var planCreateFailures = 0
    /// 代建前的纠正预算：失败后给模型几次带正确示例的重试机会。
    private let maxPlanCreateCorrections = 2
    /// 连续「只描述计划 / 只声明要开工」却零工具调用的轮数。
    private var intentStall = 0
    /// 规划提示是否已在本段注入过（一段只注入一次）。
    private var planGateHintInjected = false
    /// 动态上下文是否已在本段注入过。`dynamicContext()` 按「一次用户请求」
    /// 冻结内容，同一段内逐轮注入只是把同一份 ~7.5k 字符重复写进历史。
    private var dynamicContextInjected = false
    private var repeatStreak = 0
    private var lastCallSigs: [String] = []
    /// 成果核验反思：已进行的核验轮数（0=尚未核验）与当前候选答复。
    private var reviewRounds = 0
    private var reviewCandidate = ""
    // ---- 内核决策门（complete 收尾拦截 + plan_step 计划评审）----
    /// 决策判定器（MeteorKernelJudge）。Agent 按配置装配；nil = 功能关闭，
    /// 内核行为与未接入前完全一致。判定失败/超时由实现返回 nil，静默放行。
    public var decisionJudge: KernelDecisionJudge?
    /// 收尾拦截已触发次数（预算 = config.kernelDecisionGateMaxFinishBlocks）。
    private var decisionFinishBlocks = 0
    /// 生成前判定已放行：本轮任务的证据已确认足够，收尾时不再重复判定。
    private var decisionPrechecked = false
    /// 本轮任务中 rag_search 曾返回最高相似度 > 0.5 的切片：检索本身已找到
    /// 匹配材料，视为完成度达成，生成前门与收尾门都不再做完成度判定。
    private var ragHighConfidence = false
    /// 计划评审提示已触发次数（预算 = config.kernelDecisionGateMaxPlanReviews）。
    private var decisionPlanReviews = 0
    /// 已评审过的计划标识（goal+stepCount），同一计划只评审一次。
    private var decisionReviewedPlanKey = ""
    /// 执行前计划完整性门：签名 = goal + 步骤标题。评审状态绑定「当前计划内容」，
    /// 而非某次 create 事件，才能覆盖「create 与工具分批」「patch 修订后再执行」等路径。
    /// 已通过的签名：后续执行同计划不再重复评审。
    private var planApprovedKey = ""
    /// 被拦下的签名：模型未修订就原样重发时继续拦截，不依赖其它守卫偶然兜底。
    private var planBlockedKey = ""
    /// 判定调用硬上限（每次评审都计数，不只 false）：防止模型反复改计划把
    /// 决策模型调用次数拉到无界。耗尽后静默放行，避免把任务永久卡在计划阶段。
    private var planCompleteCalls = 0
    private static let maxPlanCompleteCalls = 8
    /// 连续命中 blockedKey（模型未按提示修订就重发）的次数。达上限则放行，
    /// 避免固执模型把任务卡死在计划阶段白跑 3 段；放行时记日志便于事后定位。
    private var planBlockedStreak = 0
    private static let maxPlanBlockedStreak = 2
    /// 本用户请求开始时 session.turns 的长度。用于 lastSubstantiveAssistantText()
    /// 限定回退范围，避免跨请求串台取到旧任务的实质正文。
    private var requestTurnFloor = 0
    /// 成功返回过结果的调用签名：完全相同参数再发一次，结果不会变。
    /// 模型常「拿到 web_scan 结果却原样重发刷屏」，用它在 preset 阶段直接
    /// 拦截，强令基于已有结果作答或换参数，而不是等 4 次重复才终止。
    private var successSigs: Set<String> = []
    /// 被内核截断且已落盘的结果：调用签名 → 回读尾注。用于两处：
    /// ① 给历史里的 ToolResultRecord 挂 `kernelNote`（渲染在数据边界之外）；
    /// ② 相同调用被 successSigs 拦截时，把「怎么拿回被裁掉的部分」一起告诉模型。
    private var spillNotesBySig: [String: String] = [:]
    /// 「同一目标」维度：读类工具（file_tools read / web_scan / web_search /
    /// rag_tools search）按目标归一后，同样做成功重发拦截与回读句柄映射。
    /// 与严格 callSig 体系并存——改分页细节绕过不了这里。
    private var goalSuccessSigs: Set<String> = []
    private var goalSpillNotes: [String: String] = [:]
    /// 同一「计划签名」的 update_plan(create) 次数：模型会把
    /// 「create→patch→clear→create」反复当推进（实测同一任务 4 次）。
    /// 签名 = goal + steps 全文，只有一字不差的重建才算空转；模型根据决策门
    /// 评审建议删减/补充步骤后签名不同，放行（避免误伤合理的计划修订）。
    private var planCreateGoals: [String: Int] = [:]
    // ---- 确定性验收门（收尾前）----
    /// 验收断言规格。nil = 未启用：内核行为与接入前完全一致（零 prompt 变化、
    /// 零额外 IO）。由上层按请求注入，不写进配置默认值。
    public var acceptanceSpec: AcceptanceSpec?
    /// 本请求已打回次数（预算 = config.kernelAcceptanceMaxNudges）。
    /// 按「用户请求」重置，自动续跑各段共享同一份预算。
    private var acceptanceNudges = 0
    /// 本请求已发生的工具调用（成功标记只有 ACT 阶段拿得到）：
    /// 验收的 used_tool / tool_calls_at_most / 无完成幻觉断言依赖它。
    private var acceptanceCalls: [AcceptanceToolCall] = []
    /// 请求级预算「即将耗尽」提醒是否已注入（本请求只提醒一次）。
    private var budgetWrapUpHinted = false
    /// 技能执行协议：本请求已发出的「按步骤推进」监督提醒次数（上限 2）。
    private var skillSupervisionCount = 0
    /// B1：已取得的「信息目标」签名（按目标归一，忽略 top_k/limit 等分页细节），
    /// 以及上次收尾打回时的快照；用于判断打回后是否真正带来新信息。
    private var informationSigs: Set<String> = []
    private var finishBlockBaseline: Set<String>?
    /// C1：本请求是否已为「收尾打回」延后过一次周期折叠（避免永久跳过折叠）。
    private var finishBlockDeferredConsolidation = false
    private var toolCallCounter = 0
    /// 当前检索预算已用次数；只在 beginRequest（每次 run()）清零，
    /// rag_tools(op="outline") 不再重置，避免反复 outline 无限刷新预算。
    private var ragSearchCount = 0
    private var resume = false
    private var pendingSeed: FailureSnapshot?

    public init(runtime: KernelRuntime,
                config: AgentConfig,
                callbacks: AgentCallbacks? = nil,
                systemPrompt: @escaping () -> String,
                dynamicContext: @escaping () async -> String = { "" },
                session: Session? = nil,
                hooks: KernelHooks? = nil,
                maxTurns: Int = 0) {
        self.runtime = runtime
        self.config = config
        self.callbacks = callbacks ?? NoopCallbacks()
        self.systemPrompt = systemPrompt
        self.dynamicContext = dynamicContext
        self.hooks = hooks ?? NoopKernelHooks()

        let resolved = session ?? Session(
            budget: ContextBudget(total: config.effectiveKernelContextTokens),
            rawTurns: config.kernelRawTurns == 0 ? 20 : config.kernelRawTurns,
            maxDigestLines: config.kernelMaxDigestLines == 0 ? 20 : config.kernelMaxDigestLines
        )
        self.session = resolved
        // 必须与 Session 共用同一个预算对象，否则内核记的账和 Session 折叠时
        // 读的余额是两本账。
        self.budget = resolved.budget

        // 折叠会丢弃旧历史并强制一次 KV 重建；周期至少 2 轮，避免每个用户回合
        // 都重建。默认 8 轮：折叠后保留最近 2 轮原文，新前缀 = system + 2 轮，
        // prefill 仍远短于整段历史，也避免了折叠处上下文断裂。
        // 周期不能超过 raw 窗口：超出时窗口每轮都滑动，等于每轮都重建。
        let configured = max(2,
            config.kernelConsolidateEvery == 0 ? 18 : config.kernelConsolidateEvery)
        self.consolidateEvery = max(1, min(configured, max(1, resolved.rawTurns)))
        self.maxToolChars = config.kernelMaxToolChars == 0 ? 12_000 : config.kernelMaxToolChars
        self.ragHistoryChars = config.kernelRagHistoryChars
        let fallbackTurns = config.maxIterations == 0 ? 15 : config.maxIterations
        self.maxTurns = max(1, maxTurns == 0 ? fallbackTurns : maxTurns)
    }

    // MARK: 工具 schema

    public func setSchemas(_ schemas: [JSONValue]) {
        schemasCache = schemas
        schemaTokens = schemas.isEmpty
            ? 0
            : TokenEstimator.estimate(JSONValue.array(schemas).jsonString())
        budget.setUsed("tools", tokens: schemaTokens)
    }

    public func schemas() -> [JSONValue] {
        if schemasCache == nil {
            do {
                setSchemas(try runtime.schemas())
            } catch {
                // 静默降级成「没有任何工具」会让模型空跑，至少留一条日志。
                log("[kernel] 工具 schema 获取失败，本轮将无工具可用: \(describe(error))")
                setSchemas([])
            }
        }
        budget.setUsed("tools", tokens: schemaTokens)
        return schemasCache ?? []
    }

    /// 工具集动态变化（例如 MCP 异步注册完成）后强制下一轮重建 schema。
    public func invalidateSchemas() {
        schemasCache = nil
        schemaTokens = 0
        budget.setUsed("tools", tokens: 0)
    }

    // MARK: 主循环

    // MARK: - 主循环

    /// 执行一段内核循环。
    ///
    /// `emitFinished=false` 供「自动续跑」使用：续跑段是同一个用户轮次的一部分，
    /// 不能重复触发 `hooks.finished`（它会启动 L4 蒸馏等请求收尾任务）。
    /// 事实抽取已改为按 4 小时文件游标在请求收尾调度，不在这里按轮触发。
    /// `toolsEnabled=false` 只用于「不提供任何工具 schema」的纯文本调用。
    public func run(_ userInput: String,
                    resume: Bool = false,
                    emitFinished: Bool = true,
                    toolsEnabled: Bool = true,
                    images: [Data] = []) async -> KernelResult {
        let session = self.session
        state = .think
        emptyRetry = 0
        shrinkGuard = 0
        reaskGuard = 0
        finishNudge = 0
        failStreak = 0
        failedTotal = 0
        lastFail = nil
        failSigs = []
        stepFails = 0
        blockNudge = 0
        didWork = false
        hasToolSuccess = false
        didFallbackFetch = false
        didFallbackSearch = false
        didFallbackMemorySearch = false
        didFallbackKBStatus = false
        fallbackToolText = ""
        planNudged = 0
        planFinishNudge = 0
        planCreateFailures = 0
        intentStall = 0
        planGateHintInjected = false
        dynamicContextInjected = false
        repeatStreak = 0
        lastCallSigs = []
        successSigs.removeAll()
        spillNotesBySig.removeAll()
        goalSuccessSigs.removeAll()
        goalSpillNotes.removeAll()
        planCreateGoals.removeAll()
        reviewRounds = 0
        reviewCandidate = ""
        ragSearchCount = 0
        self.resume = resume
        if let seed = pendingSeed {
            failedTotal = seed.failedTotal
            lastFail = seed.lastFail
            failSigs = Array(seed.failSigs.suffix(maxFailSigs))
            failStreak = seed.failStreak
            finishNudge = seed.finishNudge
            planFinishNudge = seed.planFinishNudge
            blockNudge = seed.blockNudge
            emptyRetry = seed.emptyRetry
            reaskGuard = seed.reaskGuard
            planNudged = seed.planNudged
            didWork = seed.didWork
            stepFails = seed.stepFails
            repeatStreak = seed.repeatStreak
            lastCallSigs = Array(seed.lastCallSigs.suffix(8))
            intentStall = seed.intentStall
            shrinkGuard = seed.shrinkGuard
            // 成功调用/计划重建的拦截签名跨段保留：续跑段不再从零开始，
            // 上段已成功执行过的调用、已原样建过的计划会被 preset 直接拦截。
            successSigs = Set(seed.successSigs)
            goalSuccessSigs = Set(seed.goalSuccessSigs)
            planCreateGoals = seed.planCreateGoals
            // 配套的截断回读句柄同步恢复，否则拦截时拿不到被裁掉的内容。
            spillNotesBySig = seed.spillNotes
            goalSpillNotes = seed.goalSpillNotes
        }
        pendingSeed = nil
        turnsUsed = 0
        distillRequested = false
        // 任务锚点输入：新请求时记录用户问题原文（续跑段 userInput 为空则
        // 沿用上一段的，保证自动续跑的锚点仍指向同一个任务）。
        if !userInput.isEmpty {
            session.currentRequestInput = userInput
        }

        var pending = userInput
        /// 出现过「只有思考没有正文」的空回复后，本轮剩余调用关闭 thinking，
        /// 让模型直接给出 <summary> + 正文（2026-11-08 cnn.com 事故）。
        var forceNoThinking = false
        var finalText = ""
        var exitReason: ExitReason = .maxTurns
        /// 触发 `.done` 退出的最后一轮是否为「无工具纯文字回答」。文字步骤
        /// （说明 / 总结 / 边界）本就靠文字收尾，不应被当成「步骤未完成」训诫。
        var finalTurnNoTool = false
        // 多模态图像只挂到「本次 run 的第一条用户消息」（即触发本轮的用户输入），
        // 不重复挂到后续的工具有/续跑轮次。resume（自动续跑）由 Agent 显式传空。
        var attachImages: [Data]? = images.isEmpty ? nil : images
        if let attachImages {
            // 旁路观测：图像 token 估算只进 trace，不参与折叠/预算判定（KV 保护）。
            AgentTrace.record(turn: 0, phase: "images",
                              detail: "count=\(attachImages.count) est_tokens=\(TokenEstimator.estimate(images: attachImages))")
        }

        while turnsUsed < maxTurns {
            if cancelled() {
                log("[kernel] 收到取消请求，终止")
                exitReason = .cancelled
                break
            }
            // 请求级预算（默认全禁用）：账本只做「是否停止」判定，不参与
            // 消息渲染、不改 prompt，也不会触发 invalidateKVCache。
            if noteBudgetStopIfNeeded("请求级预算命中，终止") != nil {
                // 与「工具主动中断」分开：下游文案/计划面板不能把工具中断
                // 误报成「请求级预算耗尽」。
                exitReason = .budgetExceeded
                break
            }
            // 请求级预算即将耗尽：提前一次性提醒模型收尾。命中即停只能把
            // 「已取得的工具结果」丢在半路，提前收尾才能交付出去。
            // 限额默认全 0 = 禁用，未配置时本分支恒不触发（prompt 零变化）。
            if !budgetWrapUpHinted, let warn = ledger?.nearingLimit() {
                budgetWrapUpHinted = true
                pending += "\n\n" + Self.budgetWrapUpHint(warn)
                log("[kernel] 请求级预算即将耗尽：\(warn.reason)（\(warn.detail)），提醒收尾")
                gate("request_budget", action: .nudge, value: warn.reason,
                     limit: warn.detail, detail: "预算即将耗尽，提醒收尾")
            }

            // ---- CONSOLIDATE ----
            // 折叠只在启用了工具的正式轮进行：折叠会 invalidateKV 并触发
            // didFold → warmup，MLX 丢掉刚累积的会话缓存，GGUF 要重跑整段
            // 前缀 prefill。
            if toolsEnabled, needsConsolidate() {
                state = .consolidate
                lastConsolidatedTurn = session.currentTurn
                let foldReason: String
                // needsAutoShrink = 已用超过 90% 最大上下文：经上层
                // shrinkSession 折叠到 60% 回水线（逐轮自带 summary 的
                // 确定性折叠，不调 LLM），被折叠轮的摘要行回注 <earlier_context>。
                // 注意不用 totalOver（79% 输出预留线），那是预算分配量。
                if budget.needsAutoShrink, shrinkGuard < 3 {
                    foldReason = "context-90"
                    shrinkGuard += 1
                    let shrunk = await hooks.consolidated(session, reason: "context-90")
                    log("[kernel] CONSOLIDATE (上下文 >90%) shrunk=\(shrunk) "
                        + session.statsDescription())
                    gate("consolidate", action: .continue,
                         value: "context-90 shrunk=\(shrunk)",
                         limit: "90% context", detail: "自动收缩")
                    if shrunk {
                        runtime.invalidateKV?()
                    } else {
                        // 上层没有接住（如未绑定回调）：退化成确定性折叠，
                        // 摘要行同样回注 earlier_context，保证不死循环。
                        let dropped = session.discardHistory(keepingRecent: 2)
                        if dropped > 0 { runtime.invalidateKV?() }
                    }
                } else {
                    foldReason = "periodic"
                    // 常规主动折叠：折叠掉的历史轮摘要行回注 earlier_context，
                    // 并保留最近 2 轮原文，避免折叠处上下文断裂。
                    let dropped = session.discardHistory(keepingRecent: 2)
                    if dropped > 0 { runtime.invalidateKV?() }
                    log("[kernel] CONSOLIDATE (每 \(consolidateEvery) 轮) "
                        + "dropped=\(dropped) 保留最近 2 轮 \(session.statsDescription())")
                    gate("consolidate", action: .continue,
                         value: "turn=\(session.currentTurn) dropped=\(dropped)",
                         limit: "every \(consolidateEvery) turns", detail: "周期性折叠")
                }
                // 边界通知：刷新 system 前缀（L0/L1 变更延迟到这里生效）+ 预热 KV。
                await hooks.didFold(session, reason: foldReason, tools: schemas())
                _ = transition("done")
            }

            // ---- THINK ----
            state = .think
            // 规划门：还没干过实际活、且还没有计划时，持续提醒先规划再动手。
            // 规划提示一段只注入一次：旧实现每个 THINK 轮都 `pending +=`
            // 一遍，而 pending 会写进 rec.prompt 永久留在历史里，越重试
            // 上下文越长（实测 3614→5689 字符）。意图空转期间也不注入，
            // 避免与「直接调用工具」的指令互相打架。
            // 多步任务同样需要「先建计划」的一次性提示：代建已降级为纠正
            // 预算耗尽后的最后兜底，不能再靠代建接管。意图空转（intentStall>0）
            // 时跳过，避免与「直接调工具」的强指令打架。
            if toolsEnabled && session.getPlan() == nil && !didWork
                && intentStall == 0 && !planGateHintInjected
                && !isSimpleInput(userInput)
                && !Self.looksLikeKnowledgeBaseQuestion(userInput) {
                // 知识库清单/大纲问句（「知识库里有什么」）由 rag_tools(op=status)
                // 一轮直答，决策门对 status/outline 结果已有放行逻辑；再催建计划
                // 会把直答推进多步模式——实测（2026-12-15）计划建好、第 4 轮折叠
                // 丢掉 status 数据后，模型挂着计划在文件系统里空转 5 轮。
                pending += planGateHint
                planGateHintInjected = true
                gate("plan", action: .nudge, value: "hint=1",
                     limit: "once per segment", detail: "多步任务先建计划再动手")
            }
            var userText = session.anchorPrompt(extra: pending,
                                                requestTurn: turnsUsed + 1)
            // 动态上下文只加在 user 消息尾部：system 与历史前缀保持不变，
            // 本地 KV cache 才能跨轮复用。
            // 动态上下文（命中技能/KB 说明）按「一次用户请求」
            // 冻结，同一段内逐轮注入只是把同一份 ~7.5k 字符重复写进历史，
            // 快速吃满 raw 窗口并触发提前折叠。只在首个 THINK 轮注入：后续轮
            // 模型在历史里能看到首轮那份；已注入的轮原样保留（KV 对齐铁律），
            // 由 beginUserRequest()/resetRuntimeState() 在新请求时重置。
            let dynamic = await dynamicContext()
            if !dynamic.isEmpty && !dynamicContextInjected {
                userText += "\n\n" + dynamic
                dynamicContextInjected = true
            }
            // KV 对齐铁律：写进 rec.prompt 的就是本轮实际发给模型的完整
            // user 文本，**事后不得裁剪、替换或压缩历史里的任何一轮**。
            // MLX 的 token 级前缀匹配 / 消息级 delta、GGUF 的 delta-append
            // 都依赖「Session 历史 == 缓存里的 token 序列」；一旦把训诫或
            // 被拒正文从历史里抹掉，下一轮渲染会在很早的位置分叉，而
            // Qwen3.5 的 MambaCache 不可裁剪，只能整段重建（7~20s/轮）。
            // 所以减少上下文膨胀只能靠「少注入新增量」：一次性提示、精简
            // 文案、以及第 1/2 项减少被拒轮数，绝不能改写已落盘的历史。
            let rec = session.startTurn(prompt: userText, images: attachImages)
            attachImages = nil
            turnsUsed += 1
            let sys = systemPrompt()
            let toolSchemas = schemas()   // 先记 tools 账，raw 硬顶才算得准
            // A：段内禁止滑窗。若把全部已完成轮发出去会越过 raw 硬顶，先一次性
            // 提前折叠（保留最近 2 轮 + 当前轮），把「每轮滑窗 → KV 反复全量
            // prefill」收敛成「每 N 轮一次可预期的重建」。
            if session.rawWouldExceedCeiling(systemTokens: TokenEstimator.estimate(sys)),
               lastEarlyFoldTurn != session.currentTurn {
                lastEarlyFoldTurn = session.currentTurn
                let dropped = session.discardHistory(keepingRecent: 3)
                if dropped > 0 {
                    runtime.invalidateKV?()
                    log("[kernel] 提前折叠（raw 窗口将越顶）dropped=\(dropped) "
                        + "保留最近 2 轮 \(session.statsDescription())")
                    await hooks.didFold(session, reason: "early-raw-ceiling",
                                        tools: toolSchemas)
                }
            }
            let messages = session.buildMessages(systemPrompt: sys, userText: userText)

            var respOptional: LLMResponse? = nil
            let llmStarted = Date()
            do {
                respOptional = try await ask(
                    messages, toolsEnabled: toolsEnabled,
                    options: LLMRequestOptions(
                        enableThinking: forceNoThinking ? false : nil))
            } catch {
                let msg = describe(error)
                AgentTrace.record(turn: turnsUsed, phase: "llm_error",
                                  durationSeconds: Date().timeIntervalSince(llmStarted),
                                  detail: msg)
                // 上下文超长：丢弃旧历史后重试同一轮，不生成摘要回注。
                // 只有「占用 >90%」的自动收缩才允许把旧摘要写回上下文。
                if isContextError(msg) && shrinkGuard < 3 {
                    shrinkGuard += 1
                    session.rollbackTurn()
                    runtime.invalidateKV?()
                    let dropped = session.resetForFreshContext()
                    log("[kernel] 上下文超长，丢弃 \(dropped) 轮旧历史后重试 (\(shrinkGuard))")
                    await hooks.didFold(session, reason: "context-limit", tools: schemas())
                    continue
                }
                log("[kernel] LLM error: \(msg)")
                hooks.failed(session, error: msg)
                exitReason = .error
                break
            }

            guard let resp = respOptional else {
                // 流式期间被取消：这一轮只有 user 没有 assistant，回退掉。
                // 服务端 MLX/GGUF 的取消 catch 已裁剪生成段或 invalidateKVCache，
                // 与此处 rollbackTurn 配套，前缀仍然对齐。
                session.rollbackTurn()
                // 200ms 看门狗因请求级 wall-clock 结束流时，必须归因预算而不是
                // 用户取消：下游文案与 trace 都不会把预算耗尽误报成手动取消。
                if noteBudgetStopIfNeeded("LLM 流式消费期间请求级预算命中") != nil {
                    exitReason = .budgetExceeded
                } else {
                    exitReason = .cancelled
                }
                break
            }
            let turnUsage = resp.usage
            ledger?.noteTurn(tokensIn: turnUsage["prompt_tokens"] ?? 0,
                             tokensOut: turnUsage["completion_tokens"] ?? 0)
            // Token 估算校准闭环：用真实 prompt_tokens / 本地估算得到比值，
            // EWMA 更新预算系数。此前校准值只写 trace、从不参与判定，
            // 估算偏低时真实占用会悄悄越界（小模型分词差异尤其明显）。
            if let promptTokens = turnUsage["prompt_tokens"], promptTokens > 0 {
                let est = Self.estimatePromptTokens(messages: messages,
                                                    toolSchemas: toolSchemas)
                if est > 0 {
                    budget.observeTokenRatio(Double(promptTokens) / Double(est))
                }
            }
            AgentTrace.record(turn: turnsUsed, phase: "turn",
                              durationSeconds: Date().timeIntervalSince(llmStarted),
                              stopReason: resp.finishReason?.rawValue,
                              detail: "calls=\(resp.toolCalls.count)")
            if config.contextTokenizerCalibration {
                // 旁路校准：只写 trace，不参与 ContextBudget 判定（KV 保护）。
                let heuristic = TokenEstimator.estimate(resp.content)
                let calibrated = TokenEstimator.wordAwareEstimate(resp.content)
                AgentTrace.record(turn: turnsUsed, phase: "token_calibration",
                                  detail: "heuristic=\(heuristic) word_aware=\(calibrated)")
            }

            if !resp.hasCalls {
                // 空回复/截断必须先于一切进度门处理：连正文都没有的轮次
                // 根本谈不上「没写计划」「步骤未完成」，旧顺序让空正文先被
                // planFinish 门白耗 3 次重答，才轮到真正的对症重试。
                let event = noToolEvent(resp)
                // 核验轮自己没吐出可见内容时，绝不启动「空正文 3 次重试」链：
                // 候选答复已经在手，重试只会把「没结果」放大成整轮失败。
                if event == "retry" && reviewRounds > 0 {
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    finalText = reviewCandidate
                    finalTurnNoTool = true
                    exitReason = .done
                    log("[kernel] 成果核验轮无可见输出，收下上一轮候选")
                    break
                }
                if event == "retry" {
                    // 提交本轮（可能为空回复）：回滚会让下一轮消息前缀与
                    // KV cache 错位（unexpected-assistant 全量重建）。空回复
                    // 提交后 turnMessages 只含 user 消息，与 cache 追加对齐。
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    if resp.content
                        .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        // 只有思考没有正文：关闭 thinking 重试，否则同样的
                        // 长思考会原样再来一遍（3 次全空后只能空手退出）。
                        forceNoThinking = true
                    }
                    pending = resp.truncated
                        ? "[ERROR] 上一轮的工具调用被截断：参数还没输出完生成就结束了，工具没有执行。请重新生成，并把较大的写入内容拆成多次较小的工具调用，不要把长文件塞进一次调用。"
                        : """
                        [ERROR] 上一轮回复为空或流被截断（很可能只有思考、没有正文）。请直接输出 <summary>…</summary> 和简短正文作答，不要长篇思考、不要重复分析过程；如需操作必须显式调用工具。系统已在本轮关闭思考模式。
                        """
                    continue
                }
                if event == "reask" {
                    reaskGuard += 1
                    if reaskGuard <= 1 {
                        // 同反思门：提交本轮，保持 KV 前缀与历史一致。
                        session.finishTurn(rec, assistantText: resp.content,
                                           summary: l2Summary(resp.content),
                                           rawContent: resp.rawContent)
                        pending = """
                        [System] 检测到你上轮主要内容是大段代码却未调用工具。若这些代码需要执行/写入/分析，请显式调用 code_run / file_tools(op=\"write\") / file_tools(op=\"patch\")；若只是展示给用户的示例，请在回复中补充自然语言说明。
                        """
                        continue
                    }
                    // 第二次不再纠缠：把这轮的正文当作最终答复收下。
                    finalText = resp.content
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    exitReason = .done
                    break
                }
                // 重试耗尽仍无可见正文：不再把空串交给上层兜底，而是把失败
                // 原因、已有工具结果与计划状态一次讲清楚（知道怎么失败，
                // 而不是让计划静默卡死或"假装完成"）。
                let visibleNow = stripSummaryTags(resp.content)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if visibleNow.isEmpty && event != "intent" {
                    markPlanBlocked(reason: "生成连续为空/被截断，未能推进")
                    finalText = "（模型连续 \(maxEmptyRetry) 轮未输出可见正文——"
                        + "通常只有思考且被截断、或思考后未给出正文。本轮已停止，"
                        + "系统已自动关闭思考模式重试仍未解决。"
                        + summarizeToolResults()
                        + "\n建议：换用工具调用能力更强的模型，或把任务拆成单步指令后重试。）"
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    exitReason = .done
                    log("[kernel] 空正文重试耗尽：已标记计划受阻并交付失败说明")
                    break
                }

                // 反思门：模型想收尾，但计划里还有未完成步骤 —— 不能就这么放它走。
                // （含「复述一句用户请求就 EOS」的过短回复：isMultistep 现已
                // 识别「获取/查询/搜索」类任务，统一走本门的 3 次推进预算。）
                let openSteps = session.planOpenSteps()

                // 计划状态被 update_plan 全部标成 done/skipped，但本段从未调用
                // 任何实际工具：这不是完成，而是绕过执行。必须逼它先拿到真实
                // 工具结果；提醒预算耗尽后，结尾会把虚假 done 降级为 skipped。
                let planClosedWithoutWork = toolsEnabled && !didWork
                    && isMultistep(userInput)
                    && session.getPlan() != nil && openSteps.isEmpty
                if planClosedWithoutWork, finishNudge < finishNudgePlanMax {
                    finishNudge += 1
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    pending = """
                    [System] 计划里的步骤已经被 update_plan 标成完成/跳过，但本段从未调用任何实际工具——update_plan 只改计划状态，不能替代文件读取 / 检索 / 执行，也不能用 create 时直接写 status="done" 绕过执行。
                    若任务需要外部或文件信息，现在必须发出一个真实工具调用（如 web_search / web_scan / rag_tools(op="search") / file_tools / shell_run），拿到结果后再收尾。
                    若确实完全不需要工具，请在正文中说明依据；内核还会再提醒 \(finishNudgePlanMax - finishNudge) 次。
                    """
                    log("[kernel] 计划已闭合但零实际工具调用，提醒 \(finishNudge)/\(finishNudgePlanMax)")
                    gate("plan", action: .nudge,
                         value: "\(finishNudge)/\(finishNudgePlanMax)",
                         limit: "\(finishNudgePlanMax) nudges",
                         detail: "计划闭合但零实际工具调用")
                    continue
                }

                // 「我要先创建计划 / 现在开始执行第一步」这类纯意图声明：
                // 既没有工具调用也没有任何实质结果，绝不能当最终答复收下。
                // 旧路径会由 noToolEvent 判 done → reason=done、plan 仍为空
                // 又不触发自动续跑，用户反复点「继续」只得到同样的自我复述
                // （2026-11-08 cnn.com 事故）。这里给一条真正走得通的路：
                // 跳过计划门、直接点名真实工具、只要求输出工具调用。
                // resume（自动续跑）段同样保留意图检测：旧实现用 !resume
                // 把所有门控一并关掉，续跑段第一句元陈述就被当最终答复。
                // 可见正文里的元陈述（event=done）也归入同一门；长期记忆兜底
                // 同样依据这个判定，web_scan 兜底仍只在正文为空的 event=intent
                // 时触发（避免改变既有 cnn.com 事故的收敛行为）。
                // 寒暄/能力问询已有实质正文时直接放行：这类回答会自然列举工具名
                // 和动作词（「使用 web_search 和 web_scan 获取实时信息」），正是
                // looksLikeIntentOnly 的误判来源。仍需工具的场景（知识库/记忆/
                // 技能/URL/本地文件问询、只有 summary 或锚点复述）不豁免。
                let visibleAnswer = stripSummaryTags(resp.content)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let simpleChatWithAnswer = event != "intent"
                    && !visibleAnswer.isEmpty
                    && !Self.looksLikeIntentOnly(visibleAnswer)
                    && SkillManager.isTrivialRequest(userInput)
                    && !Self.looksLikeKnowledgeBaseQuestion(userInput)
                    && !Self.looksLikeMemoryQuestion(userInput)
                    && !Self.looksLikeSkillQuestion(userInput)
                    && Self.firstWebURL(in: userInput) == nil
                    && Self.firstLocalPath(in: userInput) == nil
                let intentOnly = !simpleChatWithAnswer
                    && (event == "intent"
                        || (!didWork && Self.looksLikeIntentOnly(resp.content)))
                if toolsEnabled, intentOnly {
                    intentStall += 1
                    // 只有思考没有正文的意图空转（实测 MiniCPM5：工具结果后的
                    // 收尾轮在 <think> 里把答案想完就 EOS，正文为空），下一轮必须
                    // 关闭 thinking，否则同样的长思考原样再来一遍形成 3 次空转。
                    // 与 retry 路径（726 行）的 forceNoThinking 处理保持一致。
                    if resp.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        forceNoThinking = true
                    }
                    // 空转场景也要保证计划面板有内容：多步任务模型零工具调用、
                    // 只描述计划，面板会一直空着，用户只看到「直接失败」。这里
                    // 补建最小计划（不拦截执行），让卡点可见、可恢复。
                    if session.getPlan() == nil, isMultistep(userInput) {
                        let plan = Plan(goal: String(userInput.prefix(80)), steps: [
                            PlanStep(id: "1",
                                     title: "立即调用工具获取真实数据（如 web_scan / rag_tools(op=\"search\")）",
                                     status: "doing"),
                            PlanStep(id: "2", title: "基于工具结果整理并给出最终答复",
                                     status: "pending"),
                        ])
                        session.setPlan(plan)
                        do {
                            try PlanStore.save(plan, config: config)
                        } catch {
                            AgentLog.warning("[kernel] 计划落盘失败: \(error.localizedDescription)")
                        }
                        callbacks.onPlanUpdated(plan)
                        log("[kernel] 意图空转场景内核补建最小计划（不拦截工具执行）")
                        gate("intent_stall", action: .nudge,
                             value: "\(intentStall)/\(maxIntentStall)",
                             limit: "\(maxIntentStall) nudges",
                             detail: "内核补建最小计划")
                    }
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    if intentStall <= maxIntentStall {
                        let names = toolSchemas.compactMap {
                            $0["function"]?["name"]?.stringValue
                        }
                        let toolList = names.isEmpty
                            ? "web_scan / shell_run / file_tools(op=\"read\") / code_run"
                            : names.joined(separator: " / ")
                        // 用户明确给了网址时，给出可直接照抄的调用参数：小模型
                        // 看到精确示例比抽象指令更容易真的发出 tool_call。
                        let urlExample = Self.firstWebURL(in: userInput).map { url in
                            "\n可直接照抄这一条（不要改写 URL）："
                                + "web_scan({\"url\": \"\(url)\"})。"
                        } ?? ""
                        // 问「知识库里有什么」时同样给出可照抄的调用：
                        // 实测 4B 模型会连轮只输出 <summary> 而不发 tool_call。
                        let kbExample = Self.looksLikeKnowledgeBaseQuestion(userInput)
                            ? "\n可直接照抄：rag_tools({\"op\": \"status\"})；"
                                + "查内容用 rag_tools({\"op\": \"search\", "
                                + "\"query\": \"\(Self.jsonExampleString(userInput))\"})。"
                            : ""
                        // 问技能库时给混合检索示例；问本地文件时给读取示例。
                        let skillExample = Self.looksLikeSkillQuestion(userInput)
                            ? "\n可直接照抄：skill_tools({\"op\": \"search\", "
                                + "\"query\": \"\(Self.jsonExampleString(userInput))\"})。"
                            : ""
                        let fileExample = Self.firstLocalPath(in: userInput).map { path in
                            "\n可直接照抄：file_tools({\"op\": \"read\", "
                                + "\"path\": \"\(Self.jsonExampleString(path))\"})。"
                        } ?? ""
                        // 问「你还记得…」时同样给出可照抄的调用：小模型会反复
                        // 说「需要调用 long_memory」但不知道复合工具的 op 参数。
                        let memoryExample = Self.looksLikeMemoryQuestion(userInput)
                            ? "\n可直接照抄这一条：long_memory({\"op\": \"search\", "
                                + "\"query\": \"\(Self.jsonExampleString(userInput))\"})。"
                            : ""
                        // 已有 RAG 成功结果时，把「立即调用工具/检索」前置步骤标 done，
                        // 否则模型一直看着 ▶ doing 的「先取数据」，反复声称拿到了数据却不作答。
                        if didWork, hasToolSuccess, hasSuccessfulRagResult() {
                            completeStalledRagPlan()
                        }
                        pending = """
                        [System] 上一条回复只是描述了你打算做什么，没有发出任何工具调用，任务没有任何进展。
                        历史里此前「我要创建计划」「现在开始执行第一步」之类的文字都是无效回复，不要复述它们。
                        注意：<summary>…</summary> 只是内部摘要，既不是给用户的答复，也不能代替工具调用。
                        本轮**禁止输出 `<summary>` 标签**，也不要输出任何正文。
                        现在**跳过 update_plan**，不要再创建计划、不要复述任务、不要输出「我需要」「让我」「现在开始」这类文字。
                        \(hasSuccessfulRagResult() ? "[System] 知识库检索已完成，前置数据已就绪：现在直接基于上方 RAG 结果给出最终答复，不要再调用任何工具。" : "直接发出一个真实工具调用去获取所需信息，然后基于工具返回结果作答。")\(urlExample)\(kbExample)\(skillExample)\(fileExample)\(memoryExample)
                        可用工具：\(toolList)。
                        本轮只输出工具调用本身，不要输出其它解释文字。
                        """
                        log("[kernel] 意图空转 \(intentStall)/\(maxIntentStall)："
                            + "跳过计划门，强制直接调用工具")
                        gate("intent_stall", action: .nudge,
                             value: "\(intentStall)/\(maxIntentStall)",
                             limit: "\(maxIntentStall) nudges",
                             detail: "跳过计划门，强制直接调用工具")
                        continue
                    }
                    // 三次强制之后模型仍不发工具调用，而用户在问「知识库里有什么」：
                    // 内核代发一次 rag_tools(op="status")，把真实统计交给模型总结。
                    // 弱模型常把锚点提示里的 <PLAN> 整段复述成答复而非发 tool_call，
                    // 兜底保证用户拿到真实数据且不会看到内部协议。
                    let isDocContentQuestion = Self.looksLikeDocumentContentQuestion(userInput)
                        && hasSuccessfulRagResult()
                    if !didFallbackKBStatus, intentOnly,
                       Self.looksLikeKnowledgeBaseQuestion(userInput) || isDocContentQuestion {
                        didFallbackKBStatus = true
                        // 清单问句→status；"X 主要讲什么"→outline/search（用用户原话检索）。
                        let fallbackArgs: [String: JSONValue] = isDocContentQuestion
                            ? ["op": .string("search"), "query": .string(userInput)]
                            : ["op": .string("status")]
                        let call = ToolCall(id: "", name: "rag_tools",
                                            arguments: fallbackArgs)
                        var stats: [ToolResult] = []
                        do {
                            stats = try await runtime.execute([call])
                        } catch {
                            log("[kernel] 知识库状态兜底查询失败：\(describe(error))")
                        }
                        noteFallbackTool("rag_tools", stats.first)
                        if let first = stats.first, first.success {
                            didWork = true
                            fallbackToolText = first.output
                            let head = String(first.output.prefix(8_000))
                            let opLabel = isDocContentQuestion ? "op=search" : "op=status"
                            let answerHint = isDocContentQuestion
                                ? "基于检索到的内容总结该书讲了什么" : "文档数、切片数、检索策略等"
                            pending = """
                            [System] 内核已代你执行 rag_tools \(opLabel)，结果如下。
                            **不要再调用任何工具，也不要复述 <PLAN> / <WORKING MEMORY> 等
                            内部提示，也不要只输出 <summary> 元标签**：直接基于下面的
                            真实结果用中文回答用户问题（\(answerHint)），
                            没有数据就明确说明，不要编造。

                            \(ToolDataBoundary.notice)

                            \(ToolDataBoundary.wrap(name: "rag_tools", content: head))
                            """
                            log("[kernel] 意图空转耗尽：内核代发 rag_tools(status)"
                                + "（\(first.output.count) 字符）")
                            gate("intent_stall", action: .continue,
                                 value: "\(intentStall)/\(maxIntentStall)",
                                 limit: "\(maxIntentStall) nudges",
                                 detail: "内核代发 rag_tools(status)")
                            continue
                        }
                    }
                    // 三次强制之后模型仍不发工具调用，而用户在问长期记忆：
                    // 内核代发一次 long_memory(op="search")，把真实记忆交给
                    // 模型总结（只读操作；结果只进下一轮 user 提示，不伪造
                    // tool_calls 写入 Session）。
                    if !didFallbackMemorySearch, intentOnly,
                       Self.looksLikeMemoryQuestion(userInput) {
                        didFallbackMemorySearch = true
                        let call = ToolCall(id: "", name: "long_memory",
                                            arguments: ["op": .string("search"),
                                                        "query": .string(userInput)])
                        var recalled: [ToolResult] = []
                        do {
                            recalled = try await runtime.execute([call])
                        } catch {
                            log("[kernel] 长期记忆兜底检索失败：\(describe(error))")
                        }
                        noteFallbackTool("long_memory", recalled.first)
                        if let first = recalled.first, first.success {
                            didWork = true
                            fallbackToolText = first.output
                            let head = String(first.output.prefix(8_000))
                            pending = """
                            [System] 内核已代你执行 long_memory(op="search")，结果如下。
                            **不要再调用任何工具，也不要只输出 <summary> 元标签**：
                            直接基于下面的长期记忆结果用中文回答；没有命中就明确说
                            「没有找到相关记忆」，不要编造。

                            \(ToolDataBoundary.notice)

                            \(ToolDataBoundary.wrap(name: "long_memory", content: head))
                            """
                            log("[kernel] 意图空转耗尽：内核代发 long_memory 检索"
                                + "（\(first.output.count) 字符）")
                            gate("intent_stall", action: .continue,
                                 value: "\(intentStall)/\(maxIntentStall)",
                                 limit: "\(maxIntentStall) nudges",
                                 detail: "内核代发 long_memory 检索")
                            continue
                        }
                    }
                    // 三次强制之后模型仍不发工具调用，而用户明确给了网址：
                    // 内核代发一次 web_scan，把真实数据交给模型总结。工具结果
                    // 只进下一轮 user 提示，不伪造 tool_calls 写进 Session，
                    // 因此「Session 历史 == KV 缓存 token 序列」不被破坏。
                    if !didFallbackFetch, event == "intent",
                       let url = Self.firstWebURL(in: userInput) {
                        didFallbackFetch = true
                        let call = ToolCall(id: "", name: "web_scan",
                                            arguments: ["url": .string(url)])
                        var fetched: [ToolResult] = []
                        do {
                            fetched = try await runtime.execute([call])
                        } catch {
                            log("[kernel] 兜底抓取失败：\(describe(error))")
                        }
                        noteFallbackTool("web_scan", fetched.first)
                        if let first = fetched.first, first.success,
                           !first.output.isEmpty {
                            fallbackToolText = first.output
                            didWork = true
                            let head = String(first.output.prefix(8_000))
                            pending = """
                            [System] 内核已代你执行 web_scan 取得真实数据（见下方）。
                            **不要再调用任何工具，也不要只输出 <summary> 元标签**：
                            直接基于下面的真实内容，用中文写一份分点的最新新闻总结作为最终答复。
                            只写真实出现的内容，不要编造标题或数字。

                            \(ToolDataBoundary.notice)

                            \(ToolDataBoundary.wrap(name: "web_scan", content: head))
                            """
                            log("[kernel] 意图空转耗尽：内核代发 web_scan 兜底抓取"
                                + "（\(first.output.count) 字符）")
                            gate("intent_stall", action: .continue,
                                 value: "\(intentStall)/\(maxIntentStall)",
                                 limit: "\(maxIntentStall) nudges",
                                 detail: "内核代发 web_scan 兜底抓取")
                            continue
                        }
                    }
                    // 三次强制之后模型仍不发调用，且任务不是给网址 / 本地文件 /
                    // 知识库 / 技能 / 长期记忆：代发一次 web_search，把真实搜索结果
                    // 交给模型收尾。搜索类任务不再因小模型只会描述计划而空转失败。
                    // 文档内容问句（"X 主要讲什么"）即使不含"知识库"字样，只要历史里
                    // 已有 RAG 命中，就属于知识库问答，绝不能代发 web_search 跑偏。
                    let shouldNotWebSearch = Self.looksLikeKnowledgeBaseQuestion(userInput)
                        || (Self.looksLikeDocumentContentQuestion(userInput)
                            && hasSuccessfulRagResult())
                    if !didFallbackSearch, !resume, intentOnly,
                       Self.firstWebURL(in: userInput) == nil,
                       Self.firstLocalPath(in: userInput) == nil,
                       !shouldNotWebSearch,
                       !Self.looksLikeSkillQuestion(userInput),
                       !Self.looksLikeMemoryQuestion(userInput) {
                        didFallbackSearch = true
                        let call = ToolCall(
                            id: "", name: "web_search",
                            arguments: ["query": .string(userInput),
                                        "count": .int(8)])
                        var searched: [ToolResult] = []
                        do {
                            searched = try await runtime.execute([call])
                        } catch {
                            log("[kernel] 兜底搜索失败：\(describe(error))")
                        }
                        noteFallbackTool("web_search", searched.first)
                        if let first = searched.first, first.success,
                           !first.output.isEmpty {
                            fallbackToolText = first.output
                            didWork = true
                            let head = String(first.output.prefix(8_000))
                            pending = """
                            [System] 内核已代你执行 web_search，搜索结果如下。
                            **不要再调用任何工具，也不要只输出 <summary> 元标签**：
                            直接基于下面的搜索结果用中文回答；需要正文时从结果中取真实 URL 再 web_scan。
                            没有命中就明确说「没有找到相关信息」，不要编造。

                            \(ToolDataBoundary.notice)

                            \(ToolDataBoundary.wrap(name: "web_search", content: head))
                            """
                            log("[kernel] 意图空转耗尽：内核代发 web_search"
                                + "（\(first.output.count) 字符）")
                            gate("intent_stall", action: .continue,
                                 value: "\(intentStall)/\(maxIntentStall)",
                                 limit: "\(maxIntentStall) nudges",
                                 detail: "内核代发 web_search")
                            continue
                        }
                    }
                    finalText = "（模型连续 \(maxIntentStall + 1) 轮只描述了计划、"
                        + "没有发出任何工具调用，任务未能执行。请换用工具调用能力更强的模型，"
                        + "或把请求写成明确的单步指令后重试。）"
                    if !fallbackToolText.isEmpty {
                        finalText += "\n\n内核已代抓取的页面内容（供参考）：\n"
                            + String(fallbackToolText.prefix(2_000))
                    }
                    exitReason = .done
                    log("[kernel] 意图空转已达上限，返回明确失败说明而不是元陈述")
                    gate("intent_stall", action: .exit,
                         value: "\(intentStall)/\(maxIntentStall)",
                         limit: "\(maxIntentStall) nudges",
                         detail: "达到上限，返回明确失败说明")
                    break
                }

                // 任务尚未起步，且模型是在向用户追问必要信息 → 收下提问。
                if session.getPlan() == nil && !didWork && looksLikeAskingUser(resp.content) {
                    finalText = resp.content
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    // 追问收尾也是一次任务结束：磁盘上的旧计划必须一起清掉，
                    // 否则下一轮 Agent 从 PlanStore 恢复，用户回答后第一刀
                    // update_plan(patch) 撞上上个任务的计划（实测 2026-12-18
                    // 日志：追问书名后回答「病毒星球」，patch 报 no step matched）。
                    PlanStore.clear(config)
                    // 跨任务隔离规则已恒定放在 system 前缀（见 CROSS_TASK_BOUNDARY_RULE），
                    // 不再往 extraDigest 写 [边界] 行（会改写消息索引 1、击穿历史 KV）。
                    log("[kernel] 任务未起步且模型在向用户追问必要信息 → 收下提问，"
                        + "已清旧计划并交下一轮按回答重新规划")
                    exitReason = .done
                    break
                }

                // 多步任务却连一次工具都没执行就想收尾：不放行。这里不再用
                // looksLikeResult 豁免——v1.2.27 放行后用户实测出现「模型一句
                // 『已完成：xxx』根本没调工具就被当最终答复」，2 步任务的计划
                // 面板是空的、任务也没执行。没有 didWork 的「结果」只能是
                // 幻觉或对任务的复述；有 didWork 的纯文字收尾走
                // turnedTextAnswer 分支，不受此门影响。
                if session.getPlan() == nil
                    && (isMultistep(userInput))
                    && !didWork
                    && planFinishNudge < finishNudgePlanMax
                    && !resume {
                    planFinishNudge += 1
                    // 提交（而不是回滚）本轮：本地 LLM 的 KV cache 已包含这轮
                    // 生成内容，回滚会让 Session 历史与 cache 前缀错位，下一轮
                    // 只能全量 prefill（每轮卡顿的根因之一）。提交后提示作为
                    // 新一轮 pending，模型仍能在历史里看到自己被拒的回复。
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    pending = planFinishHint
                    log("[kernel] 反思门：多步任务未写计划也未动手，强制要求先 create 并开工")
                    gate("reflection", action: .nudge,
                         value: "\(planFinishNudge)/\(finishNudgePlanMax)",
                         limit: "\(finishNudgePlanMax) nudges",
                         detail: "多步任务未写计划也未动手")
                    continue
                }

                let nudgeBudget: Int
                if failedTotal > 0 {
                    nudgeBudget = finishNudgeFailMax
                } else if !didWork {
                    nudgeBudget = finishNudgePlanMax
                } else {
                    nudgeBudget = finishNudgeMax
                }
                // 已完成实质工作、且本轮是「纯文字回答」（无工具调用）时，不再逼模型
                // 调工具——说明 / 总结 / 能力边界这类文字步骤本就不需要工具。否则会陷入
                // 「步骤 X 已完成，无需调用工具」与「你必须调用工具」的死循环，并可能把
                // 这句元陈述当成最终答复返回。直接放行到无工具即结束分支收下答案。
                let turnedTextAnswer = resp.toolCalls.isEmpty && didWork
                // 技能执行协议监督：技能计划由内核按 SKILL.md 步骤生成，
                // 模型不能只复述文档或给出「建议开始」就收尾。最多提醒 2 次。
                if let skillPlan = session.getPlan(),
                   SkillExecutionProtocol.isSkillExecutionPlan(skillPlan),
                   !skillPlan.isComplete,
                   resp.toolCalls.isEmpty,
                   skillSupervisionCount < 2 {
                    skillSupervisionCount += 1
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    pending = SkillExecutionProtocol.supervisionHint(
                        plan: skillPlan, remaining: 3 - skillSupervisionCount)
                    log("[kernel] 技能执行监督 \(skillSupervisionCount)/2：要求按步骤推进")
                    gate("skill_supervision", action: .nudge,
                         value: "\(skillSupervisionCount)/2",
                         limit: "2 nudges",
                         detail: "技能计划未闭合，阻止只总结不执行")
                    continue
                }
                if !openSteps.isEmpty && finishNudge < nudgeBudget && !turnedTextAnswer {
                    finishNudge += 1
                    let todo = openSteps.prefix(5)
                        .map { "\($0.id).\($0.title)" }.joined(separator: "; ")
                    // 同上：提交本轮保持 KV cache 与 Session 历史前缀一致。
                    session.finishTurn(rec, assistantText: resp.content,
                                       summary: l2Summary(resp.content),
                                       rawContent: resp.rawContent)
                    if failedTotal > 0, let failure = lastFail {
                        // 失败感知的提醒：把最近一次失败摆到模型眼前，并要求
                        //「依据失败信息自动解决」而不是停下来等用户发话。
                        let tried = triedApproaches()
                        let triedText = tried.isEmpty
                            ? ""
                            : "\n已试过且失败的方案（不要再走）：\(tried)。"
                        pending = """
                        [System] 计划中还有 \(openSteps.count) 个未完成步骤：\(todo)。此前有工具调用失败（共 \(failedTotal) 次，最近：\(failure.name) → \(String(failure.error.prefix(200)))。\(triedText)
                        这是第 \(finishNudge) 次提醒。禁止停下来、禁止问用户「是否继续」、禁止只输出文字总结——你必须**调用工具**往下推进：
                        1) 读完整错误，判定属于参数错误 / 路径不存在 / 权限 / 依赖缺失 / 语法错误 / 网络不可达 中的哪一类；
                        2) 针对该原因换一种**没试过**的方法（换工具、换参数、或用 code_run 写最小诊断脚本先验证假设）；
                        3) 至少尝试 3 种不同方法都确认不可行，才把该步标记 blocked 并在 note 写明原因，然后继续后续步骤。
                        现在就调用工具。
                        """
                    } else if !didWork {
                        let nowStep = openSteps.first(where: { $0.status == "doing" })
                            ?? openSteps[0]
                        let phrase = resume ? "在本段没有调用任何工具" : "还没有调用**实际工具**去推进"
                        pending = """
                        [System] 计划已建立，但你还\(phrase)当前步骤——只调 `update_plan` 不算推进，它只更新计划状态、不能替代真实的文件读取 / 检索 / 执行。这是第 \(finishNudge) 次提醒。
                        现在立即开始执行当前步骤（Now）：\(nowStep.id). \(nowStep.title)。
                        要求：下一轮必须包含**实际工具调用**（读文件 / 执行命令 / 检索 / 写代码等），不要只描述你打算做什么，不要停下来问用户是否开始或是否继续。
                        """
                    } else {
                        pending = """
                        [System] 计划中还有 \(openSteps.count) 个未完成步骤：\(todo)。请继续执行下一步（调用相应工具）。注意：若某步的工作**实际已经完成**只是忘了更新状态，用 update_plan(op="patch", step_id=..., status="done", note="结论") 收尾即可，不要为响应提醒而重复已完成的工作；若某步确实无法完成，把它标为 blocked/skipped 并写明原因。
                        """
                    }
                    log("[kernel] 反思门：还有 \(openSteps.count) 步未完成，提醒继续")
                    gate("reflection", action: .nudge,
                         value: "\(finishNudge)/\(nudgeBudget) open=\(openSteps.count)",
                         limit: "\(nudgeBudget) nudges",
                         detail: "计划步骤未完成")
                    continue
                }
                // ---- 确定性验收门（收尾前，先于决策门）----
                // 只在调用方显式给了验收断言时生效（默认 nil = 零行为变化）。
                // 判定完全确定性（复用 RSI 的 ProbeCheck 断言 DSL，不调 LLM）：
                // 模型一句「已完成」骗不过「文件到底存不存在」。未通过时把失败
                // 断言原样回灌并要求真正修复，次数有界，耗尽后照常收尾。
                if toolsEnabled, let spec = acceptanceSpec,
                   acceptanceNudges < config.kernelAcceptanceMaxNudges {
                    let verdict = AcceptanceEvaluator.evaluate(
                        spec: spec,
                        request: acceptanceRequest(candidate: resp.content,
                                                   userInput: userInput),
                        workspace: config.workspace)
                    if !verdict.passed {
                        acceptanceNudges += 1
                        // 同反思门：提交本轮保持 KV cache 与 Session 历史前缀一致。
                        session.finishTurn(rec, assistantText: resp.content,
                                           summary: l2Summary(resp.content),
                                           rawContent: resp.rawContent)
                        pending = Self.acceptanceHint(
                            verdict: verdict, round: acceptanceNudges,
                            max: config.kernelAcceptanceMaxNudges)
                        log("[kernel] 验收门：\(verdict.failures.count)/\(verdict.checked) "
                            + "条断言未通过，打回 "
                            + "\(acceptanceNudges)/\(config.kernelAcceptanceMaxNudges)")
                        gate("acceptance", action: .nudge,
                             value: "\(acceptanceNudges)/\(config.kernelAcceptanceMaxNudges)",
                             limit: "\(config.kernelAcceptanceMaxNudges) nudges",
                             detail: verdict.failures.prefix(3)
                                 .joined(separator: "; "))
                        continue
                    }
                    gate("acceptance", action: .continue,
                         value: "passed=true",
                         limit: "\(config.kernelAcceptanceMaxNudges) nudges",
                         detail: "验收通过，放行收尾")
                }
                // ---- 内核决策门（complete）：收尾拦截 ----
                // 模拟实验显示决策模型对「已收集信息是否足以完整回答」判定
                // 6/6 全对：模型认为可以收尾时再问一次决策模型，不足则打回
                // 继续调用工具补齐。判定失败/超时返回 nil → 静默放行；
                // 成果核验轮（reviewRounds > 0）与预算耗尽后不再拦截。
                // 注意：不要求 openSteps.isEmpty——内核会为任何工具任务代建
                // 最小计划，模型收尾时常未 patch 状态，若要求计划闭合此门
                // 几乎永不触发；开放步骤的「继续执行」提醒由反思门负责，
                // 纯文字收尾（turnedTextAnswer）的质量由本门把关。
                if toolsEnabled, didWork, hasToolSuccess,
                   !decisionPrechecked,
                   reviewRounds == 0,
                   !isCompleteGateExempt(task: userInput,
                                         draft: stripSummaryTags(resp.content)),
                   (decisionFinishBlocks == 0 || hasNewInformationSinceFinishBlock()),
                   let judge = decisionJudge,
                   decisionFinishBlocks < config.kernelDecisionGateMaxFinishBlocks {
                    let sufficient = await judge.informationSufficient(
                        task: userInput,
                        evidence: decisionEvidence(),
                        draft: stripSummaryTags(resp.content))
                    if sufficient == false {
                        decisionFinishBlocks += 1
                        snapshotFinishBlockBaseline()
                        // 提交本轮保持 KV cache 与 Session 历史前缀一致（与
                        // 反思门同款），拦截提示作为下一轮 pending 注入。
                        session.finishTurn(rec, assistantText: resp.content,
                                           summary: l2Summary(resp.content),
                                           rawContent: resp.rawContent)
                        let draft = stripSummaryTags(resp.content)
                        let reason = finishBlockReason(task: userInput, draft: draft)
                        pending = finishBlockHint(
                            reason: reason,
                            block: decisionFinishBlocks,
                            max: config.kernelDecisionGateMaxFinishBlocks)
                        log("[kernel] 决策门：拦截收尾 "
                            + "\(decisionFinishBlocks)/\(config.kernelDecisionGateMaxFinishBlocks)（信息不足）")
                        gate("decision_finish", action: .nudge,
                             value: "\(decisionFinishBlocks)/\(config.kernelDecisionGateMaxFinishBlocks)",
                             limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks",
                             detail: "信息不足，拦截收尾")
                        continue
                    }
                    if sufficient == true {
                        log("[kernel] 决策门：信息足够，放行收尾")
                        gate("decision_finish", action: .continue,
                             value: "sufficient=true",
                             limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks")
                    }
                }

                // 成果核验反思：以从业 10 年的资深专家身份审视最终结果，质量
                // 不达标最多打回 2 次完善。只在「多步任务 + 有实质工作」时开启
                // ——单步工具操作、简单问答不核验，避免每次收尾白多一轮。
                if toolsEnabled && didWork && hasToolSuccess
                    && isMultistep(userInput) {
                    if reviewRounds == 0 {
                        // 第一轮核验：把当前答复记为候选，注入专家核验提示。
                        // 若模型只输出「任务已完成、我已经输出了…」这类元陈述，
                        // 绝不能记成候选（否则 pass 轮会把它当最终答复交付，
                        // 而真正的历史答复已被 onContentReset 清掉）。
                        let deliverable = resolvedDeliverable(from: resp.content)
                        if let deliverable {
                            reviewCandidate = deliverable
                            reviewRounds = 1
                            session.finishTurn(rec, assistantText: resp.content,
                                               summary: l2Summary(resp.content),
                                               rawContent: resp.rawContent)
                            pending = Self.expertReviewHint(round: 1, max: reviewMax)
                            log("[kernel] 成果核验反思 1/\(reviewMax)：专家视角审视结果")
                            gate("outcome_review", action: .nudge,
                                 value: "1/\(reviewMax)", limit: "\(reviewMax) rounds",
                                 detail: "专家视角审视结果")
                            continue
                        }
                        // 既没有实质正文、历史里也找不到：要求模型直接重述完整结果。
                        session.finishTurn(rec, assistantText: resp.content,
                                           summary: l2Summary(resp.content),
                                           rawContent: resp.rawContent)
                        pending = """
                        [System] 你上一条只是确认「已完成」或复述系统提示，没有给出任何可交付的结果正文。
                        请直接在对话里完整输出本任务的最终结果（例如全部标题与链接、完整结论），
                        不要只说「已经输出过」或「任务已完成」，也不要写进 <summary> 标签。
                        """
                        log("[kernel] 成果核验：无实质候选，要求模型重述完整结果")
                        gate("outcome_review", action: .nudge, value: "empty-candidate",
                             limit: "\(reviewMax) rounds", detail: "要求重述完整结果")
                        continue
                    }
                    if Self.isReviewPass(resp.content)
                        || Self.isReviewMetaOnly(resp.content) {
                        // pass 或只吐 `<review>fix</review>` 这类元标记：绝不
                        // 能把元标记当最终答复（2026-11-09 cnn.com 实测把整份
                        // 新闻总结覆盖成一句 fix），收下候选。
                        finalText = resolvedDeliverable(from: reviewCandidate)
                            ?? resp.content
                        if !Self.isReviewPass(resp.content) {
                            log("[kernel] 成果核验：模型只输出元标记，收下候选")
                        }
                        gate("outcome_review", action: .continue,
                             value: "\(reviewRounds)/\(reviewMax)",
                             limit: "\(reviewMax) rounds",
                             detail: Self.isReviewPass(resp.content)
                                 ? "核验通过，收下候选" : "仅元标记，收下候选")
                    } else if Self.isNoImprovement(reviewCandidate, resp.content) {
                        // 反思没带来实质改进（只是把候选重复堆叠），收下干净的
                        // 单次候选，不再为「完善」而反复刷屏。
                        finalText = resolvedDeliverable(from: reviewCandidate)
                            ?? resp.content
                        log("[kernel] 成果核验：反思未带来实质改进，收下候选")
                        gate("outcome_review", action: .continue,
                             value: "\(reviewRounds)/\(reviewMax)",
                             limit: "\(reviewMax) rounds",
                             detail: "无实质改进，收下候选")
                    } else if reviewRounds < reviewMax {
                        // 专家给出完善后的答复，再核验一轮；若本轮是元陈述，
                        // 不覆盖候选，回退到历史实质正文。
                        reviewCandidate = resolvedDeliverable(from: resp.content)
                            ?? reviewCandidate
                        reviewRounds += 1
                        session.finishTurn(rec, assistantText: resp.content,
                                           summary: l2Summary(resp.content),
                                           rawContent: resp.rawContent)
                        pending = Self.expertReviewHint(round: reviewRounds,
                                                        max: reviewMax)
                        log("[kernel] 成果核验反思 \(reviewRounds)/\(reviewMax)：继续完善")
                        gate("outcome_review", action: .nudge,
                             value: "\(reviewRounds)/\(reviewMax)",
                             limit: "\(reviewMax) rounds",
                             detail: "继续完善")
                        continue
                    } else {
                        // 达到上限：收下本轮答复；元陈述则回退历史实质正文。
                        finalText = resolvedDeliverable(from: resp.content)
                            ?? resolvedDeliverable(from: reviewCandidate)
                            ?? resp.content
                        gate("outcome_review", action: .exit,
                             value: "\(reviewRounds)/\(reviewMax)",
                             limit: "\(reviewMax) rounds",
                             detail: "反思预算用尽，收下本轮答复")
                    }
                } else {
                    finalText = resolvedDeliverable(from: resp.content) ?? resp.content
                }
                session.finishTurn(rec, assistantText: resp.content,
                                   summary: l2Summary(resp.content),
                                   rawContent: resp.rawContent)
                finalTurnNoTool = true
                exitReason = .done
                break
            }

            // ---- ACT ----
            _ = transition("has_calls")
            let toolCalls = resp.toolCalls

            // ---- 执行前计划完整性门（阻断性）----
            // 用户期望流程：提出计划 → 先评计划本身（不执行）→ 完整性通过才执行 →
            // 执行完评完成度 → 不够再调整。评审状态绑定「计划签名」而非 create 事件，
            // 才能覆盖：create 与工具分批、patch 修订后再执行、同计划原样重发。
            // 签名 = goal + 未完成步骤标题；patch 改标题即换签名，触发重新评审。
            var planIntegrityWarning: String?
            var planIntegrityBlocked = false
            /// 本轮已做过执行前完整性评审：跳过事后 stepNecessary 的重复评审，
            /// 避免同一批 create+工具对决策模型产生 1+N 次串行调用。
            var planCompletenessCheckedThisTurn = false
            let hasActualWork = toolCalls.contains { $0.name != "update_plan" }
            // 取本批要执行的「当前计划」：create 与工具同批时 session 尚未更新，
            // 用 create 参数；否则用 session 里已存在的计划。
            var reviewGoal = ""
            var reviewSteps: [String] = []
            if let createCall = toolCalls.first(where: {
                $0.name == "update_plan" && $0.arguments["op"]?.stringValue == "create"
            }) {
                // 用与 PlanTool 相同的 normalizePlan 解析：覆盖字符串步骤、
                // JSON 双重编码、120 字截断，避免合法输入格式绕过门或伪重审。
                if let normalized = normalizePlan(.object([
                    "goal": .string(createCall.arguments["goal"]?.stringValue ?? ""),
                    "steps": createCall.arguments["steps"] ?? .array([]),
                ])) {
                    reviewGoal = normalized.goal
                    reviewSteps = Self.planReviewTitles(normalized)
                }
            } else if let plan = session.getPlan() {
                reviewGoal = plan.goal
                reviewSteps = Self.planReviewTitles(plan)
            }
            // 签名只含 goal + 步骤（title+note），**不含 status**：步骤推进
            // （pending→doing→done）不应触发重新评审；而把细节写进 note 会换签名。
            let planKey = reviewGoal + "|" + reviewSteps.joined(separator: "|")
            if config.kernelDecisionGateEnabled, hasActualWork,
               !reviewGoal.isEmpty, !reviewSteps.isEmpty {
                if planKey == planApprovedKey {
                    // 该计划已评审通过，放行。
                    gate("plan_complete", action: .continue,
                         value: "steps=\(reviewSteps.count)", limit: "cached",
                         detail: "计划已通过完整性评审")
                } else if planKey == planBlockedKey {
                    // 上轮已拦下、模型未修订就原样重发：继续拦，不重复调用决策模型。
                    // 连续拦到上限则放行，避免固执模型把任务卡死白跑 3 段。
                    planBlockedStreak += 1
                    if planBlockedStreak >= Self.maxPlanBlockedStreak {
                        log("[kernel] 计划完整性门：连续 \(planBlockedStreak) 次未修订，放行避免卡死")
                        gate("plan_complete", action: .continue,
                             value: "blocked-streak=\(planBlockedStreak)", limit: "release",
                             detail: "计划未修订但已达上限，放行")
                    } else {
                        planIntegrityBlocked = true
                        planIntegrityWarning = """
                        [System] 这份计划上轮已被判不完整、工具调用已被拦下。请用
                        update_plan(op="create") 重写计划，把步骤写具体（查什么/读什么/验证什么），
                        计划完善前不要再次调用实际工具。
                        """
                        gate("plan_complete", action: .nudge, value: "cached-block",
                             limit: "\(Self.maxPlanBlockedStreak) blocks",
                             detail: "计划未修订，继续拦截")
                    }
                } else if let judge = decisionJudge,
                          planCompleteCalls < Self.maxPlanCompleteCalls {
                    planCompleteCalls += 1
                    if let complete = await judge.planComplete(
                        goal: reviewGoal, steps: reviewSteps, task: userInput) {
                        if complete {
                            planApprovedKey = planKey
                            planBlockedKey = ""
                            planBlockedStreak = 0
                            planCompletenessCheckedThisTurn = true
                            gate("plan_complete", action: .continue,
                                 value: "steps=\(reviewSteps.count)",
                                 limit: "\(Self.maxPlanCompleteCalls) calls",
                                 detail: "计划完整性通过")
                        } else {
                            planBlockedKey = planKey
                            planBlockedStreak = 0
                            planIntegrityBlocked = true
                            planIntegrityWarning = """
                            [System] 决策模型判定这份计划还不够完整、不能直接执行：步骤可能过于笼统、
                            不可验证，或没有覆盖任务目标的关键方面。请用 update_plan(op="create")
                            重写计划，把步骤写具体（查什么/读什么/验证什么），把细节写进步骤标题或 note；
                            完善后再调用实际工具。本轮的实际工具调用已被内核拦下，未执行。
                            若确认计划已足够具体，忽略本提示。
                            """
                            gate("plan_complete", action: .nudge,
                                 value: "calls=\(planCompleteCalls)/\(Self.maxPlanCompleteCalls)",
                                 limit: "\(Self.maxPlanCompleteCalls) calls",
                                 detail: "计划完整性未通过，拦下本批工具调用")
                        }
                    } else {
                        // 判定不可用（缺失/超时）：不写任何 key、不拦，允许下轮重试。
                        gate("plan_complete", action: .continue, value: "judge=nil",
                             limit: "\(Self.maxPlanCompleteCalls) calls",
                             detail: "判定不可用，静默放行")
                    }
                }
            }

            // ---- 规划前置门：先于执行 ----
            let hasActual = toolCalls.contains { $0.name != "update_plan" }
            let hasPlanOp = toolCalls.contains { $0.name == "update_plan" }
            // 代建已降级为最后兜底：工具结果回来后先看 update_plan 是否成功、
            // 失败则先用带正确示例的纠正提示给模型重试机会；预算耗尽仍无
            // 计划才在这里/结果后补一条最小计划。不再「一看到工具调用就代建」，
            // 否则计划面板永远是那两步模板，模型自己的多步计划再也长不出来。

            // ---- 每次请求的检索次数硬上限（默认 5）----
            // `rag_tools(op="search")` 超出预算后直接预置失败，逼模型基于已有结果与
            // 大纲摘要综合作答，杜绝无效重复检索；`outline` 不再重置预算。
            var executeCalls: [ToolCall] = []
            var preset: [Int: ToolResult] = [:]
            var liveCount = ragSearchCount
            // 硬护栏命中的纠正提示：不能直接写 pending（批次结束会被 parts 整体重建覆盖），
            // 先暂存，批次收尾时并入 parts。
            var retrievalSkipWarning: String?
            for (i, tc) in toolCalls.enumerated() {
                let sig = callSig(tc)
                let tcOp = tc.arguments["op"]?.stringValue ?? ""
                // 计划完整性未通过：拦下本批所有实际工具（update_plan 放行，
                // 让计划先在 UI 可见、供模型据提示修订）。工具未执行，不产生副作用。
                if planIntegrityBlocked, tc.name != "update_plan" {
                    // kind=.needsUser：这是内核拦截、不是工具能力失败，
                    // 不进 failSigs/failStreak，避免"修好计划后同参重试"被二次锁死。
                    preset[i] = .fail(
                        "计划完整性评审未通过，该工具调用已被内核拦下、未执行。"
                        + "请先用 update_plan(op=\"create\") 重写计划，把步骤写具体"
                        + "（查什么/读什么/验证什么），完善后再调用实际工具。",
                        kind: .needsUser)
                    continue
                }
                // 控制/清单类调用（outline / status）允许跨段重复：它们是幂等的
                // 状态查询，重复调用不改变任何东西但也无害，不能被「成功重发」
                // 拦截（status 是内核认可的清单入口，模型常在续跑段重查一次）。
                let isRagControl = tc.name == "rag_tools"
                    && (tcOp == "outline" || tcOp == "status")
                // 硬护栏：本次任务至今没有任何成功的检索结果时，不允许把
                // 检索类计划步骤标 skipped——跳过唯一的资料来源等于在零材料
                // 情况下强行作答。拦截 patch 并注入更强的纠正提示。
                if tc.name == "update_plan", tcOp == "patch",
                   (tc.arguments["status"]?.stringValue ?? "")
                       .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "skipped",
                   !hasSuccessfulRetrievalResult() {
                    // 计划尚未落盘时（create+patch 同轮）退回本批 create 参数解析。
                    let stepList = session.getPlan().map {
                        $0.steps.map { (id: $0.id, title: $0.title) }
                    } ?? Self.createStepTitles(in: toolCalls)
                    if let violated = Self.retrievalSkipViolation(
                        stepID: tc.arguments["step_id"]?.stringValue ?? "",
                        titles: stepList) {
                        retrievalSkipWarning = "[System] 内核已拒绝把「\(violated)」标为 skipped："
                            + "本次任务至今没有任何成功的检索结果（RAG / web 均无）。这是目前唯一的资料来源"
                            + "步骤，跳过它等于在没有任何材料的情况下强行作答。请立刻执行该检索步骤"
                            + "（如 rag_tools(op=\"search\", query=…)、web_search、web_scan）；"
                            + "只有该步骤确实无法完成时，才允许改标 blocked 并写明具体原因。"
                        preset[i] = .fail("内核拒绝该 patch：检索步骤不允许在无任何检索结果时跳过。\n"
                            + (retrievalSkipWarning ?? ""))
                        log("[kernel] 硬护栏：无检索结果，拒绝 skip「\(violated)」")
                        continue
                    }
                }
                // 已经以完全相同参数失败过的调用，再执行必然还是失败。旧版只在
                // 事后给软提示，模型仍把同一个 file_tools(read) / shell_run cat 原样
                // 重发三次（知识库问答里读臆造的 .md 路径），整轮被耗空。
                if failSigs.contains(sig) {
                    preset[i] = .fail(
                        "该调用此前已用完全相同的参数失败过，已跳过（原样重试不会改变结果）。"
                        + "请换参数/换工具，或直接依据已获得的信息作答；"
                        + "已索引文档的内容用 rag_tools 获取，不要重复读不存在的路径。"
                        + "外部网站与本地文件任务请改用 web_scan / file_tools / shell_run 等对应工具。")
                    continue
                }
                // 同一「计划签名」反复 create：create→patch→clear→create 是空转，
                // 不是推进（实测同一任务循环 4 次、2 分钟没给出答案）。patch /
                // clear 是正常推进不拦；只拦「goal + steps 一字不差的重建」。
                // 若模型按决策门评审建议修订了步骤，签名不同 → 放行。
                if let planSig = Self.planCreateSignature(tc),
                   (planCreateGoals[planSig] ?? 0) >= 1 {
                    let goal = tc.arguments["goal"]?.stringValue ?? ""
                    preset[i] = .fail(
                        "该计划（goal=\(String(goal.prefix(60)))）本次请求已经原样创建过。"
                        + "反复 create→patch→clear→create 不会推进任务——"
                        + "要么直接用 update_plan(patch) 在现有计划上推进并给出最终答复，"
                        + "要么修订步骤（删除复述性步骤、补关键步骤）后重建。"
                        + "不要一字不差地重建同一个计划。")
                    log("[kernel] 拦截重复建计划：同一签名已 create 过（\(String(goal.prefix(40)))）")
                    continue
                }
                // 成功过的调用原样重发：结果已在上一轮返回、不会再变。模型常
                // 「拿到 web_scan 结果却反复重发相同 URL 刷屏」，旧逻辑只给软
                // 提示，模型无视后连刷 4~5 次才被终止。这里直接拦截，逼它基于
                // 已有结果作答，或换参数/换工具获取其它内容。
                // 排除控制类工具：rag_tools(outline) 重复调用会重置检索预算、update_plan
                // 会更新计划状态，重复执行是必要的，不能被「成功过」拦掉。
                let gs = goalSig(tc)
                let hitStrict = successSigs.contains(sig)
                let hitGoal = gs.map { goalSuccessSigs.contains($0) } ?? false
                if (hitStrict || hitGoal),
                   !isRagControl, tc.name != "update_plan" {
                    // 严格签名命中用严格句柄；仅「同一目标」命中（改了分页细节）
                    // 用目标句柄。二者都取不到说明结果未截断。
                    let note = spillNotesBySig[sig] ?? gs.flatMap { goalSpillNotes[$0] }
                    let sameTarget = hitGoal && !hitStrict
                    if let note {
                        // 结果被截断过：光说「不要重发」是死路，必须把回读
                        // 句柄一起给出，否则模型拿不到被裁掉的那部分。
                        preset[i] = .fail(
                            "该调用此前已成功返回过结果，但结果被内核截断，"
                            + (sameTarget ? "只改分页参数重发" : "原样重发")
                            + "不会带来任何新内容。被省略的部分已落盘，请按句柄回读：\n"
                            + note)
                    } else {
                        preset[i] = .fail(
                            "该调用此前已成功返回过结果（内容见上一轮历史）。"
                            + (sameTarget ? "目标是同一个（只改了 offset/limit 等分页参数），" : "完全相同参数")
                            + "再调一次不会带来任何新信息——请直接基于已获得的结果作答、"
                            + "给出最终总结；若确需其它内容，请换目标 / 换工具"
                            + "（换 URL、换检索词、用 ask_user 等），不要围绕同一目标重复调用。")
                    }
                    continue
                }
                // 知识库内容问句：历史已有 RAG 命中时禁止过早转 web_search。
                // 只有 RAG 检索 ≥2 次仍判信息不足才允许联网补充（用户要实时信息除外）。
                if tc.name == "web_search",
                   !Self.looksLikeKnowledgeBaseQuestion(userInput),
                   Self.looksLikeDocumentContentQuestion(userInput),
                   hasSuccessfulRagResult(), ragSearchCount < 2 {
                    let hint = "[System] 已检索到该书/文档的切片（见上方工具结果）。"
                        + "优先基于 RAG 结果直接作答，不要转 web_search；"
                        + "仅当已检索 \(ragSearchCount) 次仍确认信息不足时，才可联网补充。"
                    preset[i] = .fail("知识库已有相关内容，暂不转联网。\(hint)")
                    log("[kernel] 拦截过早 web_search：RAG 已命中，检索 \(ragSearchCount) 次")
                    pending = (pending.isEmpty ? "" : pending + "\n\n") + hint
                    continue
                }
                switch (tc.name, tcOp) {
                case ("rag_tools", "outline"):
                    // 不再重置检索计数：outline 反复调用会把「每次请求 ≤5 次
                    // search」的预算无限刷新，实测同一任务检索 5 次以上仍不够，
                    // 每轮多付 6~12s prefill。计数只在 beginRequest/reset 时归零。
                    executeCalls.append(tc)
                case ("rag_tools", "search"):
                    if liveCount >= maxRagSearchesPerOutline {
                        preset[i] = .fail(
                            "已达本次请求的检索上限（\(maxRagSearchesPerOutline) 次）。"
                            + "请基于已检索内容与大纲摘要直接综合作答，不要再调用 "
                            + "rag_tools(op=\"search\")。")
                        continue
                    }
                    liveCount += 1
                    executeCalls.append(tc)
                default:
                    executeCalls.append(tc)
                }
            }
            if liveCount != ragSearchCount {
                log("[kernel] 检索预算计数 \(ragSearchCount) → \(liveCount)"
                    + "（上限 \(maxRagSearchesPerOutline)）")
            }
            ragSearchCount = liveCount

            // 长工具执行前检查请求级 wall-clock：命中则不再把整批调用交给
            // dispatcher（避免超时后再启动 300s MCP / 渲染等长任务）。
            if noteBudgetStopIfNeeded("工具执行前请求级预算命中") != nil {
                exitReason = .budgetExceeded
                break
            }
            let rawResults: [ToolResult]
            let toolsStarted = Date()
            do {
                let executed = try await runtime.execute(executeCalls)
                var it = executed.makeIterator()
                rawResults = toolCalls.enumerated().map { (i, _) in
                    if let pre = preset[i] { return pre }
                    // 并行/串行分支返回数量不足时不能强解包崩掉整个内核。
                    return it.next() ?? .fail("工具调度返回的结果数量不足")
                }
            } catch {
                log("[kernel] dispatcher error: \(describe(error))")
                rawResults = toolCalls.enumerated().map { (i, _) in
                    preset[i] ?? .fail("工具未返回结果")
                }
            }
            // 请求级工具配额 + 结构化耗时（旁路，不参与消息渲染）。
            // 只统计真正交给 dispatcher 执行的调用：被段内上限/重复签名
            // 预置失败的尝试没有产生检索，不应消耗请求级预算。
            let batchRagSearches = executeCalls.filter {
                $0.name == "rag_tools" && $0.arguments["op"]?.stringValue == "search"
            }.count
            ledger?.noteToolBatch(count: executeCalls.count,
                                  ragSearchCount: batchRagSearches)
            AgentTrace.record(turn: turnsUsed, phase: "tools",
                              durationSeconds: Date().timeIntervalSince(toolsStarted),
                              detail: "calls=\(executeCalls.count) rag=\(batchRagSearches)")

            // 失败记账必须在拼装 pending 之前：步骤内失败数要在 update_plan
            // 把它重置之前，被「未充分尝试就 blocked」的守卫读走。
            let stepFailsBefore = stepFails
            let batch = trackFailures(toolCalls, rawResults)
            // 请求级「连续失败轮」护栏必须在 ACT 之后记账：THINK 阶段的
            // noteTurn 此时还拿不到本轮结果，提前清零会让该维度永不触发。
            ledger?.noteFailureOutcome(!batch.failed.isEmpty)

            // ---- 计划保障：纠正优先，内核代建只作最后兜底 ----
            // 每轮工具结果回来后检查计划是否落地。没落地时先给模型带正确
            // 示例的纠正提示（并回带 update_plan 的真实错误），预算耗尽才
            // 代建固定两步计划。旧实现一看到工具调用就代建，导致计划面板
            // 永远是那两步模板；这里把顺序倒过来。
            var planCorrectionHint: String?
            // 知识库清单问句同样豁免计划纠正（理由同规划门）：status/outline
            // 一轮直答，纠正提示只会把直答推进计划模式、多烧 prefill。
            if toolsEnabled, session.getPlan() == nil,
               !Self.looksLikeKnowledgeBaseQuestion(userInput),
               (hasActual || isMultistep(userInput)) {
                planCreateFailures += 1
                if planCreateFailures <= maxPlanCreateCorrections {
                    let planError = toolCalls.enumerated().compactMap { idx, tc -> String? in
                        guard tc.name == "update_plan", idx < rawResults.count,
                              !rawResults[idx].success else { return nil }
                        return rawResults[idx].output
                    }.first ?? ""
                    let remaining = maxPlanCreateCorrections - planCreateFailures + 1
                    planCorrectionHint = """
                    [System] 这是一项多步任务，但 Session 里还没有执行计划——反思门和收尾判定都依赖它。
                    请立即登记计划：update_plan({"op":"create","goal":"一句话目标","steps":["步骤1：具体动作","步骤2：验证或下一步"]})。
                    op 必填；steps 至少 2 个具体可验证的步骤，不要写「调用工具」「整理答复」这类空泛步骤。
                    \(planError.isEmpty ? "" : "刚才 update_plan 失败：\(String(planError.prefix(200)))\n")
                    剩余纠正机会 \(remaining) 次；耗尽后内核才会代建一个笼统的最小计划。
                    """
                    log("[kernel] 计划纠正 \(planCreateFailures)/\(maxPlanCreateCorrections)，暂不代建")
                } else {
                    let plan = Plan(goal: String(userInput.prefix(80)), steps: [
                        PlanStep(id: "1",
                                 title: "立即调用工具获取真实数据（如 web_scan / rag_tools(op=\"search\")）",
                                 status: "doing"),
                        PlanStep(id: "2", title: "基于工具结果整理并给出最终答复",
                                 status: "pending"),
                    ])
                    session.setPlan(plan)
                    do {
                        try PlanStore.save(plan, config: config)
                    } catch {
                        AgentLog.warning("[kernel] 计划落盘失败: \(error.localizedDescription)")
                    }
                    callbacks.onPlanUpdated(plan)
                    log("[kernel] 计划纠正耗尽，内核代建最小计划（最后兜底）")
                }
            }
            // 技能执行协议：模型选定并加载技能后，内核按 SKILL.md 的步骤结构
            // 生成执行计划并回注 UI；后续由 finishNudge / 技能监督跟进推进。
            for (i, tc) in toolCalls.enumerated() where i < rawResults.count {
                guard Self.isSkillLoadCall(tc), rawResults[i].success else { continue }
                let skillName = tc.arguments["name"]?.stringValue ?? ""
                let pathArg = tc.arguments["path"]?.stringValue ?? ""
                let label = skillName.isEmpty
                    ? ((pathArg as NSString).lastPathComponent as String) : skillName
                if let plan = SkillExecutionProtocol.makePlan(
                    skillName: label, body: rawResults[i].output) {
                    session.setPlan(plan)
                    try? PlanStore.save(plan, config: config)
                    callbacks.onPlanUpdated(plan)
                    log("[kernel] 技能执行协议：按 \(label) 生成 \(plan.steps.count) 步执行计划")
                } else {
                    log("[kernel] 技能执行协议：\(label) 未解析出 ≥2 条步骤，跳过建计划")
                }
            }
            // 记录成功签名：成功返回的调用，下次原样重发时在 preset 阶段直接拦截。
            for (i, tc) in toolCalls.enumerated() {
                if i < rawResults.count, rawResults[i].success {
                    successSigs.insert(callSig(tc))
                    if let gs = goalSig(tc) { goalSuccessSigs.insert(gs) }
                    if let infoSig = informationSignature(tc) { informationSigs.insert(infoSig) }
                    if let planSig = Self.planCreateSignature(tc) {
                        planCreateGoals[planSig, default: 0] += 1
                    }
                }
            }
            // 验收轨迹：成功标记只在这里拿得到（Session 的 ToolResultRecord 不带），
            // 收尾前的确定性验收靠它判 used_tool / 调用次数 / 无完成幻觉。
            for (i, tc) in toolCalls.enumerated() where i < rawResults.count {
                acceptanceCalls.append(AcceptanceToolCall(
                    name: tc.name, success: rawResults[i].success,
                    output: String(rawResults[i].output.prefix(2_000))))
            }
            // 长工具执行后复查：底层可能在等待期间耗尽请求预算，harness 层
            // 立刻退出并归因 .budgetExceeded，不把结果再喂给下一轮 LLM。
            if noteBudgetStopIfNeeded("工具执行后请求级预算命中") != nil {
                exitReason = .budgetExceeded
                break
            }
            // rag_search 已确认找到匹配材料时视为达成完成度，生成前门与收尾门
            // 都不再判定（即使本批工具混有 update_plan 等非检索调用）：
            // - 向量检索：召回最高相似度 > 0.5，或本次有命中切片（任一即可）；
            // - 极速检索：有精排命中即确认材料就位（二元过滤已移除）。
            // 不校验 op：rag_tools 省略 op 且带 query 时默认就是 search。
            for (i, result) in rawResults.enumerated()
            where i < toolCalls.count && toolCalls[i].name == "rag_tools" {
                let maxScore = result.metrics["rag_max_score"] ?? 0
                let confirmed = (result.metrics["rag_relevance_confirmed"] ?? 0) > 0.5
                guard maxScore > 0.5 || confirmed else { continue }
                if !ragHighConfidence {
                    log(confirmed
                        ? "[kernel] rag_search 已判定存在与问句相关的切片，跳过完成度判定"
                        : "[kernel] rag_search 最高相似度 > 0.5，跳过完成度判定")
                }
                ragHighConfidence = true
            }
            // 只有真正发出非 update_plan 的工具调用才算开工。
            // `update_plan` 只改计划状态，绝不能算作「已经做过事」，否则
            // 模型可以 create 时直接写 status="done"、再输出一段文字就收尾，
            // 计划面板显示完成但实际一个工具都没执行（真实空转漏洞）。
            if hasActual { didWork = true }
            // 只有真正非 update_plan 的工具成功返回过内容才让成果核验门开启：
            // preset 预置失败 / dispatcher 异常都会让 hasActual 为真，
            // update_plan 的成功也不能当作「有工具结果」。
            for (index, call) in toolCalls.enumerated()
            where call.name != "update_plan" {
                guard index < rawResults.count,
                      rawResults[index].success,
                      !rawResults[index].output.isEmpty else { continue }
                hasToolSuccess = true
            }

            // ---- 内核决策门（plan_step）：计划评审 ----
            // 计划创建成功后评审每个未完成步骤是否必要；判「不必要」的步骤
            // 注入一次建议性提示（不阻断计划创建与执行）。同一计划只评审
            // 一次；判定失败/超时静默跳过。
            var planReviewWarning: String?
            let createdPlanThisTurn = toolCalls.enumerated().contains { idx, tc in
                tc.name == "update_plan"
                    && tc.arguments["op"]?.stringValue == "create"
                    && idx < rawResults.count && rawResults[idx].success
            }
            if let judge = decisionJudge, createdPlanThisTurn,
               !planCompletenessCheckedThisTurn,
               let plan = session.getPlan(), !plan.steps.isEmpty {
                let key = "\(plan.goal)|\(plan.steps.count)|"
                    + plan.steps.map(\.title).joined(separator: "|")
                if decisionPlanReviews < config.kernelDecisionGateMaxPlanReviews,
                   key != decisionReviewedPlanKey {
                    decisionReviewedPlanKey = key
                    var unnecessary: [String] = []
                    for step in plan.steps
                    where step.status != "done" && step.status != "skipped" {
                        if await judge.stepNecessary(goal: plan.goal,
                                                     step: step.title,
                                                     context: toolEvidenceSummary()) == false {
                            unnecessary.append(step.title)
                        }
                    }
                    if !unnecessary.isEmpty {
                        decisionPlanReviews += 1
                        planReviewWarning = """
                        [System] 决策模型认为计划中以下步骤可能对目标并非必要：\(unnecessary.joined(separator: "；"))。
                        请检查计划：删除纯复述性 / 无信息增量的步骤，补充缺失的关键步骤（信息来源、验证环节），
                        用 update_plan(op="patch") 或重新 create 更新后继续执行。若确认该步骤必要，忽略本提示。
                        """
                        log("[kernel] 决策门：计划评审发现 \(unnecessary.count) 个可能不必要的步骤")
                        gate("decision_plan", action: .nudge,
                             value: "unnecessary=\(unnecessary.count)/\(plan.steps.count)",
                             limit: "\(config.kernelDecisionGateMaxPlanReviews) reviews",
                             detail: "计划评审发现不必要步骤")
                    } else {
                        log("[kernel] 决策门：计划评审通过（\(plan.steps.count) 步均必要）")
                        gate("decision_plan", action: .continue,
                             value: "steps=\(plan.steps.count)",
                             limit: "\(config.kernelDecisionGateMaxPlanReviews) reviews")
                    }
                }
            }

            // ---- 重复调用检测（成功调用也要管）----
            // 按「同一目标」归一：换 offset/limit 反复读同一个文件、换分页参数
            // 抓同一个 URL 都算同一目标，避免靠改分页细节绕过去重。
            let sigs = toolCalls.map(dedupSig)
            if !sigs.isEmpty && sigs == lastCallSigs {
                repeatStreak += 1
            } else {
                repeatStreak = 0
            }
            lastCallSigs = sigs
            var repeatWarning: String?
            if repeatStreak >= repeatCallWarn {
                log("[kernel] 连续 \(repeatStreak + 1) 次相同目标的工具调用（\(toolCalls.first?.name ?? "?")）→ 判定卡住")
                if repeatStreak >= repeatCallLimit {
                    log("[kernel] 重复调用达到上限，结束本轮")
                    // 不能把最后一轮正文丢掉：模型可能已经给出了阶段性说明。
                    // 同时把计划里未完成步骤标 blocked：失败要可见、可恢复，
                    // 不能让面板永远停在 doing（2026-11-08 cnn.com 事故）。
                    markPlanBlocked(reason: "连续 \(repeatStreak + 1) 次针对同一目标的工具调用"
                        + "（\(toolCalls.first?.name ?? "?")）未能推进")
                    finalText = resp.content.trimmingCharacters(
                        in: .whitespacesAndNewlines).isEmpty
                        ? "（检测到连续 \(repeatStreak + 1) 次针对同一目标的工具调用，"
                            + "内核已停止本轮以避免空转。已把计划受阻原因记入计划面板。"
                            + summarizeToolResults()
                            + "\n建议：换用工具调用能力更强的模型，或把任务拆成单步指令后重试。）"
                        : resp.content
                    exitReason = .done
                    break
                }
                repeatWarning = """
                [System] 你已经连续 \(repeatStreak + 1) 次针对**同一目标**调用 \(toolCalls.first?.name ?? "?")（可能只改了 offset/limit 等分页参数）——这不会让任务前进哪怕一步。上一轮的工具结果已经返回，所需资料大概率已经拿到。立刻换一个动作：
                1) **最优先**：直接基于已获得的工具结果用文字作答（写 <summary>…</summary> 加正文），不要再调用工具；
                2) 若该工具确实拿不到数据，换其它目标（换 URL / 换检索词 / 换文件路径）或换工具（如 rag_tools(op=\"search\")、ask_user），或用 update_plan 把该步标 blocked 并写明原因后继续；
                3) 若还没有计划，先 update_plan(create) 登记再推进。
                不要围绕同一目标重复调用。
                """
            }

            let outcomes = toOutcomes(toolCalls, rawResults)
            let toolResults = zip(toolCalls, outcomes).enumerated().map { index, pair in
                let (tc, outcome) = pair
                // 被 preset 预置失败的调用，结果文本里已经带了回读句柄，
                // 不再重复挂内核尾注。
                var rec = ToolResultRecord(id: tc.id, name: tc.name,
                                           content: outcome.data,
                                           kernelNote: preset[index] == nil
                                               ? (spillNotesBySig[callSig(tc)]
                                                  ?? goalSig(tc).flatMap { goalSpillNotes[$0] })
                                               : nil)
                // RAG 结果 bulky：进历史 / KV 前缀前按 `ragHistoryChars` 单独收紧，
                // 只保留最相关头部，避免几千字符的大返回把历史撑大、拖慢后续每轮生成。
                // 不影响 `outcomes` —— nextPrompt / shouldExit 已基于完整数据算过。
                let trimmed: String
                if rec.name == "rag_tools" {
                    // 传本轮用户问题：outline 结果据此判断「总结全书」还是
                    // 「某章讲什么」，优先保留对应摘要原文。
                    trimmed = KernelLoop.trimRagHistory(rec.name, rec.content,
                                                       limit: ragHistoryChars,
                                                       query: userInput)
                } else {
                    // web_search/web_scan 大返回（>2000 字）先提核心句压缩，
                    // 避免大文本进上下文拖慢生成或触发暴力裁剪丢信息。
                    trimmed = KernelLoop.trimWebHistory(rec.name, rec.content)
                }
                if trimmed.count < rec.content.count {
                    let tag = rec.name == "rag_tools" ? "[rag-trim]" : "[web-trim]"
                    log("\(tag) \(rec.name) 原始 \(rec.content.count) → \(trimmed.count) 字符")
                }
                rec.content = trimmed
                return rec
            }
            let summary = resp.summary.isEmpty
                ? l2Summary(resp.content, toolNames: toolCalls.map(\.name))
                : resp.summary
            session.finishTurn(rec, assistantText: resp.content,
                               toolCalls: toolCalls, toolResults: toolResults,
                               summary: summary, rawContent: resp.rawContent)
            resetRetryGuards()

            if outcomes.contains(where: { $0.shouldExit }) {
                finalText = resp.content
                exitReason = .interrupt
                break
            }

            let nextPrompts = Set(outcomes.compactMap { $0.nextPrompt }.filter { !$0.isEmpty })
            if nextPrompts.isEmpty {
                finalText = resp.content
                exitReason = .done
                break
            }

            var parts = nextPrompts.sorted()
            // 失败恢复提示：计划步骤出错时不许停下等用户说「继续」。
            parts.append(contentsOf: recoveryHints(toolCalls, rawResults,
                                                   batch: batch,
                                                   stepFailsBefore: stepFailsBefore))
            // 纠正提示优先：已带正确示例与真实错误，不再叠加泛泛的补建提醒，
            // 避免同一轮两条近乎重复的长指令挤占上下文、诱发规划焦虑。
            if let hint = planCorrectionHint {
                parts.append(hint)
            } else if didWork && session.getPlan() == nil && planNudged < planNudgeMax {
                planNudged += 1
                parts.append("""
                [System] 你已经开始执行但 Session 中还没有执行计划（plan 为空）——后续多步任务将没有进度可跟踪。请立即用 update_plan(op='create', goal=..., steps=[...]) 把目标和已完成/待做步骤登记为计划；之后每完成一步用 update_plan(op='patch', step_id=..., status='done', note='结论') 更新进度。计划每轮回注，是跟踪推进的依据。
                """)
            }
            // 重复调用/计划评审提醒必须在 pending 赋值前并入，否则会被整体覆盖。
            if let repeatWarning { parts.append(repeatWarning) }
            if let planReviewWarning { parts.append(planReviewWarning) }
            // 执行前计划完整性门未通过：要求先完善计划再执行。
            if let planIntegrityWarning { parts.append(planIntegrityWarning) }
            // 硬护栏拒绝 skip 检索步骤的强纠正提示。
            if let retrievalSkipWarning { parts.append(retrievalSkipWarning) }

            // 决策门（生成前）：检索类工具刚返回，先判定证据是否足够，再让模型
            // 写最终答案。避免「信息不足却先花 400 token 写草稿、随后被打回」
            // 的浪费；放行后收尾门不再重复判定（decisionPrechecked）。
            let retrievalOnly = !toolCalls.isEmpty && toolCalls.allSatisfy {
                ["rag_tools", "web_scan", "web_search"].contains($0.name)
            }
            // status（清单）与 outline（大纲）都是知识库的结构性结果：
            // 「知识库里有什么」「这本书讲什么」这类问句，拿到清单/大纲即可作答。
            // 实测 0.8B 判定模型仍会给低分（0.326/0.266 < 0.40）并打回，模型随即
            // 被推去反复检索、越查越偏。这里直接放行，并标记 prechecked 让收尾门
            // 也不再重复判定。
            let kbStructureAnswered = toolCalls.contains {
                guard $0.name == "rag_tools" else { return false }
                let op = $0.arguments["op"]?.stringValue
                return op == "status" || op == "outline"
            }
            // 向量检索的最高相似度 > 0.5，或任一模式判定确认存在相关切片：
            // 检索本身已找到匹配材料，视为达成完成度，不再让 0.8B 判定模型
            // 对整段证据做二次猜测。该标记在结果返回时即写入
            // （ragHighConfidence），收尾门同样受其约束。
            if toolsEnabled, hasToolSuccess, !decisionPrechecked, reviewRounds == 0 {
                if ragHighConfidence {
                    decisionPrechecked = true
                    log("[kernel] 决策门（生成前）：rag_search 已确认检索到匹配材料，直接放行")
                    gate("decision_pregen", action: .continue,
                         value: "ragHighConfidence=true",
                         limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks",
                         detail: "RAG 确认命中，直接放行")
                } else if retrievalOnly {
                    if kbStructureAnswered {
                        decisionPrechecked = true
                        log("[kernel] 决策门（生成前）：rag_tools(op=status/outline) 清单/大纲结果直接放行")
                        gate("decision_pregen", action: .continue,
                             value: "kbStructure=true",
                             limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks")
                    } else if isEnumerationWithMultiCandidates(userInput) {
                        decisionPrechecked = true
                        log("[kernel] 决策门（生成前）：列举类已返回多候选，直接放行")
                        gate("decision_pregen", action: .continue,
                             value: "enumeration=multi",
                             limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks")
                    } else if Self.isOpenEndedAdvisory(userInput), hasToolSuccess {
                        // C2：开放式咨询/建议类有工具结果即可作答，质量交给 outcome_review。
                        decisionPrechecked = true
                        log("[kernel] 决策门（生成前）：开放式咨询且有工具结果，直接放行")
                        gate("decision_pregen", action: .continue,
                             value: "advisory=true",
                             limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks")
                    } else if !isCompleteGateExempt(task: userInput, draft: ""),
                              (decisionFinishBlocks == 0 || hasNewInformationSinceFinishBlock()),
                              decisionFinishBlocks < config.kernelDecisionGateMaxFinishBlocks,
                              let judge = decisionJudge {
                        let sufficient = await judge.informationSufficient(
                            task: userInput,
                            evidence: decisionEvidence())
                        if sufficient == false {
                            decisionFinishBlocks += 1
                            snapshotFinishBlockBaseline()
                            parts.append(finishBlockHint(
                                reason: finishBlockReason(task: userInput, draft: ""),
                                block: decisionFinishBlocks,
                                max: config.kernelDecisionGateMaxFinishBlocks))
                            log("[kernel] 决策门（生成前）：拦截 "
                                + "\(decisionFinishBlocks)/\(config.kernelDecisionGateMaxFinishBlocks)（信息不足）")
                            gate("decision_pregen", action: .nudge,
                                 value: "\(decisionFinishBlocks)/\(config.kernelDecisionGateMaxFinishBlocks)",
                                 limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks",
                                 detail: "信息不足，拦截生成")
                        } else if sufficient == true {
                            decisionPrechecked = true
                            log("[kernel] 决策门（生成前）：信息足够，放行生成")
                            gate("decision_pregen", action: .continue,
                                 value: "sufficient=true",
                                 limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks")
                        } else {
                            // nil = 判定不可用（模型缺失/超时）：静默放行，本轮任务
                            // 不再重复判定，避免每次收尾都白等一次超时。
                            decisionPrechecked = true
                            log("[kernel] 决策门（生成前）：判定不可用，跳过后续判定")
                            gate("decision_pregen", action: .continue,
                                 value: "judge=nil",
                                 limit: "\(config.kernelDecisionGateMaxFinishBlocks) blocks",
                                 detail: "判定不可用，静默放行")
                        }
                    }
                }
            }
            pending = parts.joined(separator: "\n")
            _ = transition("continue")
        }

        if (exitReason == .maxTurns || exitReason == .interrupt
            || exitReason == .budgetExceeded) && finalText.isEmpty {
            // 旧实现只回一句「任务可能未完成」：实测工具已执行 4 次、用户
            // 等了 6 轮，却拿不到任何结果。把已取得的工具结果一并汇总，
            // 让这次等待至少交付点东西；同时把 doing 步骤标 blocked，
            // 计划面板要能看出「停在哪」。三类停止原因分别给准确文案。
            let stopLabel: String
            switch exitReason {
            case .budgetExceeded: stopLabel = "请求级预算耗尽，等待用户继续"
            case .interrupt: stopLabel = "工具要求中断本轮，等待用户处理"
            default: stopLabel = "轮次上限（\(maxTurns)）耗尽，等待用户继续"
            }
            markPlanBlocked(reason: stopLabel, includePending: false)
            let highlights = summarizeToolResults()
            switch exitReason {
            case .budgetExceeded:
                finalText = "（请求级预算已达上限，本轮自动停止。）"
            case .interrupt:
                finalText = "（工具要求中断本轮，请查看引用气泡中的工具结果。）"
            default:
                finalText = "（已达到本轮最大轮次上限 \(maxTurns)，本轮自动停止。）"
            }
            finalText += highlights.isEmpty ? "\n本轮尚未取得任何工具结果。" : highlights
        }
        // 提醒次数用尽后模型仍要收尾：尊重决定，但必须把「其实没做完」告诉用户。
        // 例外：最后一轮是无工具的纯文字回答——文字步骤（说明 / 总结 / 边界）本就
        // 靠文字收尾，不应被误报为「步骤未完成」。
        if exitReason == .done && finishNudge > 0 && !finalTurnNoTool {
            let left = session.planOpenSteps()
            if !left.isEmpty {
                let todo = left.prefix(8).map { "\($0.id).\($0.title)" }.joined(separator: "; ")
                finalText += "\n\n---\n⚠ 计划中仍有 \(left.count) 个未完成步骤：\(todo)"
                    + "（内核已多次要求继续执行仍未完成。若某步其实已做完，用 update_plan 补标 done；若确实不可行，标 blocked 并写明原因。）"
            }
        }

        // 纯文字收尾且计划仍有未完成步骤：自动标记完成并落盘，避免下次用户输入时
        // 内核带着未完成计划从上一步重新执行（模型用文字总结代替 update_plan 收尾
        // 时极易漏标 done）。仅在本轮确实执行过工具（didWork）时才兜底，避免
        // 「从未干活就标完成」把真实计划清掉。
        if exitReason == .done && finalTurnNoTool && didWork {
            if let plan = session.getPlan(),
               plan.steps.contains(where: { $0.status == "pending" || $0.status == "doing" }) {
                // 技能执行协议生成的计划不能自动标 done：否则模型只复述技能文档
                // 就收尾时，未执行的步骤会被伪装成已完成。改为标 blocked 并写明原因。
                let isSkillPlan = SkillExecutionProtocol.isSkillExecutionPlan(plan)
                let autoStatus = isSkillPlan ? "blocked" : "done"
                let autoNote = isSkillPlan
                    ? "技能执行协议：未按步骤完成，未自动闭合"
                    : "自动标记完成（无工具收尾）"
                var completed = plan
                var autoDone = 0
                for i in completed.steps.indices {
                    if completed.steps[i].status == "pending"
                        || completed.steps[i].status == "doing" {
                        completed.steps[i].status = autoStatus
                        if completed.steps[i].note.isEmpty {
                            completed.steps[i].note = autoNote
                        }
                        autoDone += 1
                    }
                }
                session.setPlan(completed)
                do {
                    try PlanStore.save(completed, config: config)
                } catch {
                    AgentLog.warning("[kernel] 计划落盘失败: \(error.localizedDescription)")
                }
                callbacks.onPlanUpdated(completed)
                if autoDone > 0 {
                    finalText += "\n\n---\n（计划已自动标记 \(autoDone) 个步骤为完成）"
                }
            }
        }

        // 计划被模型用 update_plan 标完成，但整段没有任何实际工具调用：
        // 不能把虚假 done 留在计划面板里，也不能让最终答复看起来已验证完成。
        if exitReason == .done && !didWork, isMultistep(userInput),
           let plan = session.getPlan() {
            var adjusted = plan
            var downgraded = 0
            for index in adjusted.steps.indices
            where adjusted.steps[index].status == "done" {
                adjusted.steps[index].status = "skipped"
                if adjusted.steps[index].note.isEmpty {
                    adjusted.steps[index].note = "无实际工具验证（文字收尾），已降级为 skipped"
                }
                downgraded += 1
            }
            if downgraded > 0 {
                session.setPlan(adjusted)
                do {
                    try PlanStore.save(adjusted, config: config)
                } catch {
                    AgentLog.warning("[kernel] 计划降级落盘失败: \(error.localizedDescription)")
                }
                callbacks.onPlanUpdated(adjusted)
                finalText += "\n\n---\n⚠ 计划中 \(downgraded) 个“完成”步骤没有实际工具验证，"
                    + "已降级为 skipped，不能视为已完成。"
                log("[kernel] 零实际工具调用，计划中 \(downgraded) 个 done 降级为 skipped")
            }
        }

        // 统一兜底：最终答案不能是「任务已完成/我已经输出了…」这类元陈述。
        // 一旦命中，回退到会话历史里最后一次实质正文，避免 UI 的
        // finalizeStreaming 把真正的结果覆盖成确认语（2026-12-22 CNN 定时任务事故）。
        if Self.isCompletionMetaStatement(finalText),
           let substantive = lastSubstantiveAssistantText() {
            log("[kernel] 最终答复为元陈述，回退历史实质正文 chars=\(substantive.count)")
            finalText = substantive
        }

        if emitFinished {
            hooks.finished(session, text: finalText)
        }
        return KernelResult(text: finalText, reason: exitReason,
                            turns: turnsUsed, distilled: distillRequested)
    }

    // MARK: 转移判定

    @discardableResult
    private func transition(_ event: String) -> KernelState? {
        if case .state(let next) = nextState(state, event) {
            state = next
            return next
        }
        return nil
    }

    private func needsConsolidate() -> Bool {
        let turn = session.currentTurn
        // needsAutoShrink = 已用超过 90% 最大上下文（独立于 21% 输出预留）：
        // 触发唯一一次「摘要回注式」自动收缩。totalOver 只是预算诊断量，
        // 不再触发折叠；raw 软配额是建议值，用 rawOver 判紧急会变成
        // 「每轮折 1 轮 + 每轮丢 KV + 每轮全量 prefill」。
        if budget.needsAutoShrink { return true }
        if turn > 0 && turn % consolidateEvery == 0 && turn != lastConsolidatedTurn {
            // C1：刚被收尾打回时若立刻周期折叠，会形成「打回 + KV 全量重建 +
            // 整段重跑」三连击。延后本轮折叠一次（>90% 紧急收缩不延后，避免爆上下文）。
            if decisionFinishBlocks > 0 && !finishBlockDeferredConsolidation {
                finishBlockDeferredConsolidation = true
                log("[kernel] CONSOLIDATE 与收尾打回错峰：延后本轮周期折叠")
                return false
            }
            return true
        }
        return false
    }

    // MARK: THINK：一次 LLM 调用

    /// 给 LLM 流加取消看门狗。
    ///
    /// HTTP 流在服务端静默时会长时间没有新事件，而内核只在收到事件时才能
    /// 轮询取消标志。这里用独立任务定期检查：一旦用户取消就结束消费侧流，
    /// 消费循环退出 → onTermination 取消 producer → 底层任务被取消。
    private func cancellableStream(
        _ source: AsyncThrowingStream<LLMStreamEvent, Error>
    ) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { outer in
            let producer = Task {
                do {
                    for try await event in source {
                        outer.yield(event)
                    }
                    outer.finish()
                } catch {
                    outer.finish(throwing: error)
                }
            }
            let watchdog = Task { [weak self] in
                while !Task.isCancelled {
                    guard let self else { return }
                    if self.cancelled() {
                        outer.finish()
                        return
                    }
                    do {
                        try await Task.sleep(nanoseconds: 200_000_000)
                    } catch {
                        return
                    }
                }
            }
            outer.onTermination = { _ in
                producer.cancel()
                watchdog.cancel()
            }
        }
    }

    private func ask(_ messages: [ChatMessage],
                     toolsEnabled: Bool = true,
                     options: LLMRequestOptions = .default) async throws -> LLMResponse? {
        var contentBuf: [String] = []
        var reasoningBuf: [String] = []
        var calls: [ToolCall] = []
        var usage: [String: Int] = [:]
        var rawBuf = ""
        var ttfb: Date?
        var lastEmit: Date?
        var liveEst = 0
        var attempt = 0
        let t0 = Date()
        var cancelled = false
        var seenDone = false
        var streamFinishReason: LLMStreamEvent.FinishReason?
        let toolSchemas = toolsEnabled ? schemas() : []

        while true {
            // 新一轮正文流开始前让 UI 丢弃上一轮的流式正文：完成度不足的返工
            // （finish/reask/retry/outcome_review 等 continue）会连续多次生成正文，
            // 若不重置，每轮都会累加进同一气泡，最终把几次质量差的尝试一起展示。
            // 思考区（reasoning）不重置，保留完整推理轨迹。
            callbacks.onContentReset()
            contentBuf = []
            reasoningBuf = []
            calls = []
            usage = [:]
            rawBuf = ""
            ttfb = nil
            lastEmit = nil
            liveEst = 0
            seenDone = false
            truncated = false
            // 重试时清空上一轮的结构化终止原因，避免放宽重试条件后
            // 把旧的 stopReason 写进新事件的 trace。
            streamFinishReason = nil
            var gotAny = false
            do {
                // 只在有实际覆盖（关闭 thinking / isolated）时走 options 通道：
                // 默认调用保持原 3 参路径，后端重载选择与 KV 复用行为不变。
                let baseStream: AsyncThrowingStream<LLMStreamEvent, Error>
                if options != .default, let streamWithOptions = runtime.streamWithOptions {
                    baseStream = streamWithOptions(messages, toolSchemas,
                                                   config.temperature, options)
                } else {
                    baseStream = runtime.stream(messages, toolSchemas, config.temperature)
                }
                let stream = cancellableStream(baseStream)
                // 模型若把注入的锚点提示（### [WORKING MEMORY] / ### [PLAN]）原样
                // 复述，从标记出现起把后续内容转进思考区，不让它进对话气泡。
                var inAnchorEcho = false
                var anchorTail = ""
                for try await event in stream {
                    gotAny = true
                    if self.cancelled() {
                        cancelled = true
                        break
                    }
                    let now = Date()
                    if ttfb == nil {
                        ttfb = now
                        // 首字节延迟是「每句回复很慢」最直接的量化指标：
                        // 包含发送前的后台等待之外的全部 LLM 侧耗时。
                        AgentLog.info("[ttfb] 首字节 \(Int(now.timeIntervalSince(t0) * 1000))ms "
                            + "kind=\(event.kind) attempt=\(attempt) "
                            + "messages=\(messages.count) tools=\(toolSchemas.count)")
                    }
                    switch event.kind {
                    case .content:
                        // contentBuf 累积完整响应文本（判定用），回调则按锚点复述分流：
                        // 模型复述注入的 ### [WORKING MEMORY] / ### [PLAN] 时，从标记起
                        // 转进思考区，不让内部协议进对话气泡。
                        contentBuf.append(event.content)
                        let probe = anchorTail + event.content
                        if inAnchorEcho {
                            callbacks.onReasoning(event.content)
                        } else {
                            let markers = ["### [WORKING MEMORY]", "###[WORKING MEMORY]",
                                           "### [PLAN]", "###[PLAN]"]
                            if let hit = markers.first(where: { probe.contains($0) }),
                               let idx = probe.range(of: hit)?.lowerBound {
                                inAnchorEcho = true
                                anchorTail = ""
                                let before = String(probe[..<idx])
                                if !before.isEmpty { callbacks.onContent(before) }
                                let echo = String(probe[idx...])
                                if !echo.isEmpty { callbacks.onReasoning(echo) }
                            } else {
                                // 保留可能构成标记前缀的尾部（如 "### [WORK..."），
                                // 避免标记被拆到两个 chunk 时漏判。
                                let keep = Self.anchorPrefixSuffixLength(probe)
                                let emit = String(probe.dropLast(keep))
                                anchorTail = String(probe.suffix(keep))
                                if !emit.isEmpty { callbacks.onContent(emit) }
                            }
                        }
                        liveEst += TokenEstimator.estimate(event.content)
                    case .reasoning:
                        reasoningBuf.append(event.content)
                        callbacks.onReasoning(event.content)
                        liveEst += TokenEstimator.estimate(event.content)
                    case .done:
                        seenDone = true
                        calls = event.toolCalls
                        usage = event.usage
                        rawBuf = event.rawContent
                        truncated = event.truncated
                        streamFinishReason = event.finishReason
                        continue
                    }
                    if lastEmit == nil {
                        lastEmit = now
                    } else if liveEst > 0, let last = lastEmit,
                              now.timeIntervalSince(last) >= 0.3 {
                        let elapsed = max(now.timeIntervalSince(ttfb ?? t0), 1e-6)
                        callbacks.onTokenSpeed(totalTokens + liveEst,
                                               Double(liveEst) / elapsed)
                        lastEmit = now
                    }
                }
                // 流结束：暂存的标记前缀若未构成完整锚点，还原为正文显示。
                if !anchorTail.isEmpty && !inAnchorEcho {
                    callbacks.onContent(anchorTail)
                }
                break
            } catch {
                // 只有「一个 chunk 都没收到」才重试：已吐过内容的流重试会拼接两段输出。
                if self.cancelled() || Task.isCancelled {
                    return nil
                }
                if gotAny || attempt >= maxLLMRetries { throw error }
                let msg = describe(error)
                if isContextError(msg) { throw error }
                if KernelRegex.search("HTTP 4\\d\\d", msg) {
                    // 4xx 默认视为永久错误（参数/鉴权问题重试无意义）；
                    // 但 408 请求超时、429 限流是瞬时错误，必须给退避重试机会，
                    // 否则 API 提供方高峰期限流会直接让整轮 exitReason=.error。
                    guard Self.isTransientHTTPStatus(msg) else { throw error }
                }
                attempt += 1
                let base = Self.isRateLimitedHTTP(msg)
                    ? llmRetryBaseDelay * 2 : llmRetryBaseDelay
                let delay = base * pow(2.0, Double(attempt - 1))
                log("[kernel] LLM 首字节前失败，\(String(format: "%.1f", delay))s 后重试 (\(attempt)): \(msg)")
                if self.cancelled() { return nil }
                // 分段休眠并轮询取消，避免用户点了取消还要干等。
                var slept = 0.0
                while slept < delay {
                    if self.cancelled() || Task.isCancelled { return nil }
                    do {
                        try await Task.sleep(
                            nanoseconds: UInt64(min(0.1, delay - slept) * 1_000_000_000)
                        )
                    } catch {
                        return nil
                    }
                    slept += 0.1
                }
            }
        }

        // 看门狗可能已因取消而结束流（此时循环正常退出），统一在这里判定。
        if cancelled || self.cancelled() || Task.isCancelled { return nil }
        // 模型可能跳过 <think> 起始标签、直接输出思考再以 </think> 收尾：
        // 这段内容不能进正文，否则会写入 transcript 并污染下一轮上下文。
        let stray = splitStrayThinking(contentBuf.joined())
        let text = stray.content
        let reasoningText = reasoningBuf.joined() + stray.reasoning
        if !seenDone && (!text.isEmpty || !reasoningText.isEmpty) {
            log("[agent] warning: LLM stream ended without 'done' event")
        }

        if !usage.isEmpty {
            callbacks.onUsage(usage)
            let apiReasoning = usage["reasoning_tokens"] ?? 0
            let estReasoning = TokenEstimator.estimate(reasoningText)
            let apiTotal = usage["total_tokens"] ?? 0
            // API 的 total 可信（含 reasoning）时才直接用；否则补上估算值。
            if apiReasoning > 0 || reasoningText.isEmpty {
                totalTokens += apiTotal
            } else {
                totalTokens += apiTotal + estReasoning
            }
        }
        // tps 用服务上报值（生成循环内计时），不再由 Kernel 用 completion/首字节间隔
        // 现算——短回复整段一个 chunk 到达时分母趋 0 会把速率放大到几万。
        callbacks.onTokenSpeed(totalTokens, Self.tokenSpeed(from: usage))

        let toolCalls = calls.map(toolCallWithID)
        AgentTrace.record(turn: turnsUsed, phase: "llm",
                          durationSeconds: Date().timeIntervalSince(t0),
                          tokensIn: usage["prompt_tokens"] ?? 0,
                          tokensOut: usage["completion_tokens"] ?? 0,
                          stopReason: streamFinishReason?.rawValue,
                          detail: "calls=\(toolCalls.count) truncated=\(truncated)")
        return LLMResponse(
            content: text,
            reasoning: reasoningText,
            toolCalls: toolCalls,
            usage: usage,
            summary: text.isEmpty ? "" : l2Summary(text, toolNames: toolCalls.map(\.name)),
            rawContent: rawBuf,
            truncated: truncated,
            finishReason: streamFinishReason
        )
    }

    /// 部分本地模型不发 id；没有 id 就无法把 tool 结果关联回去。
    /// 前缀必须区别于模型常见的 "call_1"，否则同一轮内可能撞 id。
    private func toolCallWithID(_ raw: ToolCall) -> ToolCall {
        guard raw.id.isEmpty else { return raw }
        toolCallCounter += 1
        var copy = raw
        copy.id = "kcall_\(toolCallCounter)"
        return copy
    }

    /// 解码速率取值（UI 展示用）：直接用服务在生成循环内算好的
    /// `tokens_per_second`（MLX/VLM/GGUF/ONNX 均上报）。Kernel 侧曾按
    /// `completion_tokens / (流结束 − 首字节)` 现算：短回复整段在一个 chunk 里
    /// 到达时首字节≈结束，分母趋 0，tps 被放大到几万（实测 46579.6）。
    /// 远端 OpenAI 兼容后端不上报该字段，此时返回 0（UI 不展示速率）。
    static func tokenSpeed(from usage: [String: Int]) -> Double {
        Double(max(0, usage["tokens_per_second"] ?? 0))
    }

    // MARK: ACT：RAG 工具结果进历史前的收紧

    /// RAG 工具结果进历史 / KV 前缀前的纯函数收紧：保留最相关头部、丢弃尾部，
    /// 避免 bulky 大返回把历史撑大、拖慢后续每轮生成。仅 `rag_tools`（合并后的
    /// 知识库工具）结果收紧；`limit <= 0`、或内容未超限时原样返回。
    static func trimRagHistory(_ name: String, _ content: String, limit: Int,
                               query: String = "") -> String {
        guard limit > 0, name == "rag_tools", content.count > limit else {
            return content
        }
        // outline（单文档概览：全书摘要 + 章节目录）不是切片列表，不能用
        // 下面的「核心句提取」——那会把全书摘要压成几句碎片甚至清空（实测
        // 3073 字压到 131 字），用户问「总结全书」时模型反而拿不到摘要。
        // 走专用分支：按 query 意图优先保留全书摘要或匹配章节的摘要原文。
        if content.contains("章节摘要进度:") || content.contains("全书摘要:") {
            return trimOutlineHistory(content, limit: limit, query: query)
        }
        // RAG 结果回灌给模型前，不再 prefix 截断（只覆盖前面几个切片），
        // 而是对「每个切片」提取核心观点句后全部保留：覆盖所有返回切片，
        // 且无论原文多长，核心句集合长度恒定，不会让模型输出变慢。
        var sections: [(header: String, text: String)] = []
        var currentHeader = ""
        var currentLines: [String] = []
        func flush() {
            if currentHeader.isEmpty && currentLines.isEmpty { return }
            sections.append((currentHeader, currentLines.joined(separator: "\n")))
            currentHeader = ""
            currentLines = []
        }
        for line in content.split(separator: "\n", omittingEmptySubsequences: false) {
            let s = String(line)
            if s.hasPrefix("### [") {
                flush()
                currentHeader = s
            } else {
                currentLines.append(s)
            }
        }
        flush()

        // 无句末标点的超长单句（如 5000 个相同字符）：核心句提取无从压缩，
        // 退回原 prefix 截断语义，避免核心句=原文让 limit 保护失效。
        if CoreOpinionExtractor.splitSentences(content).count <= 1 {
            return String(content.prefix(limit))
                + "\n…[RAG 结果已截断至 \(limit) 字符，原始 \(content.count) 字符]"
        }

        // 自适应降级：先每路 top10；仍超预算就把句子数减半（每路 top5 → top3）再试。
        // 用「含 footer 的完整文本」判断，避免估算偏差导致该降级时没降级。
        var usedTopN = CoreOpinionExtractor.perMethodTopN
        var compressed = ""
        var out: [String] = []
        func footerText(_ topN: Int) -> String {
            "\n[RAG 全部切片已提取核心句（共 \(sections.count) 段，每路 top\(topN)），"
                + "原始 \(content.count) 字符]"
        }
        while true {
            out = []
            if sections.isEmpty {
                out.append(CoreOpinionExtractor.compressed(content, topN: usedTopN))
            } else {
                for section in sections {
                    let core = CoreOpinionExtractor.compressed(section.text, topN: usedTopN)
                    out.append(section.header)
                    out.append(core.isEmpty ? section.text : core)
                }
            }
            compressed = out.joined(separator: "\n")
            if compressed.count + footerText(usedTopN).count <= limit || usedTopN <= 3 { break }
            usedTopN = max(3, usedTopN / 2)  // 10 → 5 → 3 下限
        }
        // 含 footer 后仍超预算 → 走下面的按切片均分兜底。
        guard compressed.count + footerText(usedTopN).count <= limit else {
            // 极端情况：核心句仍超限 → 按切片均分预算，保证每个切片的标题和
            // 至少一条核心句都保留（不能因长度预算又退化成"只覆盖前几个切片"）。
            let marker = "\n[RAG 全部切片已提取核心句"
            let body = compressed.components(separatedBy: marker).first ?? compressed
            let blocks = body.components(separatedBy: "### [").dropFirst().map { "### [" + $0 }
            let footerBudget = 120
            // 标题约 30~40 字；预算紧时每片正文可低至 1 句（标题必须保留）。
            let perBlock = max(0, (limit - footerBudget) / max(1, blocks.count) - 45)
            var kept: [String] = []
            for block in blocks {
                let lines = block.split(separator: "\n").map(String.init)
                guard let header = lines.first else { continue }
                var text = ""
                for line in lines.dropFirst() {
                    if text.count + line.count + 1 <= perBlock {
                        text += (text.isEmpty ? "" : "\n") + line
                    } else { break }
                }
                kept.append(header + (text.isEmpty ? "\n（内容超预算，详见引用）" : "\n" + text))
            }
            return kept.joined(separator: "\n")
                + "\n[RAG 全部 \(blocks.count) 切片已提取核心句（每路 top\(usedTopN)，按预算每片限 \(perBlock) 字符）；原始 \(content.count) 字符]"
        }
        return compressed
            + "\n[RAG 全部切片已提取核心句（共 \(sections.count) 段，每路 top\(usedTopN)），"
            + "原始 \(content.count) 字符]"
    }

    /// outline（单文档概览）专用收紧：按用户意图分层保留材料原文。
    /// 优先级（始终尽量掌握章节目录，便于后续按标题 search 具体分片）：
    /// - 命中章节：头 → 命中章节摘要原文 → 章节目录骨架 → 全书摘要 → 其他；
    /// - 未命中：头 → 章节目录骨架 → 全书摘要 → 其他。
    /// 目录骨架只保留「缩进 + - 标题」（丢弃行内长摘要），因此即使预算紧张
    /// 也能覆盖全部章节；全书摘要质量参差时目录仍可引导后续检索。
    /// 一切内容只截断、不改写（不用切片核心句提取器），避免把摘要压成碎片。
    static func trimOutlineHistory(_ content: String, limit: Int,
                                   query: String = "") -> String {
        let lines = content.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        var header: [String] = []
        var catalog: [String] = []
        var summary: [String] = []
        var tree: [String] = []
        enum Section { case header, catalog, summary, tree }
        var section: Section = .header
        for line in lines {
            if line.hasPrefix("目录树:") {
                section = .catalog
                catalog.append(line)
            } else if line.hasPrefix("全书摘要:") || line.hasPrefix("内容概览（")
                || line.hasPrefix("内容摘要:") {
                section = .summary
                summary.append(line)
            } else if line.hasPrefix("章节结构:") {
                section = .tree
                tree.append(line)
            } else {
                switch section {
                case .header: header.append(line)
                case .catalog: catalog.append(line)
                case .summary: summary.append(line)
                case .tree: tree.append(line)
                }
            }
        }

        // 目录树是 JSON（一条 level/title 记录一行或整段一行）。预算内原样保留；
        // 超预算则解析成「- [标题]」骨架，仍保留全部章节（去掉 JSON 语法噪声）。
        func catalogSkeleton(_ raw: String) -> [String] {
            guard let data = raw.data(using: .utf8),
                  let array = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]]
            else { return [raw] }
            return array.compactMap { item -> String? in
                guard let title = item["title"] as? String, !title.isEmpty else { return nil }
                let level = (item["level"] as? Int) ?? 1
                let indent = String(repeating: "  ", count: max(0, min(level - 1, 5)))
                return "\(indent)- [\(title)]"
            }
        }
        let catalogHeader = catalog.first(where: { $0.hasPrefix("目录树:") })
        let catalogBody = catalog.filter { !$0.hasPrefix("目录树:") }
        let catalogRaw = catalogBody.joined(separator: "\n")
        var catalogLines = catalogBody
        var catalogIsSkeleton = false
        if !catalogRaw.isEmpty {
            let cost = catalogBody.reduce(0) { $0 + $1.count + 1 }
            if cost > limit {
                catalogLines = catalogSkeleton(catalogRaw)
                catalogIsSkeleton = true
            }
        }

        // 意图判定与章节匹配。章节行形如 "- [标题] 摘要" 或 "- 标题"。
        let wholeBookMarkers = ["全书", "整本", "总结", "概括", "主要讲", "大体", "整体上",
                                "全书内容", "这本书讲", "主要介绍", "概述"]
        let wantsWholeBook = wholeBookMarkers.contains { query.contains($0) }
        let stopWords = ["主要", "讲什么", "讲些", "是什么", "介绍一下", "关于", "内容",
                         "章节", "哪一章", "请", "的", "了", "？", "?", "。", "，", ","]
        var keywords = [String]()
        if !wantsWholeBook && !query.isEmpty {
            var cleaned = query
            for word in stopWords { cleaned = cleaned.replacingOccurrences(of: word, with: " ") }
            keywords = cleaned.split(whereSeparator: { $0.isWhitespace }).map(String.init)
                .filter { $0.count >= 1 }
        }
        func chapterTitle(_ line: String) -> String {
            var t = line.trimmingCharacters(in: .whitespaces)
            while t.hasPrefix("-") || t.hasPrefix(" ") { t = String(t.dropFirst()).trimmingCharacters(in: .whitespaces) }
            if t.hasPrefix("[") { t = String(t.dropFirst()) }
            return t.components(separatedBy: "]").first ?? t
        }
        func isSummaryLine(_ line: String) -> Bool { line.contains("] ") }
        var matched: [String] = []
        var rest: [String] = []
        for line in tree where line.trimmingCharacters(in: .whitespaces).hasPrefix("-") {
            let title = chapterTitle(line)
            // 主判据：query 直接包含章节标题（最稳，章节标题通常就是主题词）；
            // 次判据：query 拆出的关键词命中标题。
            let titleHit = !title.isEmpty && query.contains(title)
            let keywordHit = keywords.contains { kw in
                title.contains(kw) || (kw.count >= 2 && line.contains(kw))
            }
            if titleHit || keywordHit { matched.append(line) } else { rest.append(line) }
        }
        let treeHeader = tree.first(where: { $0.hasPrefix("章节结构:") })
        let treeOther = tree.filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("-")
            && !$0.hasPrefix("章节结构:") }

        // 目录骨架：每条章节行只留「缩进 + - [标题]」，丢弃行内长摘要。
        // 这是「始终尽量掌握章节目录」的关键——骨架体积远小于摘要行，
        // 即使预算紧张也能覆盖全部章节标题，引导后续 search。
        func skeleton(_ line: String) -> String {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard trimmed.hasPrefix("-") else { return line }
            let indent = String(line.prefix(line.count - trimmed.count))
            if let close = trimmed.firstIndex(of: "]") {
                return indent + String(trimmed[...close])   // "- [标题]"
            }
            return line                                      // "- 标题"（本就无摘要）
        }
        let chapterLines = tree.filter { $0.trimmingCharacters(in: .whitespaces).hasPrefix("-") }
        let compactTree = chapterLines.map(skeleton)

        let mode = "目录树优先" + (catalogIsSkeleton ? "(JSON转骨架)" : "")
            + (matched.isEmpty ? "" : "，附命中章节")
        let footer = "\n[outline 已收紧：\(mode)；原始 \(content.count) 字符]"
        // 分层追加：每层能整块塞就整块塞，否则逐行塞到预算耗尽。
        // 目录树骨架与全书摘要是回答「有哪些章节/全书讲什么」的核心材料，
        // 必须优先且完整拿到预算；命中章节摘要、其它章节行只能用剩余额度。
        // 默认 4000 预算下实测全部索引文档的「目录骨架 + 全书摘要」合计
        // 最大 3613 字符，可完整容纳；仅单块自身超预算时才截尾兜底。
        var out: [String] = []
        var budget = max(0, limit - footer.count)
        /// `maxCost` 限制本层最多可花的总额度（留给后面层的预留空间）；nil 表示用满 budget。
        func appendLayer(_ layer: [String], truncatingTail: Bool = false,
                         maxCost: Int? = nil) {
            guard budget > 0 else { return }
            let ceiling = maxCost.map { min($0, budget) } ?? budget
            var spent = 0
            for line in layer {
                let cost = line.count + 1
                if spent + cost <= ceiling {
                    out.append(line)
                    budget -= cost
                    spent += cost
                } else if truncatingTail {
                    let room = ceiling - spent - 1
                    if room > 24 {
                        out.append(String(line.prefix(room))
                            + "…[已截断，原始 \(content.count) 字符]")
                        budget -= room + 1
                    }
                    break
                } else {
                    break
                }
            }
        }
        appendLayer(header)
        // ① 目录树优先且完整：预算内原样塞 JSON；超预算已降级为骨架，
        // 用 maxCost 限制其额度并给全书摘要留出空间，避免把摘要饿死。
        if let catalogHeader { appendLayer([catalogHeader]) }
        let summaryCost = summary.reduce(0) { $0 + $1.count + 1 }
        let reservedForSummary = min(summaryCost, budget / 2)
        appendLayer(catalogLines,
                    maxCost: catalogIsSkeleton ? max(0, budget - reservedForSummary) : nil)

        // ② 全书摘要：预留额度内完整保留，异常超长才截尾。
        appendLayer(summary, truncatingTail: true)

        // ③ 混排章节树：目录树已给出全部标题，这里只补「有摘要的行」；
        // 纯标题骨架行是冗余，跳过以免重复占预算。命中章节优先，其余带摘要行随后。
        let catalogCoversAllTitles = !catalogLines.isEmpty
        let matchedSet = Set(matched)
        let otherSummarized = chapterLines.filter { isSummaryLine($0) && !matchedSet.contains($0) }
        if !catalogCoversAllTitles, let treeHeader { appendLayer([treeHeader]) }
        if !matched.isEmpty { appendLayer(matched) }
        if catalogCoversAllTitles {
            appendLayer(otherSummarized)
        } else {
            appendLayer(compactTree)
            appendLayer(rest + treeOther)
        }
        let notice = budget <= 0 ? "\n…[其余内容已按预算截断]" : ""
        return out.joined(separator: "\n") + notice + footer
    }

    /// 网络工具结果进上下文前的核心句压缩：>2000 字才触发。
    /// - web_search：按「N. 标题 / URL / 摘要」分段，标题与 URL 原样保留（模型要用 URL
    ///   调 web_scan），只对摘要提取核心句。
    /// - web_scan：网页正文整段提取核心句（标题/元信息行原样保留）。
    static func trimWebHistory(_ name: String, _ content: String,
                               threshold: Int = 2_000) -> String {
        // 用户约定：超过 threshold（默认 2000 字）就压缩，与预算 limit 无关。
        guard (name == "web_search" || name == "web_scan"),
              content.count > threshold else { return content }

        if name == "web_search" {
            var out: [String] = []
            var current: [String] = []
            func flush() {
                guard !current.isEmpty else { return }
                // 首行「N. 标题」、URL 行原样；其余（摘要等）合并提取核心句。
                let head = current.prefix(2)
                let rest = current.dropFirst(2).joined(separator: " ")
                var body = rest
                if rest.count > threshold / 4 {
                    let core = CoreOpinionExtractor.compressed(rest, topN: 5)
                    if !core.isEmpty { body = core }
                }
                out.append((head + [body]).joined(separator: "\n"))
                current = []
            }
            for line in content.split(separator: "\n", omittingEmptySubsequences: false) {
                let s = String(line)
                let numbered = s.range(of: #"^\d+\. "#, options: .regularExpression) != nil
                if numbered { flush() }
                current.append(s)
            }
            flush()
            let result = out.joined(separator: "\n")
            return result.count < content.count
                ? result + "\n[web_search 摘要已提取核心句，原始 \(content.count) 字符]"
                : content
        }

        // web_scan：保留开头连续的非空元信息行（标题/URL/状态），遇空行后是正文。
        let lines = content.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        let metaCount = min(6, lines.firstIndex(where: { $0.isEmpty }) ?? lines.count)
        let meta = Array(lines.prefix(metaCount))
        let body = Array(lines.dropFirst(metaCount)).joined(separator: "\n")
        guard body.count > threshold else { return content }
        let core = CoreOpinionExtractor.compressed(body, topN: CoreOpinionExtractor.perMethodTopN)
        guard !core.isEmpty else { return content }
        let result = (meta + [core]).joined(separator: "\n")
        return result.count < content.count
            ? result + "\n[web_scan 正文已提取核心句，原始 \(content.count) 字符]"
            : content
    }

    // MARK: ACT：工具结果 → StepOutcome（L1 裁剪在这里发生）

    private func toOutcomes(_ toolCalls: [ToolCall],
                            _ rawResults: [ToolResult]) -> [StepOutcome] {
        let n = max(1, toolCalls.count)
        // B：按本折叠段内剩余轮数均摊硬余量，预算前移到工具结果产出时，
        // 让段内累计 raw 不越顶 → 不滑窗 / 不提前折叠 → KV 前缀只追加。
        let turn = max(1, session.currentTurn)
        let period = max(1, consolidateEvery)
        let segmentLeft = max(1, period - ((turn - 1) % period))
        let maxChars = budget.remainingForTool(n, maxChars: maxToolChars,
                                               reserveTurns: segmentLeft)
        var out: [StepOutcome] = []
        for (tc, res) in zip(toolCalls, rawResults) {
            // 只有门控**成功**才允许触发后续经验蒸馏。门控失败（如当前轮数 <5）
            // 返回 .fail，若仍置位就等于绕过「短任务不许碰长期记忆」的约束。
            if tc.name == "start_long_term_update", res.success {
                distillRequested = true
            }
            // 已处理结果仍要纳入 `remainingForTool` 的段内动态预算：否则一份
            // 20k+ 结构化原文会原样计入 RAW 区，越顶后 `Session.windows()` 丢旧轮、
            // 提前折叠 / CONSOLIDATE 触发 invalidateKV，KV 前缀复用被打断。
            // `fitToBudget` 只裁正文，保住 exit_code / log_id / hint 外壳与省略标记，
            // 也不会像 l1Trim 那样剥掉日志里的 `<...>` 原文。
            if res.contextProcessed {
                let captured = l0Capture(res.toMessage(),
                                         hardCap: ShellOutputProcessor.l0ExemptCap)
                out.append(Self.outcome(
                    data: ShellOutputProcessor.fitToBudget(captured, maxChars: maxChars),
                    result: res))
                continue
            }
            // L0：先兜住病态长度；L1：再按 RAW 区余额裁到真正要注入的长度。
            let rawText = res.toMessage()
            let isSpillRead = Self.isSpillReadCall(tc)
            // 模型选定的技能 SKILL.md 必须完整注入，不裁剪、不落 spill：
            // 技能正文是执行协议的步骤来源，截断会让模型拿到半份流程并反复回读。
            // SkillManager.readLimited 已把正文限制在 200k 字符以内，安全可控。
            if Self.isSkillLoadCall(tc), res.success {
                out.append(Self.outcome(data: rawText, result: res))
                continue
            }
            let captured = l0Capture(rawText, hardCap: l0HardCap)
            // 回读 spill 文件本身就代表「已被裁掉、需要完整注入」的那部分内容：
            // 若再按段内余量二次裁剪并二次落盘，会生成新的 spill 句柄，模型
            // 不断追读新文件（实测同一 7988 字符连读 4 轮）。这里给足预算一次
            // 返回，并跳过二次落盘，把链式回读终止在这一轮。
            let effectiveMax = isSpillRead
                ? max(maxChars, min(captured.count, ToolOutputSpill.maxSpillChars))
                : maxChars
            let data = l1Trim(captured, maxChars: effectiveMax)
            // 非 shell/code 工具被裁掉的部分没有 log_id 可回查，而「原样重调」
            // 又会被 successSigs 拦掉 —— 模型只剩残缺正文。完整原文落盘并给出
            // 回读尾注（渲染在数据边界之外），把死路变成一次 file_tools(read)。
            // 落盘失败或裁掉的内容太少时返回 nil，行为与改动前一致。
            if res.success, !isSpillRead,
               let note = ToolOutputSpill.noteIfTruncated(
                   name: tc.name, raw: rawText, trimmed: data,
                   workspace: config.workspace) {
                spillNotesBySig[callSig(tc)] = note
                if let gs = goalSig(tc) { goalSpillNotes[gs] = note }
            }
            out.append(Self.outcome(data: data, result: res))
        }
        return out
    }

    /// 工具结果 → 自动机下一步。`"\n"` 是「本轮继续」的哨兵；工具若显式要求
    /// 中断（`ToolResult.shouldExit`）必须透传，否则 `outcomes.contains {
    /// $0.shouldExit }` 恒为 false，中断信号被吞掉、自动机会继续空转。
    static func outcome(data: String, result: ToolResult) -> StepOutcome {
        StepOutcome(data: data,
                    nextPrompt: result.shouldExit ? nil : "\n",
                    shouldExit: result.shouldExit)
    }

    // MARK: ACT：失败记账与自动恢复提示

    private struct FailureBatch {
        var failed: [(name: String, error: String)] = []
        var repeats: [(name: String, error: String)] = []
        var planMutated = false
    }

    private func resultOK(_ res: ToolResult) -> (Bool, String) {
        if res.success { return (true, "") }
        let err = res.error.isEmpty ? "未知错误" : String(res.error.prefix(300))
        return (false, err)
    }

    private func callSig(_ tc: ToolCall) -> String {
        let args = JSONValue.object(tc.arguments).jsonString()
        return "\(tc.name)::\(String(args.prefix(500)))"
    }

    /// 是否为技能加载调用（`skill_tools(op="load")`）。
    static func isSkillLoadCall(_ tc: ToolCall) -> Bool {
        guard tc.name == "skill_tools" else { return false }
        return (tc.arguments["op"]?.stringValue ?? "") == "load"
    }

    /// 是否为回读内核 spill 落盘文件的 `file_tools(op="read")` 调用。
    /// 回读是裁剪链路的最后一环，不得再次裁剪/落盘，否则形成链式 spill。
    private static func isSpillReadCall(_ tc: ToolCall) -> Bool {
        guard tc.name == "file_tools",
              (tc.arguments["op"]?.stringValue ?? "").lowercased() == "read" else {
            return false
        }
        let path = (tc.arguments["path"]?.stringValue ?? "")
            .replacingOccurrences(of: "\\", with: "/")
        let marker = ToolOutputSpill.directoryName + "/"
        return path.contains(marker)
    }

    /// 「同一目标」签名：用于重复/空转拦截，忽略不影响目标的分页细节。
    ///
    /// `callSig` 把完整参数算进去，模型只要把 `file_tools(read)` 的 `limit` 从
    /// 50→100→200 逐次改动，就能绕过 successSigs / 重复检测，围绕同一个 spill
    /// 文件绕圈十余轮（实测日志）。这里对「读类」工具按目标归一：
    /// - `file_tools(op=read)`：目标 = path + offset（去掉 limit；offset 变是合法翻页）
    /// - `web_scan`：目标 = url；`web_search`：目标 = query
    /// - `rag_tools(op=search)`：目标 = query（outline/status 是控制类，不走本签名）
    /// 其它工具没有安全的归一规则，返回 nil 表示只能用严格 `callSig`。
    private func goalSig(_ tc: ToolCall) -> String? {
        switch tc.name {
        case "file_tools":
            let op = (tc.arguments["op"]?.stringValue ?? "").lowercased()
            guard op == "read" else { return nil }
            let path = tc.arguments["path"]?.stringValue ?? ""
            // offset 不同是合法翻页，必须保留；limit 是「这一次读多少」，
            // 只改 limit 从头重读属于绕圈，归一掉。
            let offset = tc.arguments["offset"]?.intValue ?? 0
            return "file_tools::read::\(path)::offset=\(offset)"
        case "web_scan":
            let url = tc.arguments["url"]?.stringValue ?? ""
            return url.isEmpty ? nil : "web_scan::\(url)"
        case "web_search":
            let query = tc.arguments["query"]?.stringValue ?? ""
            return query.isEmpty ? nil : "web_search::\(query)"
        case "rag_tools":
            let op = tc.arguments["op"]?.stringValue ?? ""
            guard op == "search",
                  let query = tc.arguments["query"]?.stringValue, !query.isEmpty else { return nil }
            return "rag_tools::search::\(query)"
        default:
            return nil
        }
    }

    /// 重复/空转判定用的签名：有目标归一用 goalSig，否则退回严格 callSig。
    private func dedupSig(_ tc: ToolCall) -> String { goalSig(tc) ?? callSig(tc) }

    /// update_plan(create) 的「计划签名」：goal + steps 全文（标题/状态/备注）。
    /// 只有签名完全一致才算「重建同一个计划」；模型按决策门建议修订了步骤
    /// 则签名不同，放行，避免误伤合理的计划修订。
    static func planCreateSignature(_ tc: ToolCall) -> String? {
        guard tc.name == "update_plan",
              tc.arguments["op"]?.stringValue == "create",
              let goal = tc.arguments["goal"]?.stringValue, !goal.isEmpty else { return nil }
        let steps = tc.arguments["steps"]?.arrayValue ?? []
        let body = steps.map { step -> String in
            guard let obj = step.objectValue else { return step.jsonString() }
            let title = obj["title"]?.stringValue ?? ""
            let status = obj["status"]?.stringValue ?? ""
            let note = obj["note"]?.stringValue ?? ""
            return "\(title)|\(status)|\(note)"
        }.joined(separator: ";;")
        return "goal=\(goal);steps=\(body)"
    }

    private func trackFailures(_ toolCalls: [ToolCall],
                               _ rawResults: [ToolResult]) -> FailureBatch {
        var batch = FailureBatch()
        for (tc, res) in zip(toolCalls, rawResults) {
            let (ok, err) = resultOK(res)
            if tc.name == "update_plan" {
                if ok { batch.planMutated = true }
                continue
            }
            if ok { continue }
            // 用户取消 / 需要用户介入的结果不是工具能力失败：不计入
            // failStreak、失败签名与“换方案”恢复提示，避免旧取消污染后续轮。
            if res.errorKind == .needsUser { continue }
            batch.failed.append((tc.name, err))
            failStreak += 1
            failedTotal += 1
            lastFail = ToolFailure(name: tc.name, error: err)
            stepFails += 1
            // 结构化错误分类进入失败账本/trace：离线可按「可重试/参数
            // 错误/超时但副作用未知」统计；不改变注入模型的错误文本，
            // 保持既有恢复提示行为稳定。
            if let kind = res.errorKind {
                AgentTrace.record(turn: turnsUsed, phase: "tool_failure_kind",
                                  detail: "name=\(tc.name) kind=\(kind.rawValue)")
            }
            let sig = callSig(tc)
            if failSigs.contains(sig) {
                batch.repeats.append((tc.name, err))
            }
            failSigs.append(sig)
            if failSigs.count > maxFailSigs {
                failSigs.removeFirst(failSigs.count - maxFailSigs)
            }
        }
        if batch.failed.isEmpty {
            failStreak = 0
        }
        if batch.planMutated {
            stepFails = 0
        }
        return batch
    }

    private func recoveryHints(_ toolCalls: [ToolCall], _ rawResults: [ToolResult],
                               batch: FailureBatch,
                               stepFailsBefore: Int) -> [String] {
        var hints: [String] = []
        if let repeatFailure = batch.repeats.first {
            hints.append("""
            [System] 检测到与之前完全相同的失败调用：`\(repeatFailure.name)`（错误：\(String(repeatFailure.error.prefix(160)))）。原样重试不会改变结果，禁止重复。请换参数/换工具/换思路；或用 code_run 写诊断脚本定位根因；确认此路不通后，把对应计划步骤标记 blocked 并继续后续步骤。
            """)
        } else if failStreak >= 2 {
            let failure = lastFail ?? ToolFailure(name: "", error: "")
            let tried = triedApproaches()
            hints.append("""
            [System] 已连续失败 \(failStreak) 次（最近：\(failure.name) → \(String(failure.error.prefix(200)))。已试过且失败的方案：\(tried.isEmpty ? "（无记录）" : tried)。
            不要停下来问用户是否继续——请依据错误信息自动修复：先读完整错误定位原因，再换一种**没试过**的方法重试（不同工具/不同参数/先用 code_run 写最小诊断脚本验证假设）。同一思路只允许试一次。
            """)
        } else if let failure = batch.failed.first {
            // 首次失败也必须是「换方案」而不是「原样重发 / 停下报告」。
            hints.append("""
            [System] 工具 `\(failure.name)` 调用失败：\(String(failure.error.prefix(200)))。请**先完整读完错误**，判定是参数错误 / 路径不存在 / 权限 / 依赖缺失 / 语法错误 / 网络不可达 中的哪一类，然后换一种方法达成同一步骤的目标（换工具、换参数，或先用 code_run 写最小诊断脚本验证假设）。不要原样重发同一个调用，不要停下来向用户报告失败——失败是给你定位用的信号，不是停车的理由。
            """)
        }
        if prematureBlock(toolCalls, rawResults, stepFailsBefore: stepFailsBefore) {
            hints.append("""
            [System] 步骤刚被标记 blocked，但本步骤至今只失败了 \(stepFailsBefore) 次——尝试不够。请先用 update_plan 把它恢复 doing，再依据上面的错误信息换**没试过**的方案重试（至少 3 种不同方法）；只有多种方法都确认不可行后，才标记 blocked 并写明原因，然后继续后续步骤。不要向用户确认「是否继续」。
            """)
        }
        return hints
    }

    private func prematureBlock(_ toolCalls: [ToolCall], _ rawResults: [ToolResult],
                                stepFailsBefore: Int) -> Bool {
        if blockNudge >= blockNudgeMax { return false }
        if stepFailsBefore >= minAttemptsBeforeBlock { return false }
        for (tc, res) in zip(toolCalls, rawResults) {
            if tc.name != "update_plan" { continue }
            if (tc.arguments["status"]?.stringValue ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased() != "blocked" { continue }
            if resultOK(res).0 {
                blockNudge += 1
                return true
            }
        }
        return false
    }

    private func triedApproaches(limit: Int = 5) -> String {
        var seen: [String] = []
        for sig in failSigs {
            let parts = sig.components(separatedBy: "::")
            let name = parts.first ?? ""
            if name.isEmpty { continue }
            let args = String(parts.dropFirst().joined(separator: "::").prefix(60))
                .replacingOccurrences(of: "\n", with: " ")
            let item = args.isEmpty ? name : "\(name)(\(args))"
            if !seen.contains(item) { seen.append(item) }
        }
        return seen.suffix(limit).joined(separator: "； ")
    }

    // MARK: 无工具调用时的判定

    private func isSimpleInput(_ userInput: String) -> Bool {
        let text = userInput.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return true }
        if text.count > 60 { return false }
        return !isMultistep(text)
    }

    /// 用户是否在问「知识库里有什么」：这类问题应走 `rag_tools(op="status")`。
    static func looksLikeKnowledgeBaseQuestion(_ userInput: String) -> Bool {
        let text = userInput.lowercased()
        let markers = ["知识库", "knowledge base", "文档库", "向量库", "知识图谱", "rag_tools"]
        return markers.contains { text.contains($0) }
    }

    /// 问「某本书/文档讲什么」：问句不含「知识库」字样，但本质是从已索引文档
    /// 提取内容，不属于需要联网的实时信息。这类问句禁止在 RAG 有结果时转 web_search。
    static func looksLikeDocumentContentQuestion(_ text: String) -> Bool {
        let lower = text.lowercased()
        let contentMarkers = ["讲什么", "主要内容", "主要讲", "概述", "简介", "写了什么",
                              "说的是什么", "讲的内容", "什么内容", "总结", "介绍"]
        guard contentMarkers.contains(where: { lower.contains($0) }) else { return false }
        // 带明确联网词时仍允许联网（用户主动要实时/外部信息）。
        let webMarkers = ["网址", "链接", "最新", "实时", "今天", "网页", "http"]
        return !webMarkers.contains(where: { lower.contains($0) })
    }

    /// 本次请求里是否已有成功的 RAG 检索结果（历史 turns 的 toolResults）。
    private func hasSuccessfulRagResult() -> Bool {
        session.turns.contains { turn in
            turn.toolResults.contains { result in
                result.name == "rag_tools"
                    && !result.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    && !result.content.hasPrefix("ERROR")
                    && !result.content.contains("success=false")
            }
        }
    }

    /// 本次请求里是否已有成功的检索类结果（RAG / web_search / web_scan）。
    /// 供「拒绝跳过检索步骤」硬护栏判断材料是否已就位。
    private func hasSuccessfulRetrievalResult() -> Bool {
        session.turns.contains { turn in
            turn.toolResults.contains { result in
                guard ["rag_tools", "web_search", "web_scan"].contains(result.name) else { return false }
                let content = result.content.trimmingCharacters(in: .whitespacesAndNewlines)
                return !content.isEmpty
                    && !result.content.hasPrefix("ERROR")
                    && !result.content.contains("success=false")
            }
        }
    }

    /// 已成功获取的工具结果概要（每条取工具名 + 前 120 字），供计划评审的
    /// `stepNecessary(context:)` 判断信息获取类步骤是否已有对应材料。
    private func toolEvidenceSummary(limit: Int = 600) -> String {
        var parts: [String] = []
        var total = 0
        outer: for turn in session.turns {
            for result in turn.toolResults {
                guard result.name != "update_plan",
                      !result.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                      !result.content.hasPrefix("ERROR"),
                      !result.content.contains("success=false") else { continue }
                let flat = result.content.replacingOccurrences(of: "\n", with: " ")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                let line = "- \(result.name): \(String(flat.prefix(120)))"
                if total + line.count > limit { break outer }
                parts.append(line)
                total += line.count
            }
        }
        return parts.isEmpty ? "" : parts.joined(separator: "\n")
    }

    /// 检索/信息获取类步骤识别：标题含检索、搜索、大纲、联网等关键词。
    static func looksLikeRetrievalStep(_ title: String) -> Bool {
        let lower = title.lowercased()
        let markers = ["search", "检索", "搜索", "查询", "outline", "大纲",
                       "web_scan", "web_search", "联网", "rag", "知识库",
                       "查阅", "查找", "收集", "获取资料", "取得资料", "读文件", "读取"]
        return markers.contains { lower.contains($0) }
    }

    /// 硬护栏判定：patch 把检索类步骤标 skipped 时返回被跳过的步骤标题。
    /// step_id 缺失时 PlanTool 会把第一个状态不匹配的步骤改状态，这里按
    /// 「计划中仍有未完成检索类步骤」放宽判定——宁可多拦，不可漏拦。
    static func retrievalSkipViolation(stepID: String,
                                       titles: [(id: String, title: String)]) -> String? {
        let target = stepID.trimmingCharacters(in: .whitespacesAndNewlines)
        if !target.isEmpty {
            guard let step = titles.first(where: { $0.id == target }),
                  looksLikeRetrievalStep(step.title) else { return nil }
            return step.title
        }
        return titles.first(where: { looksLikeRetrievalStep($0.title) })?.title
    }

    /// 计划尚未落盘时（create+patch 同轮发出）从本批 create 参数里解析步骤标题。
    /// steps 兼容数组（字符串/对象）与分号/换行分隔的字符串两种写法。
    static func createStepTitles(in calls: [ToolCall]) -> [(id: String, title: String)] {
        for call in calls where call.name == "update_plan" {
            let op = (call.arguments["op"]?.stringValue ?? "").lowercased()
            let isCreate = op == "create" || (op.isEmpty && call.arguments["goal"] != nil)
            guard isCreate, let stepsValue = call.arguments["steps"] else { continue }
            let titles: [(id: String, title: String)]
            switch stepsValue {
            case .array(let items):
                titles = items.enumerated().compactMap { index, item -> (id: String, title: String)? in
                    switch item {
                    case .string(let text):
                        return text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? nil : (String(index + 1), text)
                    case .object(let object):
                        let title = object["title"]?.stringValue ?? ""
                        return title.isEmpty ? nil : (String(index + 1), title)
                    default:
                        return nil
                    }
                }
            case .string(let raw):
                titles = raw
                    .split(whereSeparator: { ";；\n，".contains($0) })
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .enumerated()
                    .compactMap { index, text in
                        text.isEmpty ? nil : (String(index + 1), text)
                    }
            default:
                titles = []
            }
            if !titles.isEmpty { return titles }
        }
        return []
    }

    /// 意图空转且已有 RAG 结果时，把「立即调用工具」这类前置步骤标 done，
    /// 避免模型被锚在 ▶ doing 反复说"先取数据"却不作答。
    private func completeStalledRagPlan() {
        guard var plan = session.getPlan() else { return }
        var changed = false
        for i in plan.steps.indices where plan.steps[i].status != "done" {
            let note = plan.steps[i].note
            if note.contains("调用工具") || note.contains("获取真实数据")
                || note.contains("检索") || note.contains("web_scan") {
                plan.steps[i].status = "done"
                changed = true
            }
        }
        if changed { session.setPlan(plan) }
    }

    /// 用户是否在问长期记忆（「你还记得…」「我之前说过…」「我的偏好」）。
    /// 弱工具调用模型会反复说「需要调用 long_memory」却发不出调用；
    /// 意图空转门据此给出可照抄参数，并在耗尽时由内核代查一次。
    static func looksLikeMemoryQuestion(_ userInput: String) -> Bool {
        let text = userInput.lowercased()
        let markers = [
            "长期记忆", "记忆", "记得", "还记得", "之前说", "以前说", "说过",
            "我的偏好", "我喜欢", "我的习惯", "我常用", "我们项目",
            "memory", "remember", "what did i", "my preference",
        ]
        return markers.contains { text.contains($0) }
    }

    /// 用户是否在问技能库（「有没有处理 PDF 的技能」「skill 里有什么」）。
    static func looksLikeSkillQuestion(_ userInput: String) -> Bool {
        let text = userInput.lowercased()
        return text.contains("技能") || text.contains("skill")
    }

    /// 把用户原话转成可安全嵌入示例 JSON 的字符串（转义反斜杠与引号）。
    static func jsonExampleString(_ value: String, limit: Int = 200) -> String {
        String(value.prefix(limit))
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
    }

    /// 回复是否只是「声明要做什么」的元陈述，而不是任务结果。
    ///
    /// 典型事故（2026-11-08「获取 cnn.com 今日新闻并总结」）：模型把
    /// system 里的 `update_plan` 协议复述成「我需要先创建任务计划……现在
    /// 开始执行第一步」，一次工具都不发；内核却把这段当成正常正文收下，
    /// `plan` 仍为空又不触发自动续跑，用户反复点「继续」只得到同样的
    /// 自我复述。只在「无工具调用 + 未做过实际工作」时调用本判定，
    /// 避免误伤正常的文字总结。
    static func looksLikeIntentOnly(_ content: String) -> Bool {
        let text = stripSummaryTags(content)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.count <= 800 else { return false }
        // 能力介绍/功能清单是正常答复：多行列表或加粗小标题 + 足够长的正文，
        // 即使列举了工具名和动作词（web_scan / 使用 / 执行）也不是「只说不做」。
        // 短元陈述（含旧事故里的编号步骤）不受影响。
        let structuredList = KernelRegex.search("(^|\\n)\\s*[-*•]\\s+\\S", text)
            || KernelRegex.search("(^|\\n)\\s*\\*\\*[^*\\n]+\\*\\*", text)
        if structuredList, text.count >= 120 { return false }
        let markers = [
            "我需要先", "我先", "让我", "接下来我", "现在我开始", "现在开始执行",
            "创建任务计划", "创建计划", "建立计划", "建立任务", "重新执行", "同步执行",
            "同步发出", "将任务分解", "制定并执行", "开始执行第一步", "立即执行第一步",
            "紧接着发出", "步骤：", "目标：", "我需要：", "请立即：",
            "执行计划", "可验证的步骤", "创建 2~7", "开始执行计划",
            "获取", "并总结", "抓取", "并总结", "查询", "并总结",
            "我将", "我打算", "计划如下", "同步执行", "重新执行工具",
            // 只说明「需要调用某工具获取」但仍不发 tool_call 的元陈述。
            "需要调用", "工具获取", "调用工具获取",
            // 虚假进度声明：模型没调工具却声称「已拿到 / 本步完成 / 可继续」，
            // 这类空转若不拦，会被当正常正文收下、反复刷屏到轮次耗尽。
            "已拿到", "已获取", "已读取", "本步完成", "证实", "推翻",
            "可继续提取", "可继续下一步", "下一步是", "我将获取", "我将抓取",
        ]
        // 通用兜底：明确点名了工具、又用了「调用/查询/读取…」这类动作词，
        // 但整段没有任何 tool_call —— 无论具体措辞如何都应算意图空转。
        let toolNames = [
            "file_tools", "web_scan", "rag_tools", "skill_tools", "long_memory",
            "memory", "shell_run", "code_run", "update_plan", "ask_user", "mcp",
        ]
        let actionVerbs = [
            "调用", "使用", "执行", "查询", "检索", "读取", "获取", "搜索",
            "扫描", "抓取", "运行",
        ]
        let mentionsTool = toolNames.contains { text.contains($0) }
        let mentionsAction = actionVerbs.contains { text.contains($0) }
        if mentionsTool && mentionsAction { return true }

        // 没有点名工具、但用「我需要先查看/让我检查」这类第一人称意图句
        // 描述下一步，同样不应作为最终答复。
        let firstPersonIntent = [
            "我需要", "我先", "让我", "我将", "接下来我", "待我", "稍后我", "正在",
        ]
        let inspectVerbs = [
            "查看", "检查", "看一下", "先看", "搜索", "检索", "查询", "读取",
            "获取", "确认", "分析", "扫描",
        ]
        if firstPersonIntent.contains(where: { text.contains($0) }),
           inspectVerbs.contains(where: { text.contains($0) }) {
            return true
        }
        return markers.filter { text.contains($0) }.count >= 2
    }

    /// 回复是否已经是一份可交付的结果（而非意图声明 / 追问 / 空话）。
    /// 仅用于「多步任务、plan 为空、尚未动手」时避免 planFinish 门把
    /// 模型第 1 轮就答对的正文作废、逼它重答 3 次（实测 4 倍墙钟）。
    /// 保守判定：必须通过元陈述排除、末尾无问号，且带明确结论标记或
    /// 结构化编号列表。
    static func looksLikeResult(_ content: String) -> Bool {
        let text = stripSummaryTags(content)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard text.count >= 12, !looksLikeIntentOnly(text) else { return false }
        let tail = String(text.suffix(120))
        guard !tail.contains("？"), !tail.contains("?") else { return false }
        let markers = ["已完成", "完成了", "结果是", "答案是", "结论", "共计",
                       "共有", "总共", "分别为", "分别是", "总计", "得到",
                       "查到", "因此", "综上"]
        if markers.contains(where: { text.contains($0) }) { return true }
        return KernelRegex.search("(^|\\n)\\s*[1-9][\\.、\\)]", text)
            && text.contains("。")
    }

    /// 成果核验反思提示：以从业 10 年的领域资深专家身份，严格审视即将交付
    /// 的结果，要求完整、有据、准确、清晰。发现不足时直接输出完善后的完整
    /// 答复（而非只列问题），充分时输出 <review>pass</review> 结束核验。
    static func expertReviewHint(round: Int, max: Int) -> String {
        """
        [System] 成果核验（第 \(round)/\(max) 轮）——请以从业 10 年的领域资深专家身份，严格审视你上一轮给出的最终答复，重点检查：
        1) 完整性：是否覆盖了用户要求的全部要点，有无遗漏；
        2) 真实性：结论是否全部来自工具返回的真实数据，而非猜测或常识脑补；
        3) 准确性：数字、路径、名称、步骤等细节是否准确，有无前后矛盾或夸大；
        4) 表达：结构是否清晰、语言是否精炼，有无冗余或答非所问。
        **直接输出结论，不要进入思考模式、不要长篇分析过程。**若发现任何不足：直接输出完善后的完整最终答复（不要只列问题清单、不要复述「作为专家我认为」这类套话、不要再调用工具）；若已经足够好、无需任何改动：只输出 <review>pass</review>。
        """
    }

    /// 从用户输入里抽出第一个可抓取的 URL（含裸域名），用于意图空转提示
    /// 给出可照抄的调用参数，以及耗尽时内核代发 `web_scan` 兜底。
    static func firstWebURL(in text: String) -> String? {
        let patterns = [
            "https?://[^\\s，。；、\"'）)]+",
            "(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\\.)+[A-Za-z]{2,}"
                + "(?::[0-9]{1,5})?(?:/[^\\s，。；、\"'）)]*)?",
        ]
        // 文件名/扩展名不是网址（「读一下 config.js」「参考 report.pdf」）。
        let nonWebTLDs: Set<String> = [
            "js", "ts", "py", "md", "json", "txt", "pdf", "swift", "cpp",
            "java", "go", "rs", "csv", "xml", "html", "css", "sh", "yml",
            "yaml", "log", "zip", "png", "jpg",
        ]
        for pattern in patterns {
            guard let match = KernelRegex.matches(
                pattern, text, options: [.caseInsensitive]).first,
                  let range = Range(match.range, in: text) else { continue }
            let candidate = String(text[range])
            let hostPart = candidate
                .replacingOccurrences(of: "https://", with: "")
                .replacingOccurrences(of: "http://", with: "")
                .split(separator: "/").first ?? ""
            let tld = String(hostPart.split(separator: ".").last ?? "").lowercased()
            if nonWebTLDs.contains(tld) { continue }
            if let url = WebURLPolicy.normalizedURLString(candidate) {
                return url
            }
        }
        return nil
    }

    /// 从用户输入里抽出第一个本地路径（绝对路径或常见扩展名文件），
    /// 用于意图空转提示给出可照抄的 `file_tools(op="read")` 参数。
    static func firstLocalPath(in text: String) -> String? {
        let extensions: Set<String> = [
            "md", "txt", "pdf", "csv", "tsv", "json", "jsonl", "yaml", "yml",
            "toml", "ini", "conf", "env", "xml", "log", "sqlite", "db",
            "swift", "py", "js", "ts", "html", "css", "sh", "sql",
            "xlsx", "xls", "docx", "pptx", "png", "jpg", "jpeg",
        ]
        let separators = CharacterSet(charactersIn:
            " \n\t\r，。；、,;:\"'“”‘’（）()[]{}<>")
        let cleaned = KernelRegex.replace("https?://[^\\s]+", in: text, with: " ",
                                          options: [.caseInsensitive])
        for raw in cleaned.components(separatedBy: separators) {
            let token = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !token.isEmpty, !token.contains("://"),
                  !token.hasPrefix("//") else { continue }
            if token.hasPrefix("/"), token.count > 1 { return token }
            guard let dot = token.lastIndex(of: ".") else { continue }
            let ext = String(token[token.index(after: dot)...]).lowercased()
            if extensions.contains(ext) { return token }
        }
        return nil
    }

    /// 核验轮是否只输出了元标记（`<review>fix</review>`、`pass`、空串），
    /// 而不是一份可交付的答复。这类输出绝不能覆盖上一轮候选。
    static func isReviewMetaOnly(_ content: String) -> Bool {
        let text = stripSummaryTags(content)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return true }
        let withoutReview = KernelRegex.replace(
            "<review>[\\s\\S]*?</review>", in: text, with: "",
            options: [.caseInsensitive])
        let residual = KernelRegex.replace(
            tagStripPattern, in: withoutReview, with: " ",
            options: [.caseInsensitive])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if residual.isEmpty { return true }
        let lower = residual.lowercased()
            .trimmingCharacters(in: CharacterSet(charactersIn: "。，.!！:："))
        return ["fix", "pass", "revise", "ok", "需要修改", "无需修改"]
            .contains(lower)
    }

    /// 核验轮模型是否判定「通过」（无需再改）。
    static func isReviewPass(_ content: String) -> Bool {
        let text = stripSummaryTags(content)
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if text.contains("<review>pass</review>") { return true }
        if text.contains("<review>pass") { return true }
        // 极短的纯 pass 声明也视为通过，避免漏判。
        return text.count < 40 && text.contains("pass")
    }

    /// 模型「声称已完成/已输出过」的元陈述，而非可交付的实质答复。
    /// 典型（2026-12-22 CNN 定时任务实测）：
    ///   「任务已完成。我已经在对话中输出了前5条 CNN 新闻的标题和链接。」
    /// 这类文本在 outcome_review 被记成 reviewCandidate 后，模型下一轮直接
    /// <review>pass</review> 就会把它当最终答复交付，真正的结果却因
    /// onContentReset 被清掉 → 用户界面只剩这句确认语。
    /// 判定保守：必须同时命中确认语 + 不含实质证据（URL / 多条目 / 长正文）。
    public static func isCompletionMetaStatement(_ text: String) -> Bool {
        let cleaned = stripSummaryTags(text)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty, cleaned.count < 240 else { return false }
        // 含 URL 或明显的多条目列表 → 是实质交付，不是确认语。
        if cleaned.contains("http://") || cleaned.contains("https://") { return false }
        let listLines = cleaned.components(separatedBy: .newlines)
            .filter { KernelRegex.search("^\\s*\\d+[.、)]", $0) }.count
        if listLines >= 2 { return false }

        let patterns = [
            "任务已完成", "任务已经完成", "已完成该任务", "已经完成",
            "已完成抓取", "已完成检索", "已完成获取", "已完成分析",
            "已经在对话中输出", "已在对话中输出", "已经输出了", "已输出了",
            "已在前文输出", "已在上面输出", "已输出", "结果已输出",
            "已为您输出", "已为您整理", "已整理好",
            "结果见上文", "见上文", "以上即为", "以上就是",
            "不需要再写", "无需重复", "不再重复输出", "无需重复输出",
            "系统告诉我", "系统提示我",
        ]
        return patterns.contains { cleaned.contains($0) }
    }

    /// 从会话历史倒序取最后一次「实质正文」（非元陈述、非元标记、非空），
    /// 用于 outcome_review 的候选回退：不让确认语覆盖掉之前真正交付过的结果。
    private func lastSubstantiveAssistantText() -> String? {
        // 只在本用户请求内的 turn 中回退：session.turns 跨请求累积，
        // 若不限定起点，当前请求没产出实质正文时会把**上一个任务**的结果
        // 当成当前答复交付（跨请求串台）。折叠会 removeFirst，故用 min 夹住。
        let start = min(requestTurnFloor, session.turns.count)
        for turn in session.turns[start...].reversed() {
            let text = turn.assistantText
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty,
                  !Self.isCompletionMetaStatement(text),
                  !Self.isReviewMetaOnly(text),
                  !Self.isReviewPass(text) else { continue }
            return turn.assistantText
        }
        return nil
    }

    /// 把候选/最终文本解析为可交付的实质答复：若传入的是「任务已完成 / 我已经
    /// 在对话中输出了…」这类元陈述，回退到会话历史里最后一次实质正文。
    /// 返回 nil 表示既没有实质文本、历史里也找不到，应要求模型重述。
    private func resolvedDeliverable(from candidate: String) -> String? {
        if !Self.isCompletionMetaStatement(candidate) {
            return candidate
        }
        log("[kernel] 成果核验：检测到完成确认语，回退历史实质答复")
        return lastSubstantiveAssistantText()
    }

    /// 核验轮输出是否相对候选「没有实质改进」——小模型被要求「完善」时
    /// 常把同一句结论原样堆叠 N 遍（真机实测 2B 把一句失败说明重复 12 次），
    /// 而非真正改进。这类重复不能算完善，应直接收下干净的单次候选。
    /// 计划完整性评审用的步骤指纹：title + note，排除 status。
    /// - 含 note：模型按提示「把步骤写具体」时写进 note 会被评审感知到；
    /// - 排除 status：步骤推进（pending→doing→done）不该触发重新评审。
    static func planReviewTitles(_ plan: Plan) -> [String] {
        plan.steps.map { step in
            step.note.isEmpty ? step.title : "\(step.title)#\(step.note)"
        }.filter { !$0.isEmpty }
    }

    static func isNoImprovement(_ candidate: String, _ new: String) -> Bool {
        let c = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        let n = new.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !c.isEmpty, !n.isEmpty else { return false }
        if c == n { return true }
        // 新内容只是候选的重复堆叠（长度成倍、且整体包含候选）。
        return n.count >= c.count * 2 && n.contains(c)
    }

    private func isMultistep(_ text: String) -> Bool {
        KernelRegex.search(multistepHintPattern, text,
                           options: [.caseInsensitive, .anchorsMatchLines])
            || KernelRegex.search(multistepVerbPattern, text, options: [.caseInsensitive])
    }

    private func looksLikeAskingUser(_ content: String) -> Bool {
        let text = content.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty { return false }
        let tail = String(text.suffix(200))
        if tail.contains("？") || tail.contains("?") { return true }
        return KernelRegex.search(askUserPattern, tail, options: [.caseInsensitive])
    }

    /// 最近几条工具结果的紧凑汇总，用于失败/耗尽时让用户看到已取得的进展。
    /// HTML 开头的结果先转可见文本，避免汇总里全是 `<!DOCTYPE>`/字体清单。
    /// 决策门判定不再使用它（改用 `decisionEvidence()` 的生成原文），
    /// 这里保持短摘要，避免用户侧看到整页工具原文。
    private func summarizeToolResults(limit: Int = 5) -> String {
        func preview(_ content: String) -> String {
            let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.hasPrefix("<") else { return String(trimmed.prefix(600)) }
            let text = ToolSupport.htmlToText(trimmed, maxChars: 6_000)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return String((text.isEmpty ? trimmed : text).prefix(600))
        }
        let highlights = session.turns
            .flatMap { $0.toolResults }
            .filter { !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
            .suffix(limit)
            .map { "\n• \($0.name)：" + preview($0.content) }
            .joined()
        return highlights.isEmpty ? "" : "\n\n已取得的进展：" + highlights
    }

    /// 决策门材料包：与最终交给生成模型的资料严格同源，不做二次裁剪。
    /// - 工具结果直接取 Session 中即将随历史发出的原文：RAG 的 top-1 切片
    ///   已按 `ragHistoryChars` 在入库时收紧，这里不再截断/去重/限条数，
    ///   否则判定依据会少于生成依据，结论自然不准；
    /// - 会话状态取 `anchorPrompt()`，即下一轮 user 消息里回注给模型的
    ///   WORKING MEMORY / key_info / PLAN / facts 同一份。
    /// 列举类技能问题且工具已返回多个候选：0.8B 判定模型在这种开放式清单
    /// 任务上持续给低分（实测 prob=0.126~0.191 vs thr=0.45），反复 BLOCK
    /// 逼模型无效补搜。已拿到多候选就视为完成度达成，不再拦截。
    /// 技能交付类任务：已成功加载技能正文、且已给出实质答复时，不再由 complete
    /// 门以「信息不足」反复打回。技能本质是写给模型的指令文本而非数据源，决策
    /// 模型常把「未交互式执行技能流程」判成「材料不足」；补搜无法改变这一点，
    /// 只会把同一份答复重复生成并触发折叠/KV 重建。
    private func isSkillDeliverySatisfied(task: String, draft: String) -> Bool {
        let lower = task.lowercased()
        guard lower.contains("skill") || lower.contains("技能") else { return false }
        // 技能执行协议已生成步骤计划且未闭合时，由执行监督跟进，不在此放行。
        if let plan = session.getPlan(),
           SkillExecutionProtocol.isSkillExecutionPlan(plan), !plan.isComplete {
            return false
        }
        guard draft.trimmingCharacters(in: .whitespacesAndNewlines).count >= 400,
              !Self.isCompletionMetaStatement(draft) else { return false }
        let raw = session.windows().raw
        let loaded = raw.flatMap(\.toolCalls).contains { call in
            guard call.name == "skill_tools" else { return false }
            return (call.arguments["op"]?.stringValue ?? "") == "load"
        }
        guard loaded else { return false }
        let hasBody = raw.flatMap(\.toolResults).contains { result in
            result.name == "skill_tools" && result.content.count >= 500
                && !result.content.hasPrefix("ERROR:")
        }
        if hasBody {
            log("[kernel] 技能已加载且有实质答复，跳过 complete 门信息不足拦截")
        }
        return hasBody
    }

    private func isEnumerationWithMultiCandidates(_ task: String) -> Bool {
        guard SkillQueryIntent.isEnumeration(task) else { return false }
        return acceptanceCalls.contains { call in
            guard call.success, call.name == "skill_tools" else { return false }
            // search/list 的输出都是 JSON 数组，含多个 "name" 字段。
            return call.output.components(separatedBy: "\"name\"").count >= 3
        }
    }

    // MARK: 完成度门反过度拦截（A1/B1/B2/C2）

    /// 打回低分的原因分流（确定性规则，零额外模型推理）。
    private enum FinishBlockReason {
        case missingFacts
        case unexecutedSteps
        case needsUserInteraction
    }

    /// C2：开放式咨询/建议类任务（如何、怎么、方法、建议…），不含需要精确事实/实时数据的词。
    static func isOpenEndedAdvisory(_ task: String) -> Bool {
        let lower = task.lowercased()
        let advisory = [
            "如何", "怎么", "怎样", "方法", "建议", "认识自己", "提升", "改善", "培养",
            "为什么", "怎么办", "策略", "技巧", "指导", "规划",
            "how to", "how can", "what should", "advice", "suggest", "tips", "improve",
        ]
        guard advisory.contains(where: { lower.contains($0) }) else { return false }
        let factual = [
            "今天", "最新", "现在", "昨天", "新闻", "股价", "天气", "是多少", "几号",
            "列出", "有多少", "查一下", "检索", "下载", "文件", "路径",
            "today", "latest", "news", "price", "weather", "list all",
        ]
        return !factual.contains(where: { lower.contains($0) })
    }

    /// C2：任务类型豁免——这些场景的完成度由更确定的门负责，不走 complete 门。
    private func isCompleteGateExempt(task: String, draft: String) -> Bool {
        if isEnumerationWithMultiCandidates(task) { return true }
        if isSkillDeliverySatisfied(task: task, draft: draft) { return true }
        // 技能执行协议已生成步骤计划且未闭合时，由 skill_supervision 跟进。
        if let plan = session.getPlan(),
           SkillExecutionProtocol.isSkillExecutionPlan(plan), !plan.isComplete {
            return true
        }
        // C2：开放式咨询/建议类，已有实质长答复即放行，质量交给 outcome_review。
        if Self.isOpenEndedAdvisory(task),
           draft.trimmingCharacters(in: .whitespacesAndNewlines).count >= 400,
           !Self.isCompletionMetaStatement(draft) {
            return true
        }
        return false
    }

    /// B1：信息目标签名——按「目标」归一，忽略 top_k/limit/offset 等分页细节，
    /// 也忽略不产生新事实材料的控制类调用。模型仅改一个检索参数重跑同一目标，
    /// 不应被误判为「有新信息」而再次打回。
    private func informationSignature(_ tc: ToolCall) -> String? {
        if let gs = goalSig(tc) { return gs }
        switch tc.name {
        case "skill_tools":
            // search 按 query 归一；load/list/save 不提供新的事实材料。
            guard (tc.arguments["op"]?.stringValue ?? "") == "search" else { return nil }
            let q = tc.arguments["query"]?.stringValue ?? ""
            return q.isEmpty ? nil : "skill_tools::search::\(q)"
        case "update_plan", "ask_user", "start_long_term_update",
             "update_working_checkpoint", "schedule_task":
            return nil
        default:
            return callSig(tc)
        }
    }

    /// B1：上次打回后是否出现了新的信息目标（新 query / 新 URL / 新文件），
    /// 若没有任何新信息就再打回，只会让模型重复劳动。
    private func hasNewInformationSinceFinishBlock() -> Bool {
        guard let baseline = finishBlockBaseline else { return true }
        return !informationSigs.isSubset(of: baseline)
    }

    /// 记录打回瞬间的信息目标基线，供下一轮 B1 判断是否有信息增量。
    private func snapshotFinishBlockBaseline() {
        finishBlockBaseline = informationSigs
    }

    /// B2：按低分原因分流，避免一律逼模型「补搜」。
    private func finishBlockReason(task: String, draft: String) -> FinishBlockReason {
        let lower = task.lowercased()
        let interactive = [
            "访谈", "问卷", "打卡", "每天问", "陪我", "向我提问", "问我", "互动",
            "interview", "ask me", "daily question", "quiz me",
        ]
        if interactive.contains(where: { lower.contains($0) }) || looksLikeAskingUser(draft) {
            return .needsUserInteraction
        }
        // 内核代建的两步模板计划（「取数据 + 整理答复」）不代表多步执行未完成，
        // 只有真实多步计划或技能执行计划未闭合时才归到 .unexecutedSteps。
        if let plan = session.getPlan(),
           (plan.steps.count >= 3 || SkillExecutionProtocol.isSkillExecutionPlan(plan)),
           plan.steps.contains(where: { ["pending", "doing"].contains($0.status) }) {
            return .unexecutedSteps
        }
        return .missingFacts
    }

    private func finishBlockHint(reason: FinishBlockReason, block: Int, max: Int) -> String {
        let header = "[System] 决策模型判定当前收集的信息可能不足以完整回答任务（第 \(block)/\(max) 次拦截）。"
        switch reason {
        case .needsUserInteraction:
            return header + """
            该任务需要用户参与（如访谈/提问/逐步反馈），单方面补搜无法替代。
            请直接向用户提出当前应问的第一个问题或说明需要的输入，然后收尾等待答复。
            """
        case .unexecutedSteps:
            return header + """
            计划中仍有未完成步骤，请继续按计划调用工具推进，完成一步就用 update_plan 标记；
            不要只写文字总结或重复检索已有内容。
            """
        case .missingFacts:
            return header + """
            请继续调用工具补齐缺失信息（换关键词/换来源、检查遗漏的必要数据点）；
            不要重复上一轮相同的检索。若确认无法获取，请在答复中明确说明缺失的部分与原因后再收尾。
            """
        }
    }

    private func decisionEvidence() -> String {
        let records = session.windows().raw
            .flatMap { $0.toolResults }
            .filter { !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        let state = session.anchorPrompt()
            .trimmingCharacters(in: .whitespacesAndNewlines)

        var blocks: [String] = []
        if !state.isEmpty {
            blocks.append("\n\n会话状态（与下一轮回注给模型的同一份）：\n" + state)
        }
        if !records.isEmpty {
            let results = records
                .map { "\n• \($0.name)：\n\($0.content)" }
                .joined()
            blocks.append("\n\n工具结果（与生成时上下文的原文一致）：" + results)
        }
        return blocks.joined()
    }

    /// 收尾前验收用的只读快照：候选答复剥掉协议标签，轨迹用 ACT 阶段累积的
    /// 真实成功标记（不读 Session 记录，避免把「预置失败」当成真实执行）。
    private func acceptanceRequest(candidate: String, userInput: String) -> AcceptanceRequest {
        AcceptanceRequest(userInput: userInput,
                          candidate: stripSummaryTags(candidate),
                          turns: turnsUsed,
                          toolCalls: acceptanceCalls)
    }

    /// 验收未通过时回灌给模型的纠正提示：只陈述内核核对出的事实，
    /// 不替模型编造修法，也不透露断言的实现细节。
    static func acceptanceHint(verdict: AcceptanceVerdict,
                               round: Int, max: Int) -> String {
        let failures = verdict.failures.prefix(8)
            .map { "- \($0)" }.joined(separator: "\n")
        return """
        [System] 收尾前的确定性验收未通过（第 \(round)/\(max) 次打回）。以下断言由内核直接核对文件与工具轨迹得出，不是猜测：
        \(failures)
        请先用工具把这些问题真正修好（产出或修改对应文件 / 内容），再给出最终答复；不要只在文字里声称已完成。
        若某条断言确实无法满足，请在答复中明确说明原因与依据，不要编造。
        """
    }

    /// 请求级预算即将耗尽时的一次性收尾提醒（只在配置了限额时注入）。
    static func budgetWrapUpHint(_ warn: RequestLedger.Stop) -> String {
        """
        [System] 本次请求的预算即将耗尽（\(warn.reason)：\(warn.detail)）。到达上限后内核会立即停止本轮，届时已取得的结果无法再整理。
        请现在就基于已有工具结果给出最终答复（<summary>…</summary> 加正文）；确实无法完成的部分，在答复里说明原因即可，不要再发起新的长流程。
        """
    }

    /// 内核代发工具的轨迹留痕。这些调用**刻意不写进 Session turns**
    /// （保持「Session 历史 == KV 缓存 token 序列」不被破坏），但必须进 trace：
    /// 否则「这一轮答案的依据是哪来的」在离线排查与失败挖掘里完全不可见。
    private func noteFallbackTool(_ name: String, _ result: ToolResult?) {
        guard let result else {
            AgentTrace.record(turn: turnsUsed, phase: "kernel_fallback_tool",
                              detail: "\(name) 无结果")
            return
        }
        let error = result.error.isEmpty
            ? "" : " error=\(String(result.error.prefix(120)))"
        AgentTrace.record(turn: turnsUsed, phase: "kernel_fallback_tool",
                          detail: "\(name) success=\(result.success) "
                            + "chars=\(result.output.count)\(error)")
    }

    /// 生成连续失败/轮次耗尽时把未完成步骤标 blocked 并落盘：让失败可见、
    /// 可恢复，而不是让计划静默卡死，或被「纯文字收尾自动标 done」假装完成。
    /// `includePending=false` 用于「轮次耗尽待续」：只收 doing（当前步停在哪），
    /// pending（尚未开始）留给下一次用户「继续」。
    private func markPlanBlocked(reason: String, includePending: Bool = true) {
        guard var plan = session.getPlan(),
              plan.steps.contains(where: {
                  $0.status == "doing" || (includePending && $0.status == "pending")
              })
        else { return }
        for index in plan.steps.indices {
            let status = plan.steps[index].status
            guard status == "doing" || (includePending && status == "pending") else { continue }
            plan.steps[index].status = "blocked"
            if plan.steps[index].note.isEmpty { plan.steps[index].note = reason }
        }
        session.setPlan(plan)
        do {
            try PlanStore.save(plan, config: config)
        } catch {
            AgentLog.warning("[kernel] 计划落盘失败: \(error.localizedDescription)")
        }
        callbacks.onPlanUpdated(plan)
        log("[kernel] 计划未完成步骤已标记 blocked（\(reason)）")
    }

    /// probe 尾部有多少字符可能是某个锚点标记的前缀（用于跨 chunk 暂存）。
    private static func anchorPrefixSuffixLength(_ text: String) -> Int {
        let markers = ["### [WORKING MEMORY]", "###[WORKING MEMORY]",
                       "### [PLAN]", "###[PLAN]"]
        var best = 0
        for marker in markers {
            let limit = min(marker.count, text.count)
            for length in stride(from: limit, through: 1, by: -1) {
                if marker.hasPrefix(String(text.suffix(length))) {
                    best = max(best, length)
                    break
                }
            }
        }
        return best
    }

    /// 一次请求实际发出去的 prompt 的本地估算（消息正文 + 工具调用参数 + schema）。
    /// 只用于 token 校准比值，不参与渲染与预算硬判定。
    private static func estimatePromptTokens(messages: [ChatMessage],
                                             toolSchemas: [JSONValue]) -> Int {
        var total = 0
        for message in messages {
            total += TokenEstimator.estimate(message.content)
            if let calls = message.toolCalls {
                for call in calls {
                    total += TokenEstimator.estimate(
                        JSONValue.object(call.arguments).jsonString())
                }
            }
        }
        if !toolSchemas.isEmpty {
            total += TokenEstimator.estimate(JSONValue.array(toolSchemas).jsonString())
        }
        return total
    }

    private func noToolEvent(_ resp: LLMResponse) -> String {
        let content = resp.content.trimmingCharacters(in: .whitespacesAndNewlines)
        // 模型把每轮注入的锚点提示（### [WORKING MEMORY] / ### [PLAN] + dynamic
        // context）原样复述成回复——这是空转，不是答复，绝不能当 finalText 收下。
        // 即便剥协议后残留几行 KB 说明，也按意图空转交给 intentStall 门收敛。
        let anchorEchoMarkers = [
            "### [WORKING MEMORY]", "###[WORKING MEMORY]",
            "### [PLAN]", "###[PLAN]",
        ]
        // 正常答复绝不会包含这些内部锚点标记；一旦出现就是复述，直接判空转。
        if anchorEchoMarkers.contains(where: { content.contains($0) }) {
            return "intent"
        }
        // 工具调用被截断：可见正文可能只是半截前言，不能当最终答复收下。
        if resp.truncated {
            emptyRetry += 1
            return emptyRetry <= maxEmptyRetry ? "retry" : "done"
        }
        // 只有 reasoning、没有可见正文时不能当作最终答复：UI 与用户都
        // 收不到任何内容，必须重试；重试耗尽后由上层给出明确的空回复提示。
        if content.isEmpty {
            emptyRetry += 1
            return emptyRetry <= maxEmptyRetry ? "retry" : "done"
        }
        let tail = String(content.suffix(120))
        if truncationMarks.contains(where: { tail.contains($0) }) {
            emptyRetry += 1
            return emptyRetry <= maxEmptyRetry ? "retry" : "done"
        }
        // 已给出正文（哪怕很短，如「红色方块。」）就直接放行：缺 `<summary>`
        // 不是重试理由，为补标签重跑一轮只会制造重复的元陈述。
        // 只有「整段回复剥掉 <summary> 后完全没有正文」才说明用户收不到内容。
        let visible = stripSummaryTags(content)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if visible.isEmpty {
            // 只有 `<summary>…</summary>` / `<think>…</think>` 等元标签：模型
            // 描述了「我要调用 web_scan」却既没发工具调用也没写正文。
            // 这不是「空正文」，按空正文重试会注入「请输出简短正文」并关闭
            // thinking，反而诱导小模型继续复述元陈述（2026-11-09 cnn.com
            // 实测连报 3 次失败后空手结束）。交给意图空转门：强制发出真实
            // 工具调用；URL 任务还会在耗尽时由内核代发 web_scan 兜底。
            if !content.isEmpty { return "intent" }
            emptyRetry += 1
            return emptyRetry <= maxEmptyRetry ? "retry" : "done"
        }
        if looksLikeUnexecutedCode(visible) {
            return "reask"
        }
        return "done"
    }

    /// 恰好一个大代码块 + 结尾 + 正文几乎没有自然语言 → 疑似该执行却没执行。
    private func looksLikeUnexecutedCode(_ content: String) -> Bool {
        let matches = KernelRegex.matches(codeBlockPattern, content)
        if matches.count != 1 { return false }
        guard let match = matches.first,
              let range = Range(match.range, in: content) else { return false }
        let endOffset = content.distance(from: content.startIndex, to: range.upperBound)
        if endOffset < content.count - 2 { return false }
        var residual = content.replacingCharacters(in: range, with: "")
        residual = KernelRegex.replace(tagStripPattern, in: residual, with: " ",
                                       options: [.caseInsensitive])
        residual = KernelRegex.replace("\\s+", in: residual, with: "")
        return residual.count <= 30
    }

    // MARK: 辅助

    private func resetRetryGuards() {
        // 不清 emptyRetry：旧实现每次 ACT 成功就把它归零，一次请求里
        // 「空回复 3 次 → 工具成功 → 又 3 次」可以反复续命。改成整段
        // 共享 3 次空回复预算，由 run()/seedFailures 统一重置或恢复。
        reaskGuard = 0
    }

    private func cancelled() -> Bool {
        // 注入的 shouldCancel 是主通道；同时兼容直接把回调交给内核的用法。
        // 请求级账本也参与：LLM 流式看门狗 / 工具前后轮询都会经由此处，
        // 使 wall-clock 在段中途就能终止消费侧流，而不是等下一轮边界。
        runtime.shouldCancel() || callbacks.isCancelled()
            || ledger?.stopReasonIfExceeded() != nil
    }

    /// 需要落盘的内核关键日志标记（门控 / 反思 / 空转 / CONSOLIDATE）。
    /// 只把这些写入 AgentLog 文件，避免把每条 UI 日志重复刷进磁盘与界面。
    private static let persistedLogMarkers: [String] = [
        "CONSOLIDATE", "反思门", "意图空转", "空正文重试耗尽",
        "计划门", "计划已闭合", "计划纠正", "决策门", "成果核验",
        "请求级预算命中", "收到取消请求",
    ]

    private func log(_ message: String) {
        runtime.log(message)
        let shouldPersist = !message.hasPrefix("WARN ")
            && !message.hasPrefix("ERROR ")
            && Self.persistedLogMarkers.contains { message.contains($0) }
        if shouldPersist { AgentLog.fileOnly(message) }
    }

    /// 统一记录门控命中：trace 写 `phase=gate`，字段含门名/动作/计数/上限。
    private func gate(_ name: String, action: GateAction,
                      value: String? = nil, limit: String? = nil,
                      detail: String? = nil) {
        AgentTrace.recordGate(turn: turnsUsed, gate: name, action: action,
                              value: value, limit: limit, detail: detail)
    }

    /// 段中途命中请求级预算时，统一写 gate/trace 并给调用方返回终止原因。
    @discardableResult
    private func noteBudgetStopIfNeeded(_ context: String) -> RequestLedger.Stop? {
        guard let stop = ledger?.stopReasonIfExceeded() else { return nil }
        log("[kernel] \(context)：\(stop.reason)（\(stop.detail)）")
        AgentTrace.record(turn: turnsUsed, phase: "budget_stop",
                          detail: "\(context) \(stop.reason): \(stop.detail)")
        gate("request_budget", action: .exit, value: stop.reason,
             limit: stop.detail, detail: context)
        return stop
    }

    /// 瞬时 HTTP 状态（408 超时 / 429 限流）：允许退避重试。
    private static func isTransientHTTPStatus(_ message: String) -> Bool {
        KernelRegex.search("HTTP (408|429)\\b", message)
    }

    /// 限流错误：退避时间再加倍，避免连续撞限流窗口。
    private static func isRateLimitedHTTP(_ message: String) -> Bool {
        KernelRegex.search("HTTP 429\\b", message)
    }

    private func describe(_ error: Error) -> String {
        (error as? LocalizedError)?.errorDescription ?? String(describing: error)
    }

    private func isContextError(_ message: String) -> Bool {
        let lower = message.lowercased()
        return ["context_length", "context length", "context window",
                "maximum context", "prompt is too long", "prompt too long",
                "too many tokens", "token limit"].contains { lower.contains($0) }
    }

    // MARK: 失败上下文的跨段传递

    /// 导出失败上下文，供上层在「自动续跑」的段之间传递。
    public func failureSnapshot() -> FailureSnapshot {
        FailureSnapshot(
            failedTotal: failedTotal,
            lastFail: lastFail,
            failSigs: Array(failSigs.suffix(maxFailSigs)),
            failStreak: failStreak,
            finishNudge: finishNudge,
            planFinishNudge: planFinishNudge,
            blockNudge: blockNudge,
            emptyRetry: emptyRetry,
            reaskGuard: reaskGuard,
            planNudged: planNudged,
            didWork: didWork,
            stepFails: stepFails,
            repeatStreak: repeatStreak,
            lastCallSigs: Array(lastCallSigs.suffix(8)),
            intentStall: intentStall,
            shrinkGuard: shrinkGuard,
            // 用 Set 的自然迭代序取上限，不用 sorted()：字典序截断会让集合
            // 逐段朝字典序小的一侧收缩，系统性丢掉较新的签名。
            successSigs: Array(successSigs.prefix(maxReplayGuardSigs)),
            goalSuccessSigs: Array(goalSuccessSigs.prefix(maxReplayGuardSigs)),
            planCreateGoals: Dictionary(uniqueKeysWithValues:
                planCreateGoals.prefix(maxReplayGuardSigs).map { ($0.key, $0.value) }),
            spillNotes: spillNotesBySig,
            goalSpillNotes: goalSpillNotes
        )
    }

    /// 开始一个新的用户请求：重置与「单次请求」绑定的注入标志。
    ///
    /// 动态上下文按一次请求冻结，同一段 autoContinue 的所有 THINK 轮都
    /// 不该重复注入；只有 Agent 开启新用户输入时才允许重新注入。
    public func beginUserRequest() {
        dynamicContextInjected = false
        // 决策门的“连续超时禁用”是请求内降级，不允许跨请求粘住：
        // 每个新请求都从可用状态重新计数。
        decisionJudge?.reset()
        // 决策门记账必须按「用户请求」重置：这些变量是 KernelLoop 实例级状态，
        // 若只在「清空对话」时重置，一次判定放行（decisionPrechecked=true）
        // 会让后续所有无关请求永久跳过生成前门/收尾门/计划评审。
        resetDecisionGateState()
        // 验收门与预算预警同样按「用户请求」计账：打回次数、工具轨迹与收尾
        // 提醒都不允许跨请求粘住，否则上一个任务的断言会打回下一个无关任务。
        acceptanceNudges = 0
        acceptanceCalls.removeAll()
        budgetWrapUpHinted = false
        skillSupervisionCount = 0
        // 本请求实质正文回退的起点；autoContinue 各段共享同一请求，不重置。
        requestTurnFloor = session.turns.count
    }

    private func resetDecisionGateState() {
        decisionFinishBlocks = 0
        informationSigs.removeAll()
        finishBlockBaseline = nil
        finishBlockDeferredConsolidation = false
        decisionPrechecked = false
        ragHighConfidence = false
        decisionPlanReviews = 0
        decisionReviewedPlanKey = ""
        planApprovedKey = ""
        planBlockedKey = ""
        planCompleteCalls = 0
        planBlockedStreak = 0
    }

    /// 把上一段的失败上下文带进下一段 run()（自动续跑用）。
    public func seedFailures(_ snapshot: FailureSnapshot?) {
        pendingSeed = snapshot
    }

    /// 清空跨轮运行时记账（UI「清空对话」）。
    public func resetRuntimeState() {
        distillRequested = false
        totalTokens = 0
        lastConsolidatedTurn = -1
        turnsUsed = 0
        emptyRetry = 0
        shrinkGuard = 0
        reaskGuard = 0
        finishNudge = 0
        failStreak = 0
        failedTotal = 0
        lastFail = nil
        failSigs.removeAll()
        stepFails = 0
        blockNudge = 0
        didWork = false
        hasToolSuccess = false
        didFallbackFetch = false
        didFallbackSearch = false
        didFallbackMemorySearch = false
        didFallbackKBStatus = false
        fallbackToolText = ""
        planNudged = 0
        planFinishNudge = 0
        planCreateFailures = 0
        intentStall = 0
        planGateHintInjected = false
        dynamicContextInjected = false
        repeatStreak = 0
        lastCallSigs.removeAll()
        // 重发拦截签名与回读句柄同样属于会话运行时状态，清空对话时一并清掉。
        successSigs.removeAll()
        goalSuccessSigs.removeAll()
        planCreateGoals.removeAll()
        spillNotesBySig.removeAll()
        goalSpillNotes.removeAll()
        acceptanceNudges = 0
        acceptanceCalls.removeAll()
        budgetWrapUpHinted = false
        skillSupervisionCount = 0
        resetDecisionGateState()
        pendingSeed = nil
        requestTurnFloor = session.turns.count
        resume = false
        state = .think
    }
}
