import BaseAgentCore
import Foundation

// MARK: - RSI 空闲后台驱动（P5 集成灰度）
// 主应用接线：启用 RSI（AgentConfig.rsiEnabled）后，本协调器在后台轮询
// 「空闲且模型就绪且无在途对话」的窗口，顺序启动 SPAR 周期；用户交互
// （发送/完成一条消息）即刷新空闲计时，周期在探针边界检查点中断续跑。
//
// 分阶段灰度（rsi_canary_stage，默认 0）：
//   0 = 观察（仅固定探针评测 + 失败挖掘 + 周期报告；k/targeted/novel = 0）
//   1 = 提案 dryRun（允许设计探针与提案，但不落合并/晋升）
//   2 = 允许 merge（提案验收后落组件版本）
//   3 = 允许经验晋升（额外允许 writeback 后的经验晋升进基座）
// 默认 0 保持“不自动自我修改”的安全行为；升级必须显式配置。

final class RSIAppCoordinator {

    /// 轮询间隔（秒）。
    static let pollIntervalSeconds: TimeInterval = 30

    /// 把分阶段灰度折算为编排器配置。只覆盖规定字段，其余沿用 config.json。
    static func effectiveConfig(_ spar: SPARConfig, stage rawStage: Int) -> SPARConfig {
        let stage = min(3, max(0, rawStage))
        var effective = spar
        effective.canaryStage = stage
        switch stage {
        case 0:
            effective.proposals.k = 0
            effective.probes.targetedPerCycle = 0
            effective.probes.novelPerCycle = 0
            effective.dryRun = false
            effective.mergeEnabled = false
            effective.promotionEnabled = false
        case 1:
            effective.dryRun = true
            effective.mergeEnabled = false
            effective.promotionEnabled = false
        case 2:
            effective.dryRun = false
            effective.mergeEnabled = true
            effective.promotionEnabled = false
        default:
            effective.dryRun = false
            effective.mergeEnabled = true
            effective.promotionEnabled = true
        }
        return effective
    }

    static func stageDescription(_ rawStage: Int) -> String {
        switch min(3, max(0, rawStage)) {
        case 0: return "仅观察，不提案不修改"
        case 1: return "提案 dryRun，不落合并"
        case 2: return "允许合并，不晋升经验"
        default: return "允许合并与经验晋升"
        }
    }

    /// 当前生效的主模型服务。Agent 换模型/同步卸载后会更新；由 stateLock 保护。
    private var llm: LLMService
    private let isBusy: () -> Bool
    private let mainModelReady: () -> Bool
    private let log: (String) -> Void

    private var baseConfig: AgentConfig
    /// 当前灰度阶段（由 AgentConfig.rsiCanaryStage 同步，受 stateLock 保护）。
    private var canaryStage: Int
    private var baseSystemPrompt: String
    private var scheduler: IdleScheduler?
    private var pollTask: Task<Void, Never>?
    private var cycleTask: Task<Void, Never>?
    /// 在途周期的身份令牌（每次启动递增；0 = 无在途周期）。
    /// 周期收尾只允许清掉自己那一个 cycleTask：stop() 先置 nil 并 cancel 后，
    /// 被取消的周期仍可能迟到执行 defer，若此时新一轮周期已赋值，
    /// 无条件置 nil 会把新周期的标记抹掉 → hasActiveCycle 误报空闲、两个周期并发抢 GPU。
    private var activeCycleToken = 0
    private var cycleTokenSeq = 0
    private var enabled = false
    private let stateLock = NSLock()

    init(llm: LLMService, config: AgentConfig, baseSystemPrompt: String,
         isBusy: @escaping () -> Bool,
         mainModelReady: @escaping () -> Bool,
         log: @escaping (String) -> Void) {
        self.llm = llm
        self.baseConfig = config
        self.canaryStage = min(3, max(0, config.rsiCanaryStage))
        self.baseSystemPrompt = baseSystemPrompt
        self.isBusy = isBusy
        self.mainModelReady = mainModelReady
        self.log = log
    }

    // MARK: 生命周期

    /// 是否已有在途周期（App 侧据此决定是否走 async 同步路径）。
    func hasActiveCycle() -> Bool {
        stateLock.lock(); defer { stateLock.unlock() }
        return cycleTask != nil
    }

    /// 按启用状态同步最新配置、system prompt 与主模型服务。
    ///
    /// 周期若仍在跑，先取消并等它退出（最多 3s），再替换 llm 引用：
    /// 旧周期捕获的可能是已降级/已卸载的实例，不能在切换后继续打进去。
    func sync(config: AgentConfig, baseSystemPrompt: String, llm: LLMService) async {
        if hasActiveCycle() {
            await stopAndWait()
        }
        // 与 startCycleIfIdle 的持锁读取配对：避免 MainActor 写入与
        // 后台周期启动并发读写同一存储属性。
        stateLock.lock()
        baseConfig = config
        canaryStage = min(3, max(0, config.rsiCanaryStage))
        self.baseSystemPrompt = baseSystemPrompt
        self.llm = llm
        stateLock.unlock()
        if config.rsiEnabled {
            start()
        }
    }

    /// 只更新 llm（没有在途周期时使用，避免重启轮询任务）。
    func updateLLM(_ llm: LLMService) {
        stateLock.lock()
        self.llm = llm
        stateLock.unlock()
    }

    private func start() {
        stateLock.lock(); defer { stateLock.unlock() }
        guard !enabled else { return }
        enabled = true
        do {
            try RSIWorkspace.bootstrap()
            let spar = (try? SPARConfig.load()) ?? SPARConfig.default
            scheduler = IdleScheduler(triggerIdleMinutes: spar.idle.triggerIdleMinutes,
                                      minCycleIntervalMinutes: spar.idle.minCycleIntervalMinutes)
            log("[rsi] 空闲自改进已启用：空闲 ≥\(spar.idle.triggerIdleMinutes) 分钟后启动周期"
                + "（canary stage \(canaryStage)：\(Self.stageDescription(canaryStage))）")
        } catch {
            log("[rsi] 初始化失败：\(error.localizedDescription)")
            enabled = false
            return
        }
        pollTask = Task { [weak self] in
            await self?.pollingLoop()
        }
    }

    func stop() {
        stateLock.lock()
        enabled = false
        pollTask?.cancel()
        cycleTask?.cancel()
        pollTask = nil
        cycleTask = nil
        activeCycleToken = 0
        scheduler = nil
        stateLock.unlock()
    }

    /// 退出/换模型专用：取消轮询与在途周期，并等待周期任务真正让出 GPU
    /// （最多 3s，与外层 10s 退出看门狗预算对齐）。
    /// 同步 stop() 只 cancel 不等待，周期里的 LLM 生成会继续占用模型，
    /// 与随后的模型卸载/进程退出并发 → Metal 断言或退出卡死。
    func stopAndWait() async {
        let cycle = detachTasksForStop()
        if let cycle {
            let exited = await Agent.waitForTaskExit(cycle, timeoutNanos: 3_000_000_000)
            log("[rsi] 退出等待周期任务 exited=\(exited)"
                + (exited ? "" : "（3s 超时，继续退出）"))
        }
    }

    /// 同步取出并取消在途任务（供 async 的 stopAndWait 调用，避开在 async
    /// 上下文直接持有 NSLock 的 Swift 6 警告）。
    private func detachTasksForStop() -> Task<Void, Never>? {
        stateLock.lock()
        defer { stateLock.unlock() }
        enabled = false
        let cycle = cycleTask
        pollTask?.cancel()
        cycleTask?.cancel()
        pollTask = nil
        cycleTask = nil
        activeCycleToken = 0
        scheduler = nil
        return cycle
    }

    /// 用户交互发生（发送/完成一条消息）：空闲计时归零 = 抢占信号。
    func noteUserInteraction() {
        scheduler?.noteUserInteraction()
    }

    /// 周期是否在跑（Dreaming 等维护任务的让路判定用）。
    var isCycleRunning: Bool {
        stateLock.lock(); defer { stateLock.unlock() }
        return cycleTask != nil
    }

    /// 维护任务（wiki Dreaming 构建）请求让路：空闲计时归零 = 抢占信号，
    /// 当前周期在最近探针边界存检查点中断。构建期间 isBusy 闸门（含
    /// isBuildingWiki）持续为真，周期不会重启；构建结束后空闲计时重新
    /// 走满，中断的周期从检查点自然续跑。
    func suspendForMaintenance() {
        scheduler?.noteUserInteraction()
    }

    // MARK: 轮询与周期启动

    private func pollingLoop() async {
        while !Task.isCancelled {
            try? await Task.sleep(nanoseconds: UInt64(Self.pollIntervalSeconds * 1_000_000_000))
            guard await eligible() else { continue }
            startCycleIfIdle()
        }
    }

    private func eligible() async -> Bool {
        let (on, scheduler, cycleRunning) = snapshotState()
        guard on, !cycleRunning, let scheduler else { return false }
        // 主线程读取 UI 状态：AppModel 的空闲闭包覆盖在途对话、模型加载/预热、
        // 同步/去重/ANN/KG/实体消歧/向量回填、闲时摘要与 agent 后台任务。
        let busy = await MainActor.run { self.isBusy() }
        guard !busy else { return false }
        let ready = await MainActor.run { self.mainModelReady() }
        guard ready else { return false }
        // 连续失败后退避，避免同一个确定性错误每小时重复唤醒主模型。
        guard CycleFailureTracker.load().cooldownUntil <= Date().timeIntervalSince1970
        else { return false }
        return scheduler.canStartCycle()
    }

    private func startCycleIfIdle() {
        stateLock.lock(); defer { stateLock.unlock() }
        guard enabled, cycleTask == nil, let scheduler else { return }
        let cycle = nextCycleNumber()
        let stored = (try? SPARConfig.load()) ?? SPARConfig.default
        let spar = Self.effectiveConfig(stored, stage: canaryStage)
        let interactionMark = scheduler.lastInteractionAt
        // 交互抢占闸门：周期开始后一旦出现新的用户交互立即中止探针。
        let gate: @Sendable () -> Bool = { scheduler.lastInteractionAt != interactionMark }
        let runner = RealLoopRunner(llm: llm, baseConfig: baseConfig,
                                    baseSystemPrompt: baseSystemPrompt,
                                    interactionGate: gate,
                                    log: { [weak self] line in self?.log(line) })
        // 令牌与 Task 都在持锁期间完成取值/赋值：performCycle 的 defer 收尾
        // （clearCycleTask）同样要持锁，因此不会早于赋值发生（无丢失清标记竞态）。
        cycleTokenSeq += 1
        let token = cycleTokenSeq
        let task = Task<Void, Never> { [weak self] in
            guard let self else { return }
            await self.performCycle(cycle: cycle, token: token, spar: spar,
                                    scheduler: scheduler, runner: runner)
        }
        cycleTask = task
        activeCycleToken = token
    }

    /// 同步读取调度状态快照（异步上下文中经同步方法持锁，规避 NSLock 异步限制）。
    private func snapshotState() -> (enabled: Bool, scheduler: IdleScheduler?,
                                     cycleRunning: Bool) {
        stateLock.lock()
        let result = (enabled, scheduler, cycleTask != nil)
        stateLock.unlock()
        return result
    }

    /// 同步清除在途周期标记（异步上下文中经同步方法持锁，规避 NSLock 异步限制）。
    /// 只清自己那个周期：迟到的旧周期收尾不得抹掉新一轮周期的标记。
    private func clearCycleTask(token: Int) {
        stateLock.lock()
        if activeCycleToken == token { cycleTask = nil; activeCycleToken = 0 }
        stateLock.unlock()
    }

    private func nextCycleNumber() -> Int {
        let dir = RSIWorkspace.reports
        let files = (try? FileManager.default.contentsOfDirectory(at: dir,
                                                                  includingPropertiesForKeys: nil)) ?? []
        var maxCycle = 0
        for file in files {
            let name = file.lastPathComponent
            guard name.hasPrefix("cycle_"), name.hasSuffix(".json") else { continue }
            let digits = name.replacingOccurrences(of: "cycle_", with: "")
                .replacingOccurrences(of: ".json", with: "")
            maxCycle = max(maxCycle, Int(digits) ?? 0)
        }
        return maxCycle + 1
    }

    private func performCycle(cycle: Int, token: Int, spar: SPARConfig,
                              scheduler: IdleScheduler, runner: RealLoopRunner) async {
        defer { clearCycleTask(token: token) }
        log("[rsi] 周期 \(cycle) 开始（探针预算 \(spar.idle.maxProbeRunsPerCycle) 次，"
            + "canary stage \(spar.canaryStage)：\(Self.stageDescription(spar.canaryStage))）")
        do {
            // spar 已由 startCycleIfIdle 按 rsi_canary_stage 折算（k/targeted/
            // novel/dryRun/merge/promote），这里直接使用，不再硬编码 canary=true。
            let orchestrator = SPAROrchestrator(
                config: spar,
                llm: LLMServiceAdapter(service: llm),
                runner: runner,
                components: HarnessComponents(),
                lineage: Lineage(),
                registry: ProbeRegistry(),
                scheduler: scheduler,
                fixedProbes: FixedProbeBank.all,
                domainBrief: "Lightning-RAG 本地知识库助手：文件读写、知识检索、网页抓取、Shell/代码执行等工具。")
            // 真实用户会话轨迹参与失败挖掘（不进基线套件）。
            let userTrajectories = UserTrajectorySource.recentTrajectories()
            let outcome = try await orchestrator.runCycle(
                cycle, extraTrajectories: userTrajectories)
            let report = outcome.report
            log("[rsi] 周期 \(cycle) 完成：探针 \(report.probesRun) 次，"
                + "签名 \(report.signaturesMined) 个，提案 \(report.proposals) 个，"
                + "通过确定性门 \(report.passedValidity) 个，合并 \(report.accepted) 个"
                + (report.interrupted ? "（被用户交互中断，已存检查点续跑）" : ""))
            // 采纳路径必须可核对：验收通过 ≠ 已生效。
            if report.accepted > 0 {
                if report.hAfter != report.hBefore {
                    log("[rsi] 已合并新 harness v\(report.hAfter)（原 v\(report.hBefore)）；"
                        + "下次重建 Agent（重启/换模型/改配置）后对用户会话生效")
                } else {
                    log("[rsi] 有 \(report.accepted) 个提案通过验收，但未落库："
                        + "canary stage \(spar.canaryStage)（\(Self.stageDescription(spar.canaryStage))）"
                        + "禁止合并；把 rsi_canary_stage 调到 2 才能让改进真正生效")
                }
            }
            if !report.violations.isEmpty {
                log("[rsi] 周期 \(cycle) 违规/告警：\(report.violations.joined(separator: "；"))")
            }
            CycleFailureTracker.reset()
        } catch {
            let state = CycleFailureTracker.recordFailure()
            let cooldown = max(0, Int(state.cooldownUntil - Date().timeIntervalSince1970))
            log("[rsi] 周期 \(cycle) 异常终止：\(error.localizedDescription)；"
                + "连续失败 \(state.consecutiveFailures) 次，冷却 \(cooldown)s 后重试")
            scheduler.markCycleEnded()
            scheduler.persist()
        }
    }
}
