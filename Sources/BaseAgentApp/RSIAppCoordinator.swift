import BaseAgentCore
import Foundation

// MARK: - RSI 空闲后台驱动（P5 集成灰度）
// 主应用接线：启用 RSI（AgentConfig.rsiEnabled）后，本协调器在后台轮询
// 「空闲且模型就绪且无在途对话」的窗口，顺序启动 SPAR 周期；用户交互
// （发送/完成一条消息）即刷新空闲计时，周期在探针边界检查点中断续跑。
//
// 灰度（canary）约束：只跑固定探针评测 + 失败挖掘 + 周期报告，
// 不设计新探针、不生成提案、不修改任何组件文件（k / targeted / novel = 0）。
// 灰度结束后移除 canary 覆盖即可进入完整自改进闭环。

final class RSIAppCoordinator {

    /// 轮询间隔（秒）。
    static let pollIntervalSeconds: TimeInterval = 30
    /// 灰度开关：true = 仅评测与挖掘，观察周期报告。
    static let canary = true

    private let llm: LLMService
    private let isBusy: () -> Bool
    private let mainModelReady: () -> Bool
    private let log: (String) -> Void

    private var baseConfig: AgentConfig
    private var baseSystemPrompt: String
    private var scheduler: IdleScheduler?
    private var pollTask: Task<Void, Never>?
    private var cycleTask: Task<Void, Never>?
    private var enabled = false
    private let stateLock = NSLock()

    init(llm: LLMService, config: AgentConfig, baseSystemPrompt: String,
         isBusy: @escaping () -> Bool,
         mainModelReady: @escaping () -> Bool,
         log: @escaping (String) -> Void) {
        self.llm = llm
        self.baseConfig = config
        self.baseSystemPrompt = baseSystemPrompt
        self.isBusy = isBusy
        self.mainModelReady = mainModelReady
        self.log = log
    }

    // MARK: 生命周期

    /// 按启用状态同步（buildAgent / applyConfig 后调用）。
    func sync(config: AgentConfig, baseSystemPrompt: String) {
        // 与 startCycleIfIdle 的持锁读取配对：避免 MainActor 写入与
        // 后台周期启动并发读写同一存储属性。
        stateLock.lock()
        baseConfig = config
        self.baseSystemPrompt = baseSystemPrompt
        stateLock.unlock()
        if config.rsiEnabled {
            start()
        } else {
            stop()
        }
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
                + (Self.canary ? "（灰度：仅固定探针评测 + 挖掘，不落提案）" : ""))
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
        scheduler = nil
        stateLock.unlock()
    }

    /// 退出专用：取消轮询与在途周期，并等待周期任务真正让出 GPU（最多 5s）。
    /// 同步 stop() 只 cancel 不等待，周期里的 LLM 生成会继续占用模型，
    /// 与随后的模型卸载/进程退出并发 → Metal 断言或退出卡死。
    func stopAndWait() async {
        let cycle = detachTasksForStop()
        if let cycle {
            let exited = await Agent.waitForTaskExit(cycle, timeoutNanos: 5_000_000_000)
            log("[rsi] 退出等待周期任务 exited=\(exited)"
                + (exited ? "" : "（5s 超时，继续退出）"))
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
        scheduler = nil
        return cycle
    }

    /// 用户交互发生（发送/完成一条消息）：空闲计时归零 = 抢占信号。
    func noteUserInteraction() {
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
        // 主线程读取 UI 状态：无在途对话 + 主模型已加载。
        let busy = await MainActor.run { self.isBusy() }
        guard !busy else { return false }
        let ready = await MainActor.run { self.mainModelReady() }
        guard ready else { return false }
        return scheduler.canStartCycle()
    }

    private func startCycleIfIdle() {
        stateLock.lock(); defer { stateLock.unlock() }
        guard enabled, cycleTask == nil, let scheduler else { return }
        let cycle = nextCycleNumber()
        let spar = (try? SPARConfig.load()) ?? SPARConfig.default
        let interactionMark = scheduler.lastInteractionAt
        // 交互抢占闸门：周期开始后一旦出现新的用户交互立即中止探针。
        let gate: @Sendable () -> Bool = { scheduler.lastInteractionAt != interactionMark }
        let runner = RealLoopRunner(llm: llm, baseConfig: baseConfig,
                                    baseSystemPrompt: baseSystemPrompt,
                                    interactionGate: gate,
                                    log: { [weak self] line in self?.log(line) })
        let task = Task<Void, Never> { [weak self] in
            guard let self else { return }
            await self.performCycle(cycle: cycle, spar: spar,
                                    scheduler: scheduler, runner: runner)
        }
        cycleTask = task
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
    private func clearCycleTask() {
        stateLock.lock()
        cycleTask = nil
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

    private func performCycle(cycle: Int, spar: SPARConfig, scheduler: IdleScheduler,
                              runner: RealLoopRunner) async {
        defer { clearCycleTask() }
        log("[rsi] 周期 \(cycle) 开始（探针预算 \(spar.idle.maxProbeRunsPerCycle) 次）")
        do {
            // 灰度覆盖：不设计新探针、不生成提案（canary 关闭后删除本段）。
            var effective = spar
            if Self.canary {
                effective.proposals.k = 0
                effective.probes.targetedPerCycle = 0
                effective.probes.novelPerCycle = 0
            }
            let orchestrator = SPAROrchestrator(
                config: effective,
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
            if !report.violations.isEmpty {
                log("[rsi] 周期 \(cycle) 违规/告警：\(report.violations.joined(separator: "；"))")
            }
        } catch {
            log("[rsi] 周期 \(cycle) 异常终止：\(error.localizedDescription)")
            scheduler.markCycleEnded()
            scheduler.persist()
        }
    }
}
