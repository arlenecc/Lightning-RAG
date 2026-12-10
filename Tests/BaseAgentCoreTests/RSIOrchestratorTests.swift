import XCTest
@testable import BaseAgentCore

// MARK: - P4 测试：SPAR 编排器九阶段
// 覆盖三条最小路径：① 无失败无提案的 KEEP_BASE 空周期；
// ② 一个完整「失败→签名→提案→确定性门→验收→合并→反思」周期；
// ③ 用户交互抢占 → 检查点续跑 → 周期完成。
// 全部用脚本化 LLM（按角色系统提示分发）与版本感知运行器，不依赖真实模型。

/// 按角色系统提示（§1.7 身份句）分发的脚本化 LLM。
final class RoleScriptedLLM: RSILLM, @unchecked Sendable {
    private let lock = NSLock()
    private let handler: @Sendable (String) -> String
    private(set) var callCount = 0

    init(handler: @escaping @Sendable (String) -> String) {
        self.handler = handler
    }

    func complete(system: String, user: String,
                  temperature: Double) async throws -> String {
        lock.lock()
        callCount += 1
        let h = handler
        lock.unlock()
        return h(system)
    }
}

/// 按 harness 版本切换行为的运行器：基线版本不写文件（探针失败），
/// 其它版本写交付物（探针通过）。
final class VersionAwareRunner: HeadlessAgentRunner {
    let baseVersion: String
    var files: [String]
    var artifactContent: String

    init(baseVersion: String, files: [String], artifactContent: String = "ok") {
        self.baseVersion = baseVersion
        self.files = files
        self.artifactContent = artifactContent
    }

    func run(taskSpec: String, workspace: URL, harnessVersion: String,
             budget: ProbeBudget) async throws -> HeadlessResult {
        if harnessVersion != baseVersion {
            for rel in files {
                let url = workspace.appendingPathComponent(rel)
                try? FileManager.default.createDirectory(
                    at: url.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                try? artifactContent.data(using: .utf8)?.write(to: url)
            }
        }
        return HeadlessResult(
            toolCalls: [ToolCallRecord(ts: "2026-12-07T00:00:00Z",
                                       name: "shell_run", arguments: "{}",
                                       success: true, output: "ran")],
            terminalState: TerminalState(steps: 1, elapsedSec: 0.1, exit: "completed"))
    }
}

/// 首轮执行期间触发一次用户交互（抢占信号）的运行器。
final class InterruptingRunner: HeadlessAgentRunner {
    let scheduler: IdleScheduler
    var shouldInterrupt: Bool
    private(set) var callCount = 0
    var writes: Bool

    init(scheduler: IdleScheduler, shouldInterrupt: Bool, writes: Bool) {
        self.scheduler = scheduler
        self.shouldInterrupt = shouldInterrupt
        self.writes = writes
    }

    func run(taskSpec: String, workspace: URL, harnessVersion: String,
             budget: ProbeBudget) async throws -> HeadlessResult {
        callCount += 1
        if writes {
            try? "ok".data(using: .utf8)?.write(
                to: workspace.appendingPathComponent("out.txt"))
        }
        if shouldInterrupt {
            shouldInterrupt = false
            scheduler.noteUserInteraction()
        }
        return HeadlessResult(
            toolCalls: [ToolCallRecord(ts: "2026-12-07T00:00:00Z",
                                       name: "shell_run", arguments: "{}",
                                       success: true, output: "ran")],
            terminalState: TerminalState(steps: 1, elapsedSec: 0.1, exit: "completed"))
    }
}

/// 每次运行都以 crashed 终态收场（模拟模型加载失败 / 沙盒异常）。
final class CrashingRunner: HeadlessAgentRunner {
    func run(taskSpec: String, workspace: URL, harnessVersion: String,
             budget: ProbeBudget) async throws -> HeadlessResult {
        HeadlessResult(toolCalls: [],
                       terminalState: TerminalState(steps: 0, elapsedSec: 0.1,
                                                    exit: "crashed"))
    }
}

/// 指定任务文本的探针以 cancelled 收场（模拟执行期间被用户交互抢占），
/// 其余探针正常完成并写出交付物。
final class CancellingRunner: HeadlessAgentRunner {
    let cancelledTaskSpec: String

    init(cancelledTaskSpec: String) {
        self.cancelledTaskSpec = cancelledTaskSpec
    }

    func run(taskSpec: String, workspace: URL, harnessVersion: String,
             budget: ProbeBudget) async throws -> HeadlessResult {
        if taskSpec.contains(cancelledTaskSpec) {
            return HeadlessResult(toolCalls: [],
                                  terminalState: TerminalState(steps: 0, elapsedSec: 0.1,
                                                               exit: "cancelled"))
        }
        try? "ok".data(using: .utf8)?.write(to: workspace.appendingPathComponent("out.txt"))
        return HeadlessResult(toolCalls: [],
                              terminalState: TerminalState(steps: 1, elapsedSec: 0.1,
                                                           exit: "completed"))
    }
}

final class SPAROrchestratorTests: XCTestCase {
    private var root: URL!
    private var sandboxes: URL!
    private var components: HarnessComponents!
    private var lineage: Lineage!
    private var registry: ProbeRegistry!
    private var scheduler: IdleScheduler!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-orch-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        sandboxes = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-sand-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: sandboxes, withIntermediateDirectories: true)
        components = HarnessComponents(root: root)
        lineage = Lineage(root: root)
        registry = ProbeRegistry(root: root)
        scheduler = IdleScheduler(triggerIdleMinutes: 5, minCycleIntervalMinutes: 60,
                                  stateFile: root.appendingPathComponent(
                                      "ledger/scheduler_state.json"))
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        try? FileManager.default.removeItem(at: sandboxes)
        super.tearDown()
    }

    private func config(fixed: [FixedProbe] = [], design: (Int, Int) = (0, 0))
        -> (SPARConfig, [FixedProbe]) {
        var c = SPARConfig.default
        c.probes.targetedPerCycle = design.0
        c.probes.novelPerCycle = design.1
        c.proposals.reps = 1
        return (c, fixed)
    }

    private func orchestrator(config: SPARConfig, llm: RSILLM,
                              runner: HeadlessAgentRunner,
                              fixed: [FixedProbe],
                              smoke: FixedProbe? = nil) -> SPAROrchestrator {
        SPAROrchestrator(config: config, llm: llm, runner: runner,
                         components: components, lineage: lineage,
                         registry: registry, scheduler: scheduler, root: root,
                         fixedProbes: fixed, domainBrief: "",
                         smokeProbe: smoke, sandboxesRoot: sandboxes)
    }

    private func probe(_ id: String, holdout: Bool) -> FixedProbe {
        FixedProbe(
            spec: ProbeSpec(probeId: id, tier: .fixed, domain: "办公",
                            taskSpec: "生成 out.txt", successCriteria: ["out.txt 存在"],
                            expectedArtifacts: ["out.txt"], holdout: holdout),
            fixtureFiles: [:],
            checker: { ctx in ProbeCheck().bind(ctx).artifactExists("out.txt").result() })
    }

    private func smokeProbe() -> FixedProbe {
        FixedProbe(
            spec: ProbeSpec(probeId: "smoke", tier: .fixed, domain: "冒烟",
                            taskSpec: "生成 smoke.txt",
                            successCriteria: ["smoke.txt 存在"],
                            expectedArtifacts: ["smoke.txt"]),
            fixtureFiles: [:],
            checker: { ctx in ProbeCheck().bind(ctx).artifactExists("smoke.txt").result() })
    }

    private func reportFile(_ cycle: Int) -> URL {
        root.appendingPathComponent(String(format: "reports/cycle_%04d.json", cycle))
    }

    // MARK: ① 空周期（无探针、无失败、无提案）

    /// 全部探针 crashed（模型/沙盒环境故障）时必须降级：不挖掘、不提案、不合并，
    /// 且在报告里留下周期级告警 —— 否则坏掉的基线会被当成「harness 变差」，
    /// 候选版本还能靠「比坏基线好」混过非回归门。
    func testAllProbesCrashedDegradesCycle() async throws {
        let (cfg, fixed) = config(fixed: [probe("fp-in", holdout: false)])
        let llm = RoleScriptedLLM { _ in "不应被调用" }
        let runner = CrashingRunner()
        let orch = orchestrator(config: cfg, llm: llm, runner: runner, fixed: fixed)
        let outcome = try await orch.runCycle(1)

        XCTAssertEqual(outcome.report.probesRun, 1)
        XCTAssertEqual(outcome.report.proposals, 0, "降级周期不得产出提案")
        XCTAssertEqual(outcome.report.accepted, 0)
        XCTAssertEqual(outcome.report.hAfter, outcome.report.hBefore, "不得合并出版本")
        XCTAssertEqual(llm.callCount, 0, "挖掘/提案/反思角色会话都不应被调用")
        XCTAssertTrue(outcome.report.violations.contains {
            $0.contains("crashed")
        }, "必须有周期级 crashed 告警：\(outcome.report.violations)")
        XCTAssertNotNil(try CycleCheckpointStore.load(cycle: 1, root: root),
                        "降级周期保留检查点，便于环境修复后续跑")
    }

    func testMinimalCycleWithoutFailures() async throws {
        let (cfg, fixed) = config()
        let llm = RoleScriptedLLM { _ in "不应被调用" }
        let runner = VersionAwareRunner(baseVersion: "0", files: [])
        let orch = orchestrator(config: cfg, llm: llm, runner: runner, fixed: fixed)
        let outcome = try await orch.runCycle(1)

        XCTAssertEqual(llm.callCount, 0, "无失败无签名时不应调用任何角色会话")
        XCTAssertEqual(outcome.report.probesRun, 0)
        XCTAssertEqual(outcome.report.proposals, 0)
        XCTAssertEqual(outcome.report.accepted, 0)
        XCTAssertFalse(outcome.report.interrupted)
        XCTAssertEqual(outcome.report.hBefore, "0")
        XCTAssertEqual(outcome.report.hAfter, "0")
        XCTAssertTrue(FileManager.default.fileExists(atPath: reportFile(1).path))
        XCTAssertTrue(try lineage.history().contains { $0.decision == "initial" })
        XCTAssertNil(try CycleCheckpointStore.load(cycle: 1, root: root))
    }

    // MARK: ② 完整改进周期（失败 → 签名 → 提案 → 验收 → 合并 → 反思）

    func testFullCycleWithAcceptedProposal() async throws {
        let (cfg, fixed) = config(fixed: [probe("fp-in", holdout: false),
                                          probe("fp-out", holdout: true)])
        let llm = RoleScriptedLLM { system in
            if system.contains("角色 D") {
                return """
                [{"signature_id":"sig-1","c":"交付物缺失","q":"未创建产物就宣告完成",
                  "m":"skip_artifact_creation","support":2,
                  "representative_moments":[{"probe_id":"fp-in","moment":"step 1: 未交付"}],
                  "actionable":true,"suggested_scope":"INV"}]
                """
            }
            if system.contains("角色 E") {
                return """
                [{"proposal_id":"ep-1","scope":"INV","target_signature":"sig-1",
                  "edits":[{"component":"C2","file":"guardrails.md","op":"modify",
                            "diff":"新增收尾校验规则",
                            "content":"# 护栏（RSI 可编辑）\\n\\n## 收尾纪律\\n- 交付前必须重新打开并校验每个交付物。\\n"}],
                  "manifest":{"failure_pattern":"缺交付物","predicted_fixes":["fp-in"],
                             "predicted_regressions":[]},
                  "trace_citations":[{"probe_id":"fp-in","moment":"step 1: 未交付"}]}]
                """
            }
            if system.contains("角色 F") {
                return """
                {"edits":[{"component":"C2","proposal":"ep-1","change":"新增收尾校验规则",
                           "observed":"fp-in 与 fp-out 从挂到过","verdict":"helped"}],
                 "experience":{"cue":"当任务要求产出文件时","lesson":"收尾前重新打开校验交付物（C2）",
                               "component":"C2","evidence":["e1"],"confidence":"medium"}}
                """
            }
            return ""
        }
        let runner = VersionAwareRunner(baseVersion: "0",
                                        files: ["out.txt", "smoke.txt"])
        let orch = orchestrator(config: cfg, llm: llm, runner: runner,
                                fixed: fixed, smoke: smokeProbe())
        let outcome = try await orch.runCycle(1)

        XCTAssertEqual(outcome.report.signaturesMined, 1)
        XCTAssertEqual(outcome.report.proposals, 1)
        XCTAssertEqual(outcome.report.passedValidity, 1)
        XCTAssertEqual(outcome.report.accepted, 1)
        XCTAssertEqual(outcome.report.rolledBack, 0)
        XCTAssertFalse(outcome.report.interrupted)
        XCTAssertEqual(outcome.report.hBefore, "0")
        XCTAssertNotEqual(outcome.report.hAfter, "0", "合并后应产生新版本")
        XCTAssertEqual(outcome.report.librarySize, 1)
        XCTAssertEqual(outcome.verdicts.count, 1)
        XCTAssertEqual(outcome.acceptedProposals.map(\.proposalId), ["ep-1"])
        // 合并落谱系与记录；当前链接指向新版本。
        XCTAssertTrue(try lineage.history().contains { $0.decision == "accepted" })
        XCTAssertEqual(try components.currentVersion(), outcome.report.hAfter)
        let mergeRecord = root.appendingPathComponent("proposals/merge_cycle_0001.json")
        XCTAssertTrue(FileManager.default.fileExists(atPath: mergeRecord.path))
        // 可重放审计：摘要仍是 cycle_0001.json，明细落 cycle_0001/。
        let detail = root.appendingPathComponent("reports/cycle_0001", isDirectory: true)
        for name in ["report.json", "base_suite.json", "cand_suites.json", "per_probe.json",
                     "sign_tests.json", "decisions.json", "backcheck.json", "config.json",
                     "fixtures.json", "llm_outputs.json", "audit.json"] {
            XCTAssertTrue(FileManager.default.fileExists(atPath:
                detail.appendingPathComponent(name).path), "缺少审计文件 \(name)")
        }
        let audit = try XCTUnwrap(outcome.audit)
        XCTAssertTrue(audit.llmOutputs.contains { $0.role == "角色 D" })
        XCTAssertTrue(audit.llmOutputs.contains { $0.role == "角色 E" })
        XCTAssertTrue(audit.llmOutputs.contains { $0.role == "角色 F" })
        XCTAssertFalse(audit.perProbe.isEmpty)
    }

    // MARK: ②b 探针预算缩放（避免本机慢模型大量超时压平基线）

    func testScaledProbesMultipliesBudgetAndClamps() {
        let probe = FixedProbe(
            spec: ProbeSpec(probeId: "fp-scale", tier: .fixed, domain: "办公",
                            taskSpec: "生成 out.txt", successCriteria: ["out.txt 存在"],
                            expectedArtifacts: ["out.txt"],
                            budget: ProbeBudget(maxTurns: 20, maxSeconds: 100,
                                                maxToolCalls: 40)),
            fixtureFiles: [:],
            checker: { ctx in ProbeCheck().bind(ctx).artifactExists("out.txt").result() })

        let doubled = SPAROrchestrator.scaledProbes([probe], factor: 2.0)[0]
        XCTAssertEqual(doubled.spec.budget.maxTurns, 40)
        XCTAssertEqual(doubled.spec.budget.maxSeconds, 200)
        XCTAssertEqual(doubled.spec.budget.maxToolCalls, 80)
        XCTAssertEqual(doubled.spec.taskSpec, probe.spec.taskSpec, "缩放不应改写任务定义")

        // 超过上限按 5.0 钳制。
        let clamped = SPAROrchestrator.scaledProbes([probe], factor: 99)[0]
        XCTAssertEqual(clamped.spec.budget.maxTurns, 100)
        XCTAssertEqual(clamped.spec.budget.maxSeconds, 500)
        XCTAssertEqual(clamped.spec.budget.maxToolCalls, 200)

        // 秒数硬上限 900：300 × 5 = 1500 → 900。
        let longProbe = FixedProbe(
            spec: ProbeSpec(probeId: "fp-long", tier: .fixed, domain: "办公",
                            taskSpec: "生成 out.txt", successCriteria: ["out.txt 存在"],
                            expectedArtifacts: ["out.txt"],
                            budget: ProbeBudget(maxTurns: 10, maxSeconds: 300,
                                                maxToolCalls: 10)),
            fixtureFiles: [:], checker: probe.checker)
        let longScaled = SPAROrchestrator.scaledProbes([longProbe], factor: 5.0)[0]
        XCTAssertEqual(longScaled.spec.budget.maxSeconds, 900)

        // factor == 1.0 原样返回，避免无意义重建。
        XCTAssertEqual(SPAROrchestrator.scaledProbes([probe], factor: 1.0)[0].spec.budget,
                       probe.spec.budget)
    }

    // MARK: ③ 抢占 → 检查点 → 续跑
    func testInterruptionCheckpointAndResume() async throws {
        let (cfg, fixed) = config(fixed: [probe("fp-in", holdout: false)])
        let llm = RoleScriptedLLM { _ in "[]" }
        let runner = InterruptingRunner(scheduler: scheduler, shouldInterrupt: true,
                                        writes: true)
        let orch = orchestrator(config: cfg, llm: llm, runner: runner, fixed: fixed)

        // 第一次：执行期间发生交互 ⇒ 探针边界中断。
        let first = try await orch.runCycle(3)
        XCTAssertTrue(first.report.interrupted, "用户交互应抢占周期")
        let checkpoint = try XCTUnwrap(CycleCheckpointStore.load(cycle: 3, root: root))
        XCTAssertEqual(checkpoint.completedProbeIds, ["fp-in"])
        XCTAssertEqual(checkpoint.trajectories.count, 1)

        // 第二次：同周期续跑，跳过已完成探针，正常收尾。
        let second = try await orch.runCycle(3)
        XCTAssertFalse(second.report.interrupted)
        XCTAssertEqual(second.report.probesRun, 1, "续跑复用检查点轨迹，不再重跑")
        XCTAssertNil(try CycleCheckpointStore.load(cycle: 3, root: root),
                     "周期完成后检查点应清除")
        XCTAssertEqual(runner.callCount, 1, "续跑不应重新执行已完成探针")
        XCTAssertEqual(llm.callCount, 0, "全部探针通过 ⇒ 无需挖掘/提案")
    }

    // MARK: ④ 预算闸门

    /// 评测顺序：定向探针优先（held-in 改进信号），固定探针按周期轮转起点
    /// （预算闸门截断时不再总是丢掉同一批尾部哨兵）。
    func testEvalOrderPutsTargetedFirstAndRotatesFixed() {
        let fixed = [probe("fp-1", holdout: true), probe("fp-2", holdout: true),
                     probe("fp-3", holdout: true)]
        let designed = [
            FixedProbe(spec: ProbeSpec(probeId: "n-1", tier: .novel, domain: "办公",
                                       taskSpec: "新颖", successCriteria: ["c"],
                                       expectedArtifacts: ["out.txt"]),
                       fixtureFiles: [:],
                       checker: { ctx in ProbeCheck().bind(ctx).artifactExists("out.txt").result() }),
            FixedProbe(spec: ProbeSpec(probeId: "p-t1", tier: .targeted, domain: "办公",
                                       taskSpec: "定向", successCriteria: ["c"],
                                       expectedArtifacts: ["out.txt"],
                                       targetSignature: "sig-1"),
                       fixtureFiles: [:],
                       checker: { ctx in ProbeCheck().bind(ctx).artifactExists("out.txt").result() }),
        ]
        let order = SPAROrchestrator.evalOrder(fixed: fixed, designed: designed, cycle: 1)
        XCTAssertEqual(order.map(\.spec.probeId),
                       ["p-t1", "n-1", "fp-2", "fp-3", "fp-1"])
        // 周期 0 不轮转。
        XCTAssertEqual(SPAROrchestrator.evalOrder(fixed: fixed, designed: [],
                                                  cycle: 0).map(\.spec.probeId),
                       ["fp-1", "fp-2", "fp-3"])
    }

    /// 被抢占取消的轨迹不是 harness 失败证据：不进基线套件、不计入探针次数。
    func testCancelledTrajectoriesExcludedFromSuite() async throws {
        var cfg = SPARConfig.default
        cfg.probes.targetedPerCycle = 0
        cfg.probes.novelPerCycle = 0
        cfg.proposals.reps = 1
        let cancelledProbe = FixedProbe(
            spec: ProbeSpec(probeId: "fp-cancel", tier: .fixed, domain: "办公",
                            taskSpec: "取消任务", successCriteria: ["out.txt 存在"],
                            expectedArtifacts: ["out.txt"], holdout: true),
            fixtureFiles: [:],
            checker: { ctx in ProbeCheck().bind(ctx).artifactExists("out.txt").result() })
        let okProbe = probe("fp-ok", holdout: true)
        let llm = RoleScriptedLLM { _ in "[]" }
        let runner = CancellingRunner(cancelledTaskSpec: "取消任务")
        let orch = orchestrator(config: cfg, llm: llm, runner: runner,
                                fixed: [cancelledProbe, okProbe])
        let outcome = try await orch.runCycle(5)

        XCTAssertEqual(outcome.report.probesRun, 1, "取消轨迹不计入探针次数")
        XCTAssertTrue(outcome.report.violations.contains { $0.contains("剔除被抢占取消的轨迹") },
                      "必须有周期级留痕：\(outcome.report.violations)")
        XCTAssertEqual(llm.callCount, 0, "取消轨迹不得进失败挖掘")
    }

    func testBudgetGateStopsProbeLoop() async throws {
        var cfg = SPARConfig.default
        cfg.probes.targetedPerCycle = 0
        cfg.probes.novelPerCycle = 0
        cfg.proposals.reps = 1
        cfg.idle.maxProbeRunsPerCycle = 1
        let fixed = [probe("fp-a", holdout: true), probe("fp-b", holdout: true)]
        let llm = RoleScriptedLLM { _ in "[]" }
        let runner = VersionAwareRunner(baseVersion: "0", files: ["out.txt"])
        let orch = orchestrator(config: cfg, llm: llm, runner: runner, fixed: fixed)
        let outcome = try await orch.runCycle(4)
        XCTAssertEqual(outcome.report.probesRun, 1, "预算闸门应只允许 1 次探针执行")
        XCTAssertTrue(outcome.report.violations.contains { $0.contains("探针预算闸门") })
    }
}
