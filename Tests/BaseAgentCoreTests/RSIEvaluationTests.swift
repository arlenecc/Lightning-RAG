import XCTest
@testable import BaseAgentCore

// MARK: - P3 测试：评测 / 非回归门 / 回验 / 合并
// 全部用临时目录隔离 + 脚本化/交付物 runner，不依赖真实模型。
// 覆盖：双分集聚合与 reps 均值、退役跳过、异常记违规；非回归门的
// 聚合分差与二项符号检验（含零差剔除与方向判定）；回验的 keep/rollback
// 与谱系回滚；合并器的冲突检测、谱系/记录落盘与 dryRun。

// MARK: - 候选评测器

final class CandidateEvaluatorTests: XCTestCase {
    private var root: URL!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-eval-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    /// 写交付物的 runner：模拟 headless agent 完成任务。
    private struct DeliverableRunner: HeadlessAgentRunner {
        func run(taskSpec: String, workspace: URL, harnessVersion: String,
                 budget: ProbeBudget) async throws -> HeadlessResult {
            try "done".data(using: .utf8)!
                .write(to: workspace.appendingPathComponent("out.txt"))
            return HeadlessResult(toolCalls: [],
                                  terminalState: TerminalState(steps: 1,
                                                               elapsedSec: 0.05,
                                                               exit: "completed"))
        }
    }

    /// 恒抛错的 runner：模拟沙盒/环境异常。
    private struct ThrowingRunner: HeadlessAgentRunner {
        func run(taskSpec: String, workspace: URL, harnessVersion: String,
                 budget: ProbeBudget) async throws -> HeadlessResult {
            throw URLError(.unknown)
        }
    }

    /// 记录同时在跑数量的 runner：验证并发上限确实生效。
    private final class ConcurrencyProbeRunner: HeadlessAgentRunner, @unchecked Sendable {
        private let lock = NSLock()
        private var current = 0
        private(set) var peak = 0
        private(set) var runs = 0

        func run(taskSpec: String, workspace: URL, harnessVersion: String,
                 budget: ProbeBudget) async throws -> HeadlessResult {
            lock.lock()
            current += 1
            runs += 1
            peak = max(peak, current)
            lock.unlock()
            try? await Task.sleep(nanoseconds: 20_000_000)
            lock.lock()
            current -= 1
            lock.unlock()
            try? "done".data(using: .utf8)!
                .write(to: workspace.appendingPathComponent("out.txt"))
            return HeadlessResult(toolCalls: [],
                                  terminalState: TerminalState(steps: 1,
                                                               elapsedSec: 0.02,
                                                               exit: "completed"))
        }
    }

    private func makeEvaluator(_ runner: HeadlessAgentRunner) -> CandidateEvaluator {
        CandidateEvaluator(executor: ProbeExecutor(runner: runner),
                           registry: ProbeRegistry(root: root),
                           sandboxesRoot: root.appendingPathComponent("sandboxes"))
    }

    private func probe(_ id: String, holdout: Bool = false,
                       checker: @escaping @Sendable (ProbeContext) -> CheckResult)
        -> FixedProbe {
        FixedProbe(spec: ProbeSpec(probeId: id,
                                   tier: holdout ? .fixed : .targeted,
                                   domain: "办公",
                                   taskSpec: "在 workspace 生成 out.txt",
                                   successCriteria: ["out.txt 存在"],
                                   expectedArtifacts: ["out.txt"],
                                   holdout: holdout),
                   checker: checker)
    }

    func testEvaluateAggregatesAcrossSplits() async throws {
        let evaluator = makeEvaluator(DeliverableRunner())
        let check: @Sendable (ProbeContext) -> CheckResult = { ctx in
            ProbeCheck().bind(ctx).fileExists("out.txt").result()
        }
        let probes = [probe("p-in", checker: check),
                      probe("p-out", holdout: true, checker: check)]
        let suite = try await evaluator.evaluate(harnessVersion: "0", probes: probes,
                                                 reps: 2)
        XCTAssertEqual(suite.report.probeScore("p-in", split: .heldIn), 1.0)
        XCTAssertEqual(suite.report.probeScore("p-out", split: .heldOut), 1.0)
        XCTAssertEqual(suite.report.mean(.heldIn), 1.0)
        XCTAssertEqual(suite.report.mean(.heldOut), 1.0)
        XCTAssertEqual(suite.trajectories.count, 4, "2 探针 × 2 重复")
        XCTAssertTrue(suite.violations.isEmpty)
    }

    /// 并发上限：maxParallel=1 时 reps 必须串行；不限（0）时保持旧行为全部并发。
    func testEvaluateRespectsMaxParallel() async throws {
        let check: @Sendable (ProbeContext) -> CheckResult = { ctx in
            ProbeCheck().bind(ctx).fileExists("out.txt").result()
        }
        let serial = ConcurrencyProbeRunner()
        let serialSuite = try await makeEvaluator(serial)
            .evaluate(harnessVersion: "0", probes: [probe("p-serial", checker: check)],
                      reps: 3, maxParallel: 1)
        XCTAssertEqual(serial.runs, 3)
        XCTAssertEqual(serial.peak, 1, "maxParallel=1 必须串行")
        XCTAssertEqual(serialSuite.trajectories.count, 3, "并发上限不得少跑 rep")

        let parallel = ConcurrencyProbeRunner()
        _ = try await makeEvaluator(parallel)
            .evaluate(harnessVersion: "0", probes: [probe("p-par", checker: check)],
                      reps: 3, maxParallel: 0)
        XCTAssertEqual(parallel.peak, 3, "maxParallel=0 保持旧行为（全部并发）")
    }

    func testEvaluateRepsMeanScoring() async throws {        let evaluator = makeEvaluator(DeliverableRunner())
        // rep1 得 1.0，rep2 得 0.5 ⇒ 探针均值 0.75。
        let checker: @Sendable (ProbeContext) -> CheckResult = { ctx in
            CheckResult(passed: true, score: ctx.trajectory.rep == 1 ? 1.0 : 0.5)
        }
        let suite = try await evaluator.evaluate(harnessVersion: "0",
                                                 probes: [probe("p-mean",
                                                               checker: checker)],
                                                 reps: 2)
        XCTAssertEqual(suite.report.probeScore("p-mean", split: .heldIn) ?? -1,
                       0.75, accuracy: 1e-9)
        XCTAssertEqual(suite.report.mean(.heldIn) ?? -1, 0.75, accuracy: 1e-9)
    }

    func testEvaluateFailedProbeScoresZero() async throws {
        // 空 runner 不产出交付物 ⇒ 检查器失败 ⇒ 0 分。
        let evaluator = makeEvaluator(ScriptedAgentRunner(script: []))
        let suite = try await evaluator.evaluate(harnessVersion: "0",
                                                 probes: [probe("p-fail") { ctx in
                                                     ProbeCheck().bind(ctx)
                                                         .fileExists("out.txt").result()
                                                 }],
                                                 reps: 1)
        XCTAssertEqual(suite.report.probeScore("p-fail", split: .heldIn), 0.0)
        XCTAssertEqual(suite.report.mean(.heldIn), 0.0)
        XCTAssertFalse(suite.trajectories[0].passed)
    }

    func testEvaluateSkipsRetiredProbes() async throws {
        let registry = ProbeRegistry(root: root)
        try registry.register(ProbeStatus(probeId: "p-retired", tier: .novel,
                                          retired: true))
        let evaluator = CandidateEvaluator(
            executor: ProbeExecutor(runner: DeliverableRunner()),
            registry: registry,
            sandboxesRoot: root.appendingPathComponent("sandboxes"))
        let check: @Sendable (ProbeContext) -> CheckResult = { ctx in
            ProbeCheck().bind(ctx).fileExists("out.txt").result()
        }
        let suite = try await evaluator.evaluate(
            harnessVersion: "0",
            probes: [probe("p-retired", checker: check),
                     probe("p-active", checker: check)],
            reps: 1)
        XCTAssertEqual(suite.trajectories.map(\.probeId), ["p-active"],
                       "退役探针不得执行")
        XCTAssertNil(suite.report.probeScore("p-retired", split: .heldIn))
    }

    func testEvaluateRunErrorRecordedAsViolation() async throws {
        let evaluator = makeEvaluator(ThrowingRunner())
        let suite = try await evaluator.evaluate(harnessVersion: "0",
                                                 probes: [probe("p-boom") { _ in
                                                     CheckResult(passed: false, score: 0)
                                                 }],
                                                 reps: 2)
        XCTAssertEqual(suite.violations.count, 2, "每次异常重复都记违规")
        XCTAssertEqual(suite.report.probeScore("p-boom", split: .heldIn), 0.0)
    }
}

// MARK: - 非回归门

final class NonRegressionGateTests: XCTestCase {

    private func report(version: String, heldIn: [String: Double],
                        heldOut: [String: Double]) -> EvalReport {
        var splitScores: [String: [String: Double]] = [:]
        var aggregate: [String: Double] = [:]
        if !heldIn.isEmpty {
            splitScores["held_in"] = heldIn
            aggregate["held_in"] = heldIn.values.reduce(0, +) / Double(heldIn.count)
        }
        if !heldOut.isEmpty {
            splitScores["held_out"] = heldOut
            aggregate["held_out"] = heldOut.values.reduce(0, +) / Double(heldOut.count)
        }
        return EvalReport(harnessVersion: version, splitScores: splitScores,
                          aggregate: aggregate, reps: 2)
    }

    private func heldOut(_ count: Int, value: Double) -> [String: Double] {
        Dictionary(uniqueKeysWithValues: (1...count).map { ("p\($0)", value) })
    }

    func testAcceptWhenBothSplitsImprove() {
        let gate = NonRegressionGate()
        let base = report(version: "base", heldIn: ["a": 0.5], heldOut: heldOut(3, value: 0.5))
        let cand = report(version: "cand", heldIn: ["a": 0.7], heldOut: heldOut(3, value: 0.6))
        let decision = gate.decide(base: base, cand: cand)
        XCTAssertTrue(decision.accepted, decision.reason)
        XCTAssertEqual(decision.deltaIn, 0.2, accuracy: 1e-9)
        XCTAssertEqual(decision.deltaOut, 0.1, accuracy: 1e-9)
        XCTAssertFalse(decision.significantRegression)
    }

    func testRejectWhenHeldInDrops() {
        let gate = NonRegressionGate()
        let base = report(version: "base", heldIn: ["a": 0.5], heldOut: heldOut(3, value: 0.5))
        let cand = report(version: "cand", heldIn: ["a": 0.4], heldOut: heldOut(3, value: 0.6))
        let decision = gate.decide(base: base, cand: cand)
        XCTAssertFalse(decision.accepted)
        XCTAssertTrue(decision.reason.contains("held-in") || decision.reason.contains("分差"))
    }

    func testRejectSignificantRegressionDespiteAggregateImprovement() {
        // held-out 10 探针：9 个微降、1 个大涨 ⇒ 聚合为正；
        // 但符号检验 n=10, k=9 负差占多数（p≈0.0215 < 0.05）⇒ 显著回归。
        let gate = NonRegressionGate()
        let base = report(version: "base", heldIn: ["a": 0.5], heldOut: heldOut(10, value: 0.5))
        var scores = heldOut(10, value: 0.49)
        scores["p10"] = 0.9
        let cand = report(version: "cand", heldIn: ["a": 0.7], heldOut: scores)
        let decision = gate.decide(base: base, cand: cand)
        XCTAssertFalse(decision.accepted)
        XCTAssertTrue(decision.significantRegression)
        XCTAssertTrue(decision.deltaOut > 0, "聚合为正但方向分散仍判回归")
    }

    func testSignificantPositiveTailIsNotRegression() {
        // 9 升 1 降：p 同样显著但负差是少数（k=1 < n−k）⇒ 非回归，可接受。
        let gate = NonRegressionGate()
        let base = report(version: "base", heldIn: ["a": 0.5], heldOut: heldOut(10, value: 0.5))
        var scores = heldOut(10, value: 0.55)
        scores["p10"] = 0.45
        let cand = report(version: "cand", heldIn: ["a": 0.7], heldOut: scores)
        let decision = gate.decide(base: base, cand: cand)
        XCTAssertTrue(decision.accepted, decision.reason)
        XCTAssertFalse(decision.significantRegression)
    }

    func testTiesExcludedFromSignTest() {
        // 全零差：n=0 ⇒ 无显著回归；held-in 提升即可接受。
        let gate = NonRegressionGate()
        let base = report(version: "base", heldIn: ["a": 0.5], heldOut: heldOut(4, value: 0.5))
        let cand = report(version: "cand", heldIn: ["a": 0.7], heldOut: heldOut(4, value: 0.5))
        let decision = gate.decide(base: base, cand: cand)
        XCTAssertTrue(decision.accepted, decision.reason)
    }

    func testMissingSplitRejected() {
        let gate = NonRegressionGate()
        let base = report(version: "base", heldIn: ["a": 0.5], heldOut: heldOut(3, value: 0.5))
        let cand = report(version: "cand", heldIn: ["a": 0.7], heldOut: [:])
        let decision = gate.decide(base: base, cand: cand)
        XCTAssertFalse(decision.accepted)
        XCTAssertTrue(decision.reason.contains("分集数据缺失"))
    }

    func testMinDeltaEnforced() {
        let gate = NonRegressionGate(minDelta: 0.1)
        let base = report(version: "base", heldIn: ["a": 0.5], heldOut: heldOut(3, value: 0.5))
        let cand = report(version: "cand", heldIn: ["a": 0.55], heldOut: heldOut(3, value: 0.7))
        let decision = gate.decide(base: base, cand: cand)
        XCTAssertFalse(decision.accepted, "di=0.05 < minDelta=0.1 必须拒绝")
    }

    func testHeldOutOnlyRequiresExplicitMode() {
        let base = report(version: "base", heldIn: [:], heldOut: heldOut(3, value: 0.5))
        let cand = report(version: "cand", heldIn: [:], heldOut: heldOut(3, value: 0.7))
        let strict = NonRegressionGate().decide(base: base, cand: cand)
        XCTAssertFalse(strict.accepted, "默认仍需双分集")
        let relaxed = NonRegressionGate(allowMissingHeldIn: true).decide(base: base, cand: cand)
        XCTAssertTrue(relaxed.accepted, relaxed.reason)
        XCTAssertTrue(relaxed.reason.contains("按 held-out 单独判定"))
        // 显式模式不绕过回归检查。
        var regressed = heldOut(10, value: 0.49)
        regressed["p10"] = 0.9
        let blocked = NonRegressionGate(allowMissingHeldIn: true).decide(
            base: report(version: "base", heldIn: [:], heldOut: heldOut(10, value: 0.5)),
            cand: report(version: "cand", heldIn: [:], heldOut: regressed))
        XCTAssertFalse(blocked.accepted)
        XCTAssertTrue(blocked.significantRegression)
    }

    func testTwoSidedBinomialP() {
        // P 双侧 = 2×P(X≥9 | Bin(10, 0.5)) = 2×11/1024。
        XCTAssertEqual(NonRegressionGate.twoSidedBinomialP(n: 10, k: 9),
                       22.0 / 1024.0, accuracy: 1e-12)
        XCTAssertEqual(NonRegressionGate.twoSidedBinomialP(n: 10, k: 1),
                       22.0 / 1024.0, accuracy: 1e-12, "对称性")
        XCTAssertEqual(NonRegressionGate.twoSidedBinomialP(n: 0, k: 0), 1.0)
    }
}

// MARK: - 预测回验门

final class PredictionBackcheckerTests: XCTestCase {
    private var root: URL!
    private var components: HarnessComponents!
    private var lineage: Lineage!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-back-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        components = HarnessComponents(root: root)
        lineage = Lineage(root: root)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    private func traj(_ probeId: String, passed: Bool, rep: Int = 1) -> Trajectory {
        Trajectory(probeId: probeId, harnessVersion: "h", rep: rep, toolCalls: [],
                   deliverables: [:],
                   terminalState: TerminalState(steps: 1, elapsedSec: 1, exit: "completed"),
                   check: CheckResult(passed: passed, score: passed ? 1 : 0))
    }

    private func suite(_ trajectories: [Trajectory]) -> SuiteResult {
        SuiteResult(report: EvalReport(harnessVersion: "h"),
                    trajectories: trajectories)
    }

    func testVerifiedFixAndNoRegressionKeeps() {
        let backchecker = PredictionBackchecker(components: components)
        let results = backchecker.backcheck(
            [("ep-1", Manifest(failurePattern: "模式",
                               predictedFixes: ["p1"],
                               predictedRegressions: ["p2"]))],
            current: suite([traj("p1", passed: true), traj("p2", passed: true)]))
        XCTAssertEqual(results.count, 1)
        XCTAssertTrue(results[0].predictedFixVerified)
        XCTAssertFalse(results[0].predictedRegressionHit)
        XCTAssertEqual(results[0].action, "keep")
    }

    func testUnverifiedFixRollsBack() {
        let backchecker = PredictionBackchecker(components: components)
        let results = backchecker.backcheck(
            [("ep-1", Manifest(failurePattern: "模式", predictedFixes: ["p1"]))],
            current: suite([traj("p1", passed: false)]))
        XCTAssertFalse(results[0].predictedFixVerified)
        XCTAssertEqual(results[0].action, "rollback")
    }

    func testRegressionHitRollsBack() {
        let backchecker = PredictionBackchecker(components: components)
        let results = backchecker.backcheck(
            [("ep-1", Manifest(failurePattern: "模式",
                               predictedFixes: ["p1"],
                               predictedRegressions: ["p2"]))],
            current: suite([traj("p1", passed: true), traj("p2", passed: false)]))
        XCTAssertTrue(results[0].predictedFixVerified)
        XCTAssertTrue(results[0].predictedRegressionHit)
        XCTAssertEqual(results[0].action, "rollback")
    }

    func testVacuousManifestIsUndetermined() {
        let backchecker = PredictionBackchecker(components: components)
        let results = backchecker.backcheck(
            [("ep-1", Manifest(failurePattern: "模式"))],
            current: suite([traj("p1", passed: false)]))
        XCTAssertFalse(results[0].predictedFixVerified)
        XCTAssertEqual(results[0].fixStatus, .undetermined)
        XCTAssertEqual(results[0].action, "undetermined", "空 fixProbes 不得自动 keep")
    }

    func testAbsentProbeIsUndetermined() {
        // p3 已饱和退役、不在本周期评测中 ⇒ 无可回验证据，不宣称兑现也不自动 keep。
        let backchecker = PredictionBackchecker(components: components)
        let results = backchecker.backcheck(
            [("ep-1", Manifest(failurePattern: "模式", predictedFixes: ["p3"]))],
            current: suite([traj("p1", passed: true)]))
        XCTAssertFalse(results[0].predictedFixVerified)
        XCTAssertEqual(results[0].fixStatus, .undetermined)
        XCTAssertEqual(results[0].action, "undetermined")
    }

    func testStrictAllRepsMustPass() {
        let backchecker = PredictionBackchecker(components: components)
        let results = backchecker.backcheck(
            [("ep-1", Manifest(failurePattern: "模式", predictedFixes: ["p1"]))],
            current: suite([traj("p1", passed: true, rep: 1),
                            traj("p1", passed: false, rep: 2)]))
        XCTAssertFalse(results[0].predictedFixVerified, "任一重复失败即未兑现")
        XCTAssertEqual(results[0].action, "rollback")
    }

    /// current 链接切换必须原子且不留临时文件：连续切换两次后仍只有一个 current，
    /// 且没有 current.tmp-* 残留（rename 覆盖语义）。
    func testUpdateCurrentLinkIsAtomicAndLeavesNoTemp() throws {
        try components.ensureDefaultTree()
        let edit = HarnessEdit(component: .c4ToolGuidance,
                               filePath: "tool_guidance.md", op: .modify,
                               diff: "加规则", content: "# 工具使用指引\n\n新规则\n")
        let v1 = try components.applyEdits([edit], from: "0")
        try components.updateCurrentLink(to: v1)
        try components.updateCurrentLink(to: "0")
        XCTAssertEqual(try components.currentVersion(), "0")
        let dir = root.appendingPathComponent("components")
        let leftovers = (try? FileManager.default.contentsOfDirectory(atPath: dir.path))?
            .filter { $0.hasPrefix("current.tmp-") } ?? []
        XCTAssertTrue(leftovers.isEmpty, "临时链接必须被 rename 消费：\(leftovers)")
        XCTAssertEqual(components.readableCurrentVersion(), "0")
    }

    func testRollbackMovesCurrentToParentVersion() throws {        try components.ensureDefaultTree()
        // 真实初始化：谱系首节点为初始版本 v0。
        try lineage.append(LineageNode(version: "0", parent: nil, cycle: 0,
                                       appliedProposals: [],
                                       deltaIn: 0, deltaOut: 0,
                                       decision: "accepted", timestamp: "t0"))
        let edit = HarnessEdit(component: .c4ToolGuidance,
                               filePath: "tool_guidance.md", op: .modify,
                               diff: "加规则", content: "# 工具使用指引\n\n新规则\n")
        let v1 = try components.applyEdits([edit], from: "0")
        try lineage.append(LineageNode(version: v1, parent: "0", cycle: 1,
                                       appliedProposals: ["ep-1"],
                                       deltaIn: 0.1, deltaOut: 0.05,
                                       decision: "accepted", timestamp: "t"))
        try components.updateCurrentLink(to: v1)

        let backchecker = PredictionBackchecker(components: components)
        let rolled = try backchecker.rollback(proposalIds: ["ep-1"], cycle: 2,
                                              lineage: lineage)
        XCTAssertEqual(rolled, "0")
        XCTAssertEqual(try components.currentVersion(), "0", "current 链接指回父版本")
        XCTAssertEqual(try lineage.history().last?.decision, "rolled_back")
    }

    func testRollbackUnknownProposalReturnsNil() throws {
        try components.ensureDefaultTree()
        let backchecker = PredictionBackchecker(components: components)
        let rolled = try backchecker.rollback(proposalIds: ["ep-9"], cycle: 2,
                                              lineage: lineage)
        XCTAssertNil(rolled)
    }

    func testRollbackDisabledIsNoOp() throws {
        try components.ensureDefaultTree()
        let edit = HarnessEdit(component: .c4ToolGuidance,
                               filePath: "tool_guidance.md", op: .modify,
                               diff: "加规则", content: "# 工具使用指引\n\n新规则\n")
        let v1 = try components.applyEdits([edit], from: "0")
        try lineage.append(LineageNode(version: v1, parent: "0", cycle: 1,
                                       appliedProposals: ["ep-1"],
                                       deltaIn: 0.1, deltaOut: 0.05,
                                       decision: "accepted", timestamp: "t"))
        try components.updateCurrentLink(to: v1)
        let backchecker = PredictionBackchecker(components: components,
                                                rollbackEnabled: false)
        XCTAssertNil(try backchecker.rollback(proposalIds: ["ep-1"], cycle: 2,
                                              lineage: lineage))
        XCTAssertEqual(try components.currentVersion(), v1)
    }
}

// MARK: - 提案合并器

final class ProposalMergerTests: XCTestCase {
    private var root: URL!
    private var components: HarnessComponents!
    private var lineage: Lineage!
    private var merger: ProposalMerger!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-merge-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        components = HarnessComponents(root: root)
        lineage = Lineage(root: root)
        merger = ProposalMerger(components: components, lineage: lineage, root: root)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    private func makeProposal(_ id: String, edits: [HarnessEdit],
                              fixes: [String] = [],
                              regressions: [String] = []) -> Proposal {
        Proposal(proposalId: id, scope: .INV, targetSignature: "sig-1", edits: edits,
                 manifest: Manifest(failurePattern: "模式-\(id)",
                                    predictedFixes: fixes,
                                    predictedRegressions: regressions),
                 traceCitations: [])
    }

    func testMergesMultipleProposalsIntoOneVersion() throws {
        try components.ensureDefaultTree()
        let skill = HarnessEdit(component: .c6Skills,
                                filePath: "skills/verify/SKILL.md", op: .create,
                                diff: "新增技能",
                                content: "---\nname: verify\n---\n收尾前校验。")
        let guidance = HarnessEdit(component: .c4ToolGuidance,
                                   filePath: "tool_guidance.md", op: .modify,
                                   diff: "触发技能",
                                   content: "# 工具使用指引\n\n收尾触发 verify\n")
        let p1 = makeProposal("ep-1", edits: [skill], fixes: ["f1"])
        let p2 = makeProposal("ep-2", edits: [guidance],
                              fixes: ["f2", "f3"], regressions: ["r1"])
        let decisions = [
            "ep-1": AcceptanceDecision(accepted: true, deltaIn: 0.1, deltaOut: 0.05,
                                       significantRegression: false, reason: "ok"),
            "ep-2": AcceptanceDecision(accepted: true, deltaIn: 0.3, deltaOut: 0.15,
                                       significantRegression: false, reason: "ok"),
        ]
        let record = try merger.merge([p1, p2], decisions: decisions, cycle: 1)

        XCTAssertNotEqual(record.version, "0")
        XCTAssertEqual(record.parent, "0")
        XCTAssertEqual(Set(record.proposalIds), ["ep-1", "ep-2"])
        // 合并 manifest 是预测并集（排序）。
        XCTAssertEqual(record.manifest.predictedFixes, ["f1", "f2", "f3"])
        XCTAssertEqual(record.manifest.predictedRegressions, ["r1"])
        // 树内容：两个编辑都生效。
        XCTAssertEqual(try components.currentVersion(), record.version)
        XCTAssertTrue(try components.readFile("skills/verify/SKILL.md",
                                              version: record.version).contains("verify"))
        XCTAssertTrue(try components.readFile("tool_guidance.md",
                                              version: record.version).contains("收尾触发"))
        // 谱系节点。
        let node = try lineage.history().last
        XCTAssertEqual(node?.decision, "accepted")
        XCTAssertEqual(Set(node?.appliedProposals ?? []), ["ep-1", "ep-2"])
        XCTAssertEqual(node?.deltaIn ?? -1, 0.2, accuracy: 1e-9, "delta 取均值")
        // 合并记录落盘。
        let recordFile = root.appendingPathComponent("proposals/merge_cycle_0001.json")
        XCTAssertTrue(FileManager.default.fileExists(atPath: recordFile.path))
    }

    func testMergeRecordKeepsPerProposalManifests() throws {
        try components.ensureDefaultTree()
        let skill = HarnessEdit(component: .c6Skills,
                                filePath: "skills/verify/SKILL.md", op: .create,
                                diff: "新增技能",
                                content: "---\nname: verify\n---\n收尾前校验。")
        let guidance = HarnessEdit(component: .c4ToolGuidance,
                                   filePath: "tool_guidance.md", op: .modify,
                                   diff: "触发技能",
                                   content: "# 工具使用指引\n\n收尾触发 verify\n")
        let record = try merger.merge(
            [makeProposal("ep-1", edits: [skill], fixes: ["f1"]),
             makeProposal("ep-2", edits: [guidance], fixes: ["f2"], regressions: ["r2"])],
            decisions: [:], cycle: 2)
        XCTAssertEqual(record.manifestsByProposal["ep-1"]?.predictedFixes, ["f1"])
        XCTAssertEqual(record.manifestsByProposal["ep-2"]?.predictedRegressions, ["r2"])
        // 落盘读回仍保持逐提案归因（不是并集复制）。
        let url = root.appendingPathComponent("proposals/merge_cycle_0002.json")
        let decoded = try JSONDecoder().decode(ProposalMerger.MergeRecord.self,
                                              from: Data(contentsOf: url))
        XCTAssertEqual(decoded.manifestsByProposal["ep-1"]?.predictedFixes, ["f1"])
        XCTAssertEqual(decoded.manifestsByProposal["ep-2"]?.predictedFixes, ["f2"])
    }

    func testConflictOnSameFileThrows() throws {
        try components.ensureDefaultTree()
        let edit1 = HarnessEdit(component: .c4ToolGuidance,
                                filePath: "tool_guidance.md", op: .modify,
                                diff: "规则 A", content: "# 工具使用指引\n\nA\n")
        let edit2 = HarnessEdit(component: .c4ToolGuidance,
                                filePath: "tool_guidance.md", op: .modify,
                                diff: "规则 B", content: "# 工具使用指引\n\nB\n")
        XCTAssertThrowsError(try merger.merge(
            [makeProposal("ep-1", edits: [edit1]),
             makeProposal("ep-2", edits: [edit2])],
            decisions: [:], cycle: 1)) { error in
            guard case MergeError.conflict(let message) = error else {
                return XCTFail("错误类型不符：\(error)")
            }
            XCTAssertTrue(message.contains("tool_guidance.md"))
        }
        // 失败合并不得留下任何痕迹。
        XCTAssertEqual(try components.currentVersion(), "0")
        XCTAssertTrue(try lineage.history().isEmpty)
    }

    func testEmptyProposalsThrows() {
        XCTAssertThrowsError(try merger.merge([], decisions: [:], cycle: 1)) { error in
            guard case MergeError.emptyProposals = error else {
                return XCTFail("错误类型不符：\(error)")
            }
        }
    }

    func testDryRunSkipsPersistence() throws {
        try components.ensureDefaultTree()
        let edit = HarnessEdit(component: .c4ToolGuidance,
                               filePath: "tool_guidance.md", op: .modify,
                               diff: "dry", content: "# 工具使用指引\n\ndry\n")
        let record = try merger.merge([makeProposal("ep-1", edits: [edit])],
                                      decisions: [:], cycle: 1, dryRun: true)
        XCTAssertNotEqual(record.version, "0")
        XCTAssertEqual(try components.currentVersion(), "0", "dryRun 不更新 current")
        XCTAssertTrue(try lineage.history().isEmpty, "dryRun 不落谱系")
        let recordFile = root.appendingPathComponent("proposals/merge_cycle_0001.json")
        XCTAssertFalse(FileManager.default.fileExists(atPath: recordFile.path),
                       "dryRun 不落合并记录")
    }
}
