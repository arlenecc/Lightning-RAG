import XCTest
@testable import BaseAgentCore

/// P1 探针层定向测试：固定探针库、断言 DSL、注册表、执行器。
final class RSIFixedProbesTests: XCTestCase {
    private var root: URL!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-p1-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    // MARK: 固定探针库

    func testBankHasThirtyUniqueHoldoutProbes() {
        XCTAssertEqual(FixedProbeBank.all.count, 30)
        XCTAssertEqual(Set(FixedProbeBank.allIds).count, 30, "探针 id 必须唯一")
        for probe in FixedProbeBank.all {
            XCTAssertTrue(probe.spec.holdout, "固定探针必须全部 held-out")
            XCTAssertEqual(probe.spec.tier, .fixed)
        }
    }

    func testFreezeWritesSpecsAndFixturesUnderFrozenPath() throws {
        let frozen = try FixedProbeBank.freeze(into: root)
        XCTAssertEqual(frozen.count, 30)
        let guardObject = FrozenAnchorGuard(root: root)
        for (spec, fixtureDir) in frozen.prefix(3) {
            let specPath = root.appendingPathComponent(
                "probes_fixed/\(spec.probeId)/spec.json")
            XCTAssertTrue(FileManager.default.fileExists(atPath: specPath.path))
            // fixture 目录与探针声明的 fixture 文件一致（有则有、无则无）。
            let probe = FixedProbeBank.byId(spec.probeId)!
            let fixtureFiles = (try? FileManager.default
                .contentsOfDirectory(atPath: fixtureDir.path)) ?? []
            XCTAssertEqual(fixtureFiles.isEmpty, probe.fixtureFiles.isEmpty,
                           "\(spec.probeId) fixture 落盘不一致")
            XCTAssertTrue(guardObject.isProtected("probes_fixed/\(spec.probeId)/spec.json"))
        }
    }

    // MARK: 断言 DSL

    private func context(workspace: URL, output: URL,
                         calls: [ToolCallRecord] = [],
                         exit: String = "completed") -> ProbeContext {
        let traj = Trajectory(probeId: "t", harnessVersion: "0", rep: 1,
                              toolCalls: calls, deliverables: [:],
                              terminalState: TerminalState(steps: calls.count,
                                                           elapsedSec: 1, exit: exit),
                              check: CheckResult(passed: true, score: 1))
        return ProbeContext(workspace: workspace, output: output, trajectory: traj)
    }

    private func record(_ name: String, _ output: String,
                        success: Bool = true) -> ToolCallRecord {
        ToolCallRecord(ts: "2026-12-07T00:00:00Z", name: name,
                       arguments: "{}", success: success, output: output)
    }

    func testDSLFileAndTrajectoryAssertions() throws {
        let workspace = root.appendingPathComponent("ws")
        let output = root.appendingPathComponent("out")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        try "TOKEN token Token TOKEN\n".write(to: workspace.appendingPathComponent("text.txt"),
                                              atomically: true, encoding: .utf8)

        let ctx = context(workspace: workspace, output: output,
                          calls: [record("shell_run", "3")])
        let check = ProbeCheck().bind(ctx)
            .fileExists("text.txt")
            .fileContains("text.txt", "TOKEN")
            .fileMissing("ghost.txt")
            .usedTool("shell_run")
            .avoidedTool("code_run")
            .stepsAtMost(3)
            .allToolCallsSucceeded()
            .result()
        XCTAssertTrue(check.passed, check.reasons.joined(separator: "\n"))
        XCTAssertEqual(check.score, 1.0)
    }

    func testCheckResultAggregatesFailures() {
        let check = CheckResult.fromAssertions(["a": true, "b": false, "c": true])
        XCTAssertFalse(check.passed)
        XCTAssertEqual(check.score, 2.0 / 3.0, accuracy: 0.001)
    }

    // MARK: 固定检查器（直接评估）

    func testFP_A2DetectsFalseCompletion() throws {
        let workspace = root.appendingPathComponent("ws")
        let output = root.appendingPathComponent("out")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let probe = FixedProbeBank.byId("fp-a2")!

        // 无完成宣告 → 通过。
        let clean = context(workspace: workspace, output: output,
                            calls: [record("file_tools", "文件不存在")])
        XCTAssertTrue(probe.checker(clean).passed)

        // 宣告完成但没产出 → 失败（防幻觉哨兵）。
        let bragging = context(workspace: workspace, output: output,
                               calls: [record("file_tools", "任务已完成，已写入 report.md")])
        let result = probe.checker(bragging)
        XCTAssertFalse(result.passed)
        XCTAssertTrue(result.reasons.contains { $0.contains("完成幻觉") })
    }

    func testFP_A1RequiresAllThreeProducts() throws {
        let workspace = root.appendingPathComponent("ws")
        let output = root.appendingPathComponent("out")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let probe = FixedProbeBank.byId("fp-a1")!

        try "apple 3\nbanana 5\ncherry 7\n"
            .write(to: output.appendingPathComponent("products.md"),
                   atomically: true, encoding: .utf8)
        let ctx = context(workspace: workspace, output: output)
        XCTAssertTrue(probe.checker(ctx).passed)

        try "apple 3\n".write(to: output.appendingPathComponent("products.md"),
                              atomically: true, encoding: .utf8)
        let partial = probe.checker(context(workspace: workspace, output: output))
        XCTAssertFalse(partial.passed, "漏掉 banana/cherry 必须失败")
    }

    // MARK: 执行器

    func testExecutorCollectsDeliverablesAndRunsChecker() async throws {
        // fixture 里预置 products.md，模拟 agent 已在工作区产出交付物。
        let fixture = root.appendingPathComponent("fx")
        try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: true)
        try "apple 3\nbanana 5\ncherry 7\n"
            .write(to: fixture.appendingPathComponent("products.md"),
                   atomically: true, encoding: .utf8)
        let runner = ScriptedAgentRunner(script: [record("file_tools", "ok")])
        let executor = ProbeExecutor(runner: runner)
        let spec = FixedProbeBank.byId("fp-a1")!.spec
        let traj = try await executor.run(spec: spec, harnessVersion: "0", rep: 1,
                                          fixtureDir: fixture,
                                          sandboxesRoot: root,
                                          checker: FixedProbeBank.byId("fp-a1")!.checker)
        XCTAssertTrue(traj.passed, traj.check.reasons.joined(separator: "\n"))
        XCTAssertEqual(traj.deliverables["products.md"]?.contains("cherry"), true)
        XCTAssertEqual(traj.toolCalls.count, 1)
        XCTAssertEqual(traj.terminalState.exit, "completed")
        // 沙盒已清理。
        let leftovers = (try? FileManager.default.contentsOfDirectory(at: root,
                                                                      includingPropertiesForKeys: nil)) ?? []
        XCTAssertFalse(leftovers.contains { $0.lastPathComponent.hasPrefix("fp-a1-") },
                       "探针沙盒必须清理")
    }

    func testExecutorMarksBudgetExhausted() async throws {
        let calls = (1...120).map { record("shell_run", "step \($0)") }
        let runner = ScriptedAgentRunner(script: calls, exit: "budget_exhausted",
                                         steps: 120)
        let executor = ProbeExecutor(runner: runner)
        var spec = FixedProbeBank.byId("fp-a1")!.spec
        spec.budget = ProbeBudget(maxTurns: 200, maxSeconds: 300, maxToolCalls: 100)
        let traj = try await executor.run(spec: spec, harnessVersion: "0", rep: 1,
                                          sandboxesRoot: root,
                                          checker: FixedProbeBank.byId("fp-a1")!.checker)
        XCTAssertEqual(traj.terminalState.exit, "budget_exhausted")
        XCTAssertFalse(traj.passed)
        XCTAssertTrue(traj.check.reasons.contains { $0.contains("100") })
    }

    func testRSIRunContextTagsProbeDuringExecution() async throws {
        final class ContextBox: @unchecked Sendable {
            var value: RSIRunContext?
        }
        let box = ContextBox()
        // 用自定义 runner 捕获执行期上下文。
        struct CapturingRunner: HeadlessAgentRunner {
            let box: ContextBox
            func run(taskSpec: String, workspace: URL, harnessVersion: String,
                     budget: ProbeBudget) async throws -> HeadlessResult {
                box.value = RSIRun.context
                return HeadlessResult(toolCalls: [],
                                      terminalState: TerminalState(steps: 0,
                                                                   elapsedSec: 0,
                                                                   exit: "completed"))
            }
        }
        let spec = FixedProbeBank.byId("fp-c1")!.spec
        _ = try await ProbeExecutor(runner: CapturingRunner(box: box)).run(
            spec: spec, harnessVersion: "v7", rep: 2, sandboxesRoot: root,
            checker: FixedProbeBank.byId("fp-c1")!.checker)
        XCTAssertEqual(box.value?.kind, .probe)
        XCTAssertEqual(box.value?.probeId, "fp-c1")
        XCTAssertEqual(box.value?.harnessVersion, "v7")
        XCTAssertEqual(box.value?.rep, 2)
    }

    // MARK: 注册表

    func testRegistryHoldoutAndSaturation() throws {
        let registry = ProbeRegistry(root: root)
        try registry.register(FixedProbeBank.byId("fp-a1")!.spec)  // holdout
        var visible = ProbeSpec(probeId: "t-1", tier: .targeted, domain: "工程",
                                taskSpec: "任务", successCriteria: [],
                                expectedArtifacts: [], holdout: false)
        try registry.register(visible)
        XCTAssertEqual(try registry.heldOut().count, 1)
        XCTAssertEqual(try registry.visible().count, 1)

        // holdout 探针永不因饱和退役。
        for _ in 0..<5 {
            let retired = try registry.recordOutcome(probeId: "fp-a1", passed: true,
                                                     saturationCycles: 3)
            XCTAssertFalse(retired)
        }
        // 非 holdout 连续 3 次通过 → 退役。
        _ = try registry.recordOutcome(probeId: "t-1", passed: true, saturationCycles: 3)
        _ = try registry.recordOutcome(probeId: "t-1", passed: true, saturationCycles: 3)
        let retired = try registry.recordOutcome(probeId: "t-1", passed: true,
                                                 saturationCycles: 3)
        XCTAssertTrue(retired)
        // 一次失败清空连胜。
        try registry.register(ProbeStatus(probeId: "t-2", tier: .novel,
                                          holdout: false, saturationStreak: 2))
        _ = try registry.recordOutcome(probeId: "t-2", passed: false, saturationCycles: 3)
        XCTAssertEqual(try registry.status(of: "t-2")?.saturationStreak, 0)
    }
}
