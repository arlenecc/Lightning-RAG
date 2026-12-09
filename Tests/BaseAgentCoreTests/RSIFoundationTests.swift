import XCTest
@testable import BaseAgentCore

/// P0 RSI 基础设施定向测试：冻结锚、组件树、谱系、配置、全量工具日志、探针沙盒。
final class RSIFoundationTests: XCTestCase {
    private var root: URL!
    private var components: HarnessComponents!
    private var guardObject: FrozenAnchorGuard!
    private var lineage: Lineage!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-test-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        components = HarnessComponents(root: root)
        guardObject = FrozenAnchorGuard(root: root)
        lineage = Lineage(root: root)
        ToolCallLog.directoryOverride = root
        TrajectoryLog.directoryOverride = root
    }

    override func tearDown() {
        ToolCallLog.directoryOverride = nil
        TrajectoryLog.directoryOverride = nil
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    // MARK: 冻结锚

    func testGuardRejectsProtectedPaths() {
        for path in ["config.json", "acceptance_rules.json",
                     "probes_fixed/fp-a1.json", "checkers/fp_a1.swift",
                     "lineage/history.jsonl", "fixtures/fp-a1/data.txt"] {
            XCTAssertTrue(guardObject.isProtected(path), "\(path) 应受保护")
            XCTAssertThrowsError(try guardObject.assertWritable(path))
            XCTAssertThrowsError(try guardObject.write("x", to: path))
        }
    }

    func testGuardNormalizesDotDotTraversal() {
        XCTAssertTrue(guardObject.isProtected("components/../config.json"),
                      ".. 折叠后应命中 config.json")
        XCTAssertFalse(guardObject.isProtected("components/v0/tool_guidance.md"))
    }

    func testGuardAllowsComponentWrites() throws {
        try guardObject.write("hello", to: "components/v0/a.md")
        let read = try guardObject.read("components/v0/a.md")
        XCTAssertEqual(read, "hello")
    }

    // MARK: 配置持久化

    func testAgentConfigRSIEnabledPersists() throws {
        var cfg = AgentConfig()
        cfg.rsiEnabled = true
        cfg.rsiCanaryStage = 2
        let path = root.appendingPathComponent("config.json").path
        try cfg.save(path)
        XCTAssertTrue(AgentConfig.load(path).rsiEnabled,
                      "rsiEnabled=true 必须往返保存/加载")
        XCTAssertEqual(AgentConfig.load(path).rsiCanaryStage, 2,
                       "rsi_canary_stage 必须往返保存/加载")

        // 旧配置文件缺键：默认关闭，不崩溃。
        let legacy = root.appendingPathComponent("legacy.json")
        try JSONSerialization.data(withJSONObject: [String: Any]()).write(to: legacy)
        XCTAssertFalse(AgentConfig.load(legacy.path).rsiEnabled,
                       "旧配置未写 rsi_enabled 时按默认关闭")
    }

    // MARK: 全量工具日志读回边界

    func testProbeRecordsSinceExcludesEarlierCycleRecords() {
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        func makeRecord(ts: String, output: String) -> ToolCallRecord {
            ToolCallRecord(ts: ts, name: "file_tools", arguments: "{}",
                           success: true, output: output, sessionKind: "probe",
                           probeId: "p-dup", rep: 1)
        }
        // 同一天内同一 probeId+rep 的两次运行（跨周期重跑）：
        // 旧周期记录 ts 早于本次运行起点，必须被 since 边界排除。
        ToolCallLog.record(makeRecord(ts: iso.string(from: Date().addingTimeInterval(-3600)),
                                      output: "old-cycle"))
        ToolCallLog.record(makeRecord(ts: iso.string(from: Date()),
                                      output: "this-cycle"))
        XCTAssertEqual(ToolCallLog.records(probeId: "p-dup", rep: 1).count, 2,
                       "不加 since 时同 probeId+rep 跨周期记录会全部读回")
        let current = ToolCallLog.records(probeId: "p-dup", rep: 1,
                                          since: Date().addingTimeInterval(-600))
        XCTAssertEqual(current.count, 1, "since 边界应只读回本次运行记录")
        XCTAssertEqual(current.first?.output, "this-cycle")
    }

    // MARK: 组件树

    func testDefaultTreeContainsAllEightComponents() throws {
        let version = try components.ensureDefaultTree()
        XCTAssertEqual(version, "0")
        let files = try components.listFiles(version: version)
        for name in ["systemprompt.md", "guardrails.md", "LongTermMEMORY.md",
                     "tool_guidance.md"] {
            XCTAssertTrue(files.contains(name), "缺组件文件 \(name)")
        }
        // 四个目录组件：目录存在即组件就绪（v0 为空目录）。
        let dir = try components.versionDirectory(version)
        for sub in ["sub_agents", "skills", "scripts", "plugin"] {
            var isDir: ObjCBool = false
            XCTAssertTrue(FileManager.default.fileExists(atPath: dir
                .appendingPathComponent(sub).path, isDirectory: &isDir) && isDir.boolValue,
                "缺组件目录 \(sub)")
        }
    }

    func testApplyEditsCreatesDeterministicVersion() throws {
        try components.ensureDefaultTree()
        let newGuidance = "# 工具使用指引\n\n## 新增\n- 先读再写。\n"
        let edit = HarnessEdit(component: .c4ToolGuidance,
                               filePath: "tool_guidance.md",
                               op: .modify, diff: "替换指引", content: newGuidance)
        let v1 = try components.applyEdits([edit], from: "0")
        XCTAssertNotEqual(v1, "0")
        let readBack = try components.readFile("tool_guidance.md", version: v1)
        XCTAssertEqual(readBack, newGuidance)

        // 同内容重复应用 → 同版本（哈希确定性 + 去重）。
        let again = try components.applyEdits([edit], from: "0")
        XCTAssertEqual(again, v1, "同内容编辑必须得到相同版本号")
    }

    func testFrozenSectionIsProtectedOnModify() throws {
        try components.ensureDefaultTree()
        let frozen = EditableSurface.frozenSection(in: EditableSurface.defaultSystemPrompt())!

        // 1) 触碰冻结段 → 拒绝。
        let tampered = EditableSurface.defaultSystemPrompt()
            .replacingOccurrences(of: "批量工具调用协议", with: "自由发挥协议")
        XCTAssertThrowsError(try components.applyEdits(
            [HarnessEdit(component: .c1SystemPrompt, filePath: "systemprompt.md",
                         op: .modify, diff: "tamper", content: tampered)],
            from: "0"), "触碰冻结段必须被拒绝")

        // 2) 保持冻结段、只改附加指引 → 放行。
        let ok = EditableSurface.defaultSystemPrompt() + "\n## 探测补充\n- 空闲时检查交付物。\n"
        let v = try components.applyEdits(
            [HarnessEdit(component: .c1SystemPrompt, filePath: "systemprompt.md",
                         op: .modify, diff: "append", content: ok)],
            from: "0")
        XCTAssertTrue(v != "0")
        XCTAssertNotNil(EditableSurface.frozenSection(in: ok))
        XCTAssertEqual(EditableSurface.frozenSection(in: ok), frozen)

        // 3) 冻结文件不可删除。
        XCTAssertThrowsError(try components.applyEdits(
            [HarnessEdit(component: .c1SystemPrompt, filePath: "systemprompt.md",
                         op: .delete, diff: "rm")],
            from: "0"))
    }

    func testTreeValidationRejectsBadShapes() throws {
        try components.ensureDefaultTree()
        // always-on 文本禁止模板花括号。
        XCTAssertThrowsError(try components.applyEdits(
            [HarnessEdit(component: .c2Guardrails, filePath: "guardrails.md",
                         op: .modify, diff: "brace",
                         content: "{{ 未定义变量 }}")],
            from: "0"))
        // 技能必须是 skills/<name>/SKILL.md。
        XCTAssertThrowsError(try components.applyEdits(
            [HarnessEdit(component: .c6Skills, filePath: "skills/foo.md",
                         op: .create, diff: "bad skill", content: "x")],
            from: "0"))
        // 路径逃逸。
        XCTAssertThrowsError(try components.applyEdits(
            [HarnessEdit(component: .c4ToolGuidance, filePath: "../evil.md",
                         op: .create, diff: "escape", content: "x")],
            from: "0"))
        // 合法技能（含 frontmatter）。
        let skill = "---\nname: check-deliverables\ntrigger: 交付前\ndescription: 校验交付物\n---\n\n## 步骤\n1. 重新打开交付物。\n"
        let v = try components.applyEdits(
            [HarnessEdit(component: .c6Skills, filePath: "skills/check-deliverables/SKILL.md",
                         op: .create, diff: "skill", content: skill)],
            from: "0")
        let files = try components.listFiles(version: v)
        XCTAssertTrue(files.contains("skills/check-deliverables/SKILL.md"))
    }

    func testSurfaceRejectsNonEditableComponent() throws {
        let surface = EditableSurface(components: [.c4ToolGuidance])
        XCTAssertThrowsError(try surface.validate(
            HarnessEdit(component: .c6Skills, filePath: "skills/x/SKILL.md",
                        op: .create, diff: "", content: "x")))
        XCTAssertNoThrow(try surface.validate(
            HarnessEdit(component: .c4ToolGuidance, filePath: "tool_guidance.md",
                        op: .modify, diff: "", content: "x")))
    }

    // MARK: 谱系

    private func node(_ version: String, parent: String?, cycle: Int,
                      decision: String = "accepted") -> LineageNode {
        LineageNode(version: version, parent: parent, cycle: cycle,
                    appliedProposals: [], deltaIn: 0, deltaOut: 0,
                    decision: decision,
                    timestamp: ISO8601DateFormatter().string(from: Date()))
    }

    func testLineageAppendCurrentAndAncestry() throws {
        try lineage.append(node("0", parent: nil, cycle: 0))
        try lineage.append(node("a1", parent: "0", cycle: 1))
        try lineage.append(node("b2", parent: "a1", cycle: 2))
        XCTAssertEqual(try lineage.current()?.version, "b2")
        XCTAssertEqual(try lineage.history().count, 3)
        let chain = try lineage.ancestry(of: "b2").map(\.version)
        XCTAssertEqual(chain, ["0", "a1", "b2"])
    }

    func testLineageRollbackAppendsAndRepoints() throws {
        try lineage.append(node("0", parent: nil, cycle: 0))
        try lineage.append(node("bad", parent: "0", cycle: 1))
        _ = try lineage.rollback(to: "0", cycle: 2, reason: "回归")
        XCTAssertEqual(try lineage.current()?.version, "0")
        let history = try lineage.history()
        XCTAssertEqual(history.last?.decision, "rolled_back")
        XCTAssertThrowsError(try lineage.rollback(to: "ghost", cycle: 3, reason: "x"))
    }

    // MARK: 配置

    func testSPARConfigRoundtrip() throws {
        var config = SPARConfig.default
        config.proposals.k = 6
        config.idle.triggerIdleMinutes = 9
        config.canaryStage = 2
        config.mergeEnabled = true
        config.promotionEnabled = false
        let url = root.appendingPathComponent("config.json")
        try config.save(to: url)
        let loaded = try SPARConfig.load(from: url)
        XCTAssertEqual(loaded, config)
        XCTAssertEqual(loaded.proposals.k, 6)
        XCTAssertEqual(loaded.idle.triggerIdleMinutes, 9)
        XCTAssertEqual(loaded.canaryStage, 2)
        XCTAssertTrue(loaded.mergeEnabled)
        XCTAssertFalse(loaded.promotionEnabled)
    }

    /// 旧版 config.json（无灰度阶段字段）必须可解码，并回落到安全默认：
    /// stage 0（仅观察）、merge/promotion 允许（由阶段折算层覆盖为禁用）。
    func testSPARConfigLegacyJSONDefaultsCanaryStageZero() throws {
        let legacy = """
        {"roleTemperatures":{"probeDesigner":0.7,"checkerWriter":0.2,"miner":0.3,
          "proposer":0.7,"reflector":0.3},
         "idle":{"triggerIdleMinutes":5,"minCycleIntervalMinutes":60,
          "maxProbeRunsPerCycle":60,"maxTokensPerCycle":0,"parallelProbeRuns":4},
         "probes":{"targetedPerCycle":8,"novelPerCycle":4,
          "novelHoldoutRatio":0.5,"saturationCycles":3},
         "proposals":{"k":4,"reps":2},
         "acceptance":{"minDelta":0.0,"pThreshold":0.05},
         "library":{"gcUnusedDays":30,"promoteToBaseThreshold":0.02},
         "rollbackEnabled":true,"dryRun":false,
         "defaultProbeBudget":{"maxTurns":15,"maxSeconds":120,"maxToolCalls":30}}
        """
        let url = root.appendingPathComponent("legacy_config.json")
        try Data(legacy.utf8).write(to: url)
        let config = try SPARConfig.load(from: url)
        XCTAssertEqual(config.canaryStage, 0)
        XCTAssertTrue(config.mergeEnabled)
    }

    // MARK: 全量工具日志

    func testToolCallLogWritesCompleteRecords() throws {
        let call1 = ToolCall(id: "c1", name: "file_tools",
                             arguments: ["op": .string("read"), "path": .string("a.txt")])
        let call2 = ToolCall(id: "c2", name: "rag_tools",
                             arguments: ["query": .string("RSI")])
        ToolCallLog.recordBatch([call1, call2],
                                results: [.ok("FILE CONTENT"), .fail("timeout")])

        let day = DateFormatter()
        day.dateFormat = "yyyy-MM-dd"
        let file = root.appendingPathComponent("toolcalls/\(day.string(from: Date())).jsonl")
        let deadline = Date().addingTimeInterval(3)
        while !FileManager.default.fileExists(atPath: file.path), Date() < deadline {
            usleep(50_000)
        }
        let text = try XCTUnwrap(String(contentsOf: file, encoding: .utf8))
        let lines = text.split(separator: "\n")
        XCTAssertEqual(lines.count, 2)
        let records = try lines.map {
            try JSONDecoder().decode(ToolCallRecord.self, from: Data($0.utf8))
        }
        XCTAssertEqual(records.map(\.name), ["file_tools", "rag_tools"])
        XCTAssertEqual(records[0].arguments, #"{"op":"read","path":"a.txt"}"#)
        XCTAssertTrue(records[0].success)
        XCTAssertEqual(records[0].output, "FILE CONTENT")
        XCTAssertFalse(records[1].success)
        XCTAssertEqual(records[1].error, "timeout")
    }

    func testToolCallLogTruncatesHugeOutput() throws {
        let huge = String(repeating: "x", count: ToolCallLog.maxOutputCharsPerRecord + 10)
        let call = ToolCall(id: "c1", name: "file_tools", arguments: [:])
        ToolCallLog.recordBatch([call], results: [.ok(huge)])
        let day = DateFormatter()
        day.dateFormat = "yyyy-MM-dd"
        let file = root.appendingPathComponent("toolcalls/\(day.string(from: Date())).jsonl")
        let deadline = Date().addingTimeInterval(3)
        while !FileManager.default.fileExists(atPath: file.path), Date() < deadline {
            usleep(50_000)
        }
        let text = try String(contentsOf: file, encoding: .utf8)
        let record = try JSONDecoder().decode(ToolCallRecord.self,
                                              from: Data(text.split(separator: "\n")[0].utf8))
        XCTAssertTrue(record.truncated)
        XCTAssertEqual(record.output.count, ToolCallLog.maxOutputCharsPerRecord)
    }

    // MARK: 探针轨迹日志

    /// 测试进程必须在未显式覆写目录时禁止写真实账本（防止测试探针污染生产 ledger）。
    func testLogsDetectTestProcessForIsolation() {
        XCTAssertTrue(TrajectoryLog.isTestProcess)
        XCTAssertTrue(ToolCallLog.isTestProcess)
    }

    func testTrajectoryLogPersistsCompleteTrajectories() throws {
        let record = ToolCallRecord(ts: "2026-12-08T00:00:00Z", name: "file_tools",
                                    arguments: "{}", success: true, output: "ok")
        let trajectory = Trajectory(
            probeId: "fp-a1", harnessVersion: "v1", rep: 1,
            toolCalls: [record], deliverables: ["out.txt": "done"],
            terminalState: TerminalState(steps: 2, elapsedSec: 1.5, exit: "completed"),
            check: CheckResult(passed: true, score: 1.0))
        TrajectoryLog.append(trajectory)
        TrajectoryLog.flush()

        let day = DateFormatter()
        day.dateFormat = "yyyy-MM-dd"
        let file = root.appendingPathComponent("trajectories/\(day.string(from: Date())).jsonl")
        let text = try String(contentsOf: file, encoding: .utf8)
        let lines = text.split(separator: "\n")
        XCTAssertEqual(lines.count, 1)
        let decoded = try JSONDecoder().decode(Trajectory.self,
                                               from: Data(lines[0].utf8))
        XCTAssertEqual(decoded.probeId, "fp-a1")
        XCTAssertEqual(decoded.harnessVersion, "v1")
        XCTAssertEqual(decoded.rep, 1)
        XCTAssertEqual(decoded.toolCalls.count, 1)
        XCTAssertEqual(decoded.deliverables["out.txt"], "done")
        XCTAssertEqual(decoded.terminalState.exit, "completed")
        XCTAssertTrue(decoded.passed)
    }

    func testTrajectoryLogBoundedCopyTruncatesHugeFields() {
        let huge = String(repeating: "x", count: 10_000)
        let record = ToolCallRecord(ts: "2026-12-08T00:00:00Z", name: "shell_run",
                                    arguments: huge, success: false, output: huge,
                                    error: huge)
        let trajectory = Trajectory(
            probeId: "fp-a1", harnessVersion: "v1", rep: 1,
            toolCalls: [record], deliverables: ["out.txt": huge],
            terminalState: TerminalState(steps: 1, elapsedSec: 1, exit: "completed"),
            check: CheckResult(passed: false, score: 0))
        let bounded = TrajectoryLog.boundedCopy(trajectory)
        XCTAssertEqual(bounded.toolCalls.count, 1)
        XCTAssertLessThanOrEqual(bounded.toolCalls[0].output.count, 2_000)
        XCTAssertTrue(bounded.toolCalls[0].truncated)
        XCTAssertLessThanOrEqual(bounded.toolCalls[0].error.count, 2_000)
        XCTAssertLessThanOrEqual(bounded.toolCalls[0].arguments.count, 2_000)
        XCTAssertLessThanOrEqual(bounded.deliverables["out.txt"]!.count, 4_000)
        // 原轨迹不被修改。
        XCTAssertEqual(trajectory.toolCalls[0].output.count, 10_000)
    }

    // MARK: 探针沙盒

    func testSandboxCopiesFixtureAndDiscards() throws {
        let fixture = root.appendingPathComponent("fx", isDirectory: true)
        try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: true)
        try "TODO: a\nTODO: b\n".write(to: fixture.appendingPathComponent("notes.md"),
                                       atomically: true, encoding: .utf8)
        let box = try RSIWorkspace.makeSandbox(probeId: "fp-a1", fixtureDir: fixture,
                                               sandboxesRoot: root)
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: box.appendingPathComponent("workspace/notes.md").path))
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: box.appendingPathComponent("output").path))
        RSIWorkspace.discardSandbox(box)
        XCTAssertFalse(FileManager.default.fileExists(atPath: box.path))
    }

    // MARK: 周期上下文预算与失败退避

    func testFailureDigestJSONRespectsTotalBudget() throws {
        let huge = String(repeating: "x", count: 5_000)
        var trajectories: [Trajectory] = []
        for i in 0..<40 {
            let calls = (0..<20).map { step in
                ToolCallRecord(ts: "2026-12-09T00:00:00Z", name: "code_run",
                               arguments: "{\"code\":\"\(huge)\"}", success: false,
                               output: huge, error: huge)
            }
            trajectories.append(Trajectory(
                probeId: "fp-\(i)", harnessVersion: "v1", rep: 1,
                toolCalls: calls, deliverables: [:],
                terminalState: TerminalState(steps: calls.count, elapsedSec: 1,
                                             exit: "completed"),
                check: CheckResult(passed: false, score: 0)))
        }

        let text = try FailureMiner.digestJSON(trajectories, maxChars: 8_000)
        XCTAssertLessThanOrEqual(text.count, 8_000)
        let array = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [[String: Any]])
        XCTAssertFalse(array.isEmpty)
        XCTAssertTrue(array.contains {
            ($0["probeId"] as? String) == "__rsi_digest_truncated__"
        })
    }

    func testRoleSessionBoundsHugePrompt() {
        let huge = String(repeating: "x", count: 120_000)
        let bounded = RoleSession.boundedPrompt("任务说明\n" + huge + "\n安全守则")
        XCTAssertLessThanOrEqual(bounded.count, RoleSession.maxPromptChars)
        XCTAssertTrue(bounded.contains("RSI prompt budget"))
        XCTAssertTrue(bounded.hasSuffix("安全守则"))
    }

    func testCycleFailureTrackerBackoff() {
        CycleFailureTracker.directoryOverride = root
        defer { CycleFailureTracker.directoryOverride = nil }
        CycleFailureTracker.reset()
        let now = Date(timeIntervalSince1970: 1_000)
        let first = CycleFailureTracker.recordFailure(now: now)
        XCTAssertEqual(first.consecutiveFailures, 1)
        XCTAssertEqual(first.cooldownUntil, 1_000 + 900)
        let second = CycleFailureTracker.recordFailure(now: now)
        XCTAssertEqual(second.consecutiveFailures, 2)
        XCTAssertEqual(second.cooldownUntil, 1_000 + 1_800)
        CycleFailureTracker.reset()
        XCTAssertEqual(CycleFailureTracker.load().consecutiveFailures, 0)
    }
}
