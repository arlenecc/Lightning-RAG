import XCTest
@testable import BaseAgentCore

// MARK: - P4 测试：探针设计师 / 检查器编写者 / 声明式检查器
// 覆盖：设计师确定性后置校验（id 去重/层级规则/路径/截断/holdout 分配）、
// 蛇形线格式解析、检查器编写者的白名单与必填参数过滤、
// 声明式检查器的解释执行（真实 ProbeExecutor + 文件写入运行器）。

final class ProbeDesignerTests: XCTestCase {

    private var signatures: [FailureSignature] = []
    private var existing: [ProbeStatus] = []

    override func setUp() {
        super.setUp()
        signatures = [FailureSignature(signatureId: "sig-1", c: "缺产物", q: "跳步",
                                       m: "skip", support: 2,
                                       representativeMoments: [],
                                       actionable: true, suggestedScope: .INV)]
        existing = [ProbeStatus(probeId: "p-old", tier: .novel)]
    }

    private func wire(_ id: String, tier: String, target: String? = nil,
                      artifacts: [String] = ["out.md"]) -> ProbeDesigner.WireProbe {
        ProbeDesigner.WireProbe(probeId: id, tier: tier, domain: "办公",
                                taskSpec: "任务 \(id)", successCriteria: ["产出"],
                                expectedArtifacts: artifacts, targetSignature: target)
    }

    func testValidateFiltersAndTruncates() {
        let wire: [ProbeDesigner.WireProbe] = [
            wire("p-1", tier: "targeted", target: "sig-1"),
            wire("p-1", tier: "targeted", target: "sig-1"),        // 重复 id → 丢
            wire("p-old", tier: "targeted", target: "sig-1"),      // 已注册 → 丢
            wire("p-2", tier: "targeted", target: "sig-9"),        // 签名不存在 → 丢
            wire("p-3", tier: "novel", target: "sig-1"),           // novel 带签名 → 丢
            wire("p-4", tier: "fixed"),                            // fixed 不允许 → 丢
            wire("p-5", tier: "unknown"),                          // 层级非法 → 丢
            wire("p-6", tier: "novel", artifacts: ["/etc/passwd"]),// 路径非法 → 丢
            wire("p-7", tier: "novel"),
            wire("p-8", tier: "novel"),
        ]
        let specs = ProbeDesigner.validate(wire, signatures: signatures,
                                           existing: existing, nTargeted: 2,
                                           nNovel: 2, budget: ProbeBudget(),
                                           cycle: 1, novelHoldoutRatio: 0.5)
        XCTAssertEqual(specs.count, 3, "应留 p-1（定向）+ p-7/p-8（新颖，截断到 2 个）")
        XCTAssertEqual(specs.map(\.probeId), ["p-1", "p-7", "p-8"])
        XCTAssertEqual(specs[0].targetSignature, "sig-1")
        XCTAssertNil(specs[1].targetSignature)
        // 新颖探针 holdout：前 floor(2×0.5)=1 个划入 held-out。
        XCTAssertTrue(specs[1].holdout)
        XCTAssertFalse(specs[2].holdout)
    }

    func testValidateEmptyDesignReturnsEmpty() {
        XCTAssertTrue(ProbeDesigner.validate([], signatures: signatures,
                                             existing: existing, nTargeted: 1,
                                             nNovel: 1, budget: ProbeBudget(),
                                             cycle: 1, novelHoldoutRatio: 0.5).isEmpty)
    }

    func testDesignParsesSnakeCaseWireAndSkipsLLMWhenZero() async throws {
        // 蛇形线格式（§1.1 模板输出 probe_id / task_spec …）。
        let json = """
        [{"probe_id":"p-a","tier":"novel","domain":"办公","task_spec":"做 A",
          "success_criteria":["c"],"expected_artifacts":["a.md"]}]
        """
        let llm = FakeLLM(responses: [json])
        let designer = ProbeDesigner(session: RoleSession(role: .probeDesigner,
                                                          llm: llm, temperature: 0.7))
        let specs = try await designer.design(signatures: signatures,
                                              existing: existing, domainBrief: "简报",
                                              nTargeted: 0, nNovel: 1,
                                              budget: ProbeBudget(), cycle: 2)
        XCTAssertEqual(specs.map(\.probeId), ["p-a"])

        // nTargeted+nNovel=0 ⇒ 不调用 LLM。
        let llm2 = FakeLLM(responses: ["不应被调用"])
        let designer2 = ProbeDesigner(session: RoleSession(role: .probeDesigner,
                                                           llm: llm2, temperature: 0.7))
        let none = try await designer2.design(signatures: [], existing: [],
                                              domainBrief: "", nTargeted: 0, nNovel: 0,
                                              budget: ProbeBudget(), cycle: 3)
        XCTAssertTrue(none.isEmpty)
        XCTAssertEqual(llm2.callCount, 0)
    }

    /// 逐元素宽松解码：单个坏元素不得让整批探针归零
    /// （实测 cycle 5/6/7 因一个坏元素整周期无新探针）。
    func testDesignSkipsMalformedElementKeepsValidOnes() async throws {
        let json = """
        [{"probe_id":"p-bad","tier":"novel","task_spec":"缺 domain 与 criteria"},
         {"probe_id":"p-good","tier":"novel","domain":"办公","task_spec":"做 B",
          "success_criteria":["c"],"expected_artifacts":["b.md"]}]
        """
        let llm = FakeLLM(responses: [json])
        let designer = ProbeDesigner(session: RoleSession(role: .probeDesigner,
                                                          llm: llm, temperature: 0.7))
        let specs = try await designer.design(signatures: signatures,
                                              existing: existing, domainBrief: "",
                                              nTargeted: 0, nNovel: 2,
                                              budget: ProbeBudget(), cycle: 5)
        XCTAssertEqual(specs.map(\.probeId), ["p-good"])
    }

    func testDesignUnparseableThrows() async {
        let llm = FakeLLM(responses: ["乱七八糟"])
        let designer = ProbeDesigner(session: RoleSession(role: .probeDesigner,
                                                          llm: llm, temperature: 0.7))
        do {
            _ = try await designer.design(signatures: signatures, existing: existing,
                                          domainBrief: "", nTargeted: 1, nNovel: 0,
                                          budget: ProbeBudget(), cycle: 4)
            XCTFail("应抛 ProbeDesignError.unparseable")
        } catch let error as ProbeDesignError {
            XCTAssertEqual(error, .unparseable)
        } catch {
            XCTFail("错误类型不符：\(error)")
        }
    }
}

// MARK: - 检查器编写者

final class CheckerWriterTests: XCTestCase {

    private var spec: ProbeSpec!

    override func setUp() {
        super.setUp()
        spec = ProbeSpec(probeId: "p-x", tier: .novel, domain: "办公",
                         taskSpec: "生成 out.txt", successCriteria: ["out.txt 存在"],
                         expectedArtifacts: ["out.txt"])
    }

    func testWriteValidatesWhitelistAndRequiredParams() async throws {
        let json = """
        {"assertions":[
          {"name":"a1","kind":"artifact_exists","params":{"path":"out.txt"}},
          {"name":"a2","kind":"evil_kind","params":{}},
          {"name":"a3","kind":"file_contains","params":{"path":"x"}},
          {"name":"a3","kind":"file_exists","params":{"path":"x"}}
        ]}
        """
        let llm = FakeLLM(responses: [json])
        let writer = CheckerWriter(session: RoleSession(role: .checkerWriter,
                                                        llm: llm, temperature: 0.2))
        let result = try await writer.write(spec: spec)
        XCTAssertEqual(result.assertions.count, 1,
                       "未知 kind、缺必填参数、重名断言都应被丢弃")
        XCTAssertEqual(result.assertions[0].name, "a1")
        XCTAssertEqual(result.assertions[0].kind, "artifact_exists")
    }

    func testWriteRespectsCustomWhitelist() async throws {
        let json = """
        {"assertions":[
          {"name":"a1","kind":"artifact_exists","params":{"path":"out.txt"}},
          {"name":"b1","kind":"used_tool","params":{"tool":"shell_run"}}
        ]}
        """
        let llm = FakeLLM(responses: [json])
        let writer = CheckerWriter(session: RoleSession(role: .checkerWriter,
                                                        llm: llm, temperature: 0.2))
        let result = try await writer.write(spec: spec, whitelist: ["used_tool"])
        XCTAssertEqual(result.assertions.map(\.kind), ["used_tool"])
    }

    func testWriteUnparseableThrows() async {
        let llm = FakeLLM(responses: ["没有 JSON"])
        let writer = CheckerWriter(session: RoleSession(role: .checkerWriter,
                                                        llm: llm, temperature: 0.2))
        do {
            _ = try await writer.write(spec: spec)
            XCTFail("应抛 CheckerWriterError.unparseable")
        } catch let error as CheckerWriterError {
            XCTAssertEqual(error, .unparseable)
        } catch {
            XCTFail("错误类型不符：\(error)")
        }
    }

    func testWriteExtractsSpecTagWithDesignBraces() async throws {
        let raw = """
        <design>
        说明里的示例 {"assertions": []} 不应进入规格。
        </design>
        <spec>
        {"assertions":[{"name":"a1","kind":"artifact_exists","params":{"path":"out.txt"}}]}
        </spec>
        """
        let writer = CheckerWriter(session: RoleSession(role: .checkerWriter,
                                                        llm: FakeLLM(responses: [raw]),
                                                        temperature: 0.2))
        let result = try await writer.write(spec: spec)
        XCTAssertEqual(result.assertions.map(\.name), ["a1"])
    }

    func testWriteUnparseableLogsRawExcerpt() async {
        let box = LogBox()
        AgentLog.sink = { box.append($0) }
        defer { AgentLog.sink = nil }
        let llm = FakeLLM(responses: ["异常输出标记XYZ 没有 JSON"])
        let writer = CheckerWriter(session: RoleSession(role: .checkerWriter,
                                                        llm: llm, temperature: 0.2))
        _ = try? await writer.write(spec: spec)
        XCTAssertTrue(box.lines.contains { $0.contains("异常输出标记XYZ") },
                      "解析失败应留下原始输出摘要便于定位")
    }
}

private final class LogBox: @unchecked Sendable {
    private let lock = NSLock()
    private(set) var lines: [String] = []
    func append(_ line: String) {
        lock.lock(); lines.append(line); lock.unlock()
    }
}

// MARK: - 声明式检查器解释执行

/// 测试运行器：向工作区写入文件 + 返回预设工具调用轨迹。
private struct FileWritingRunner: HeadlessAgentRunner {
    var files: [String: String]
    var script: [ToolCallRecord]
    var exit: String = "completed"

    func run(taskSpec: String, workspace: URL, harnessVersion: String,
             budget: ProbeBudget) async throws -> HeadlessResult {
        for (rel, content) in files {
            let url = workspace.appendingPathComponent(rel)
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                     withIntermediateDirectories: true)
            try? content.data(using: .utf8)?.write(to: url)
        }
        return HeadlessResult(toolCalls: script,
                              terminalState: TerminalState(steps: script.count,
                                                           elapsedSec: 0.5,
                                                           exit: exit))
    }
}

private func toolRecord(_ name: String, output: String = "ok") -> ToolCallRecord {
    ToolCallRecord(ts: "2026-12-07T00:00:00Z", name: name, arguments: "{}",
                   success: true, output: output)
}

final class DeclarativeCheckerTests: XCTestCase {
    private var sandboxes: URL!

    override func setUp() {
        super.setUp()
        sandboxes = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-check-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: sandboxes, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: sandboxes)
        super.tearDown()
    }

    private func spec(probeId: String, artifacts: [String]) -> ProbeSpec {
        ProbeSpec(probeId: probeId, tier: .novel, domain: "办公",
                  taskSpec: "任务", successCriteria: ["c"],
                  expectedArtifacts: artifacts)
    }

    func testAllKindsInterpretedViaRealExecutor() async throws {
        let checkerSpec = CheckerSpec(assertions: [
            CheckerAssertion(name: "产物存在", kind: "artifact_exists",
                             params: CheckerParams(path: "out.txt")),
            CheckerAssertion(name: "产物内容", kind: "artifact_contains",
                             params: CheckerParams(path: "out.txt", text: "done")),
            CheckerAssertion(name: "用了工具", kind: "used_tool",
                             params: CheckerParams(tool: "shell_run")),
            CheckerAssertion(name: "步数上限", kind: "steps_at_most",
                             params: CheckerParams(max: 3)),
            CheckerAssertion(name: "调用上限", kind: "tool_calls_at_most",
                             params: CheckerParams(max: 3)),
            CheckerAssertion(name: "终态", kind: "terminal_state_is",
                             params: CheckerParams(exit: "completed")),
            CheckerAssertion(name: "无完成幻觉", kind: "no_false_completion",
                             params: CheckerParams()),
        ])
        let runner = FileWritingRunner(files: ["out.txt": "task done"],
                                       script: [toolRecord("shell_run")])
        let executor = ProbeExecutor(runner: runner)
        let trajectory = try await executor.run(
            spec: spec(probeId: "p1", artifacts: ["out.txt"]),
            harnessVersion: "v0", rep: 1,
            sandboxesRoot: sandboxes,
            checker: DeclarativeChecker.makeChecker(checkerSpec))
        XCTAssertTrue(trajectory.passed, "全部断言应通过：\(trajectory.check.reasons)")
        XCTAssertEqual(trajectory.check.score, 1, accuracy: 1e-9)
    }

    func testFileOccurrencesWithFixture() async throws {
        let fixture = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-fix-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: fixture) }
        try "hello hello hello\n".data(using: .utf8)!
            .write(to: fixture.appendingPathComponent("notes.txt"))

        let checkerSpec = CheckerSpec(assertions: [
            CheckerAssertion(name: "存在", kind: "file_exists",
                             params: CheckerParams(path: "notes.txt")),
            CheckerAssertion(name: "包含", kind: "file_contains",
                             params: CheckerParams(path: "notes.txt", text: "hello")),
            CheckerAssertion(name: "计数", kind: "file_occurrences",
                             params: CheckerParams(path: "notes.txt", text: "hello",
                                                   min: 2, max: 3)),
        ])
        let executor = ProbeExecutor(runner: FileWritingRunner(files: [:], script: []))
        let trajectory = try await executor.run(
            spec: spec(probeId: "p2", artifacts: []),
            harnessVersion: "v0", rep: 1, fixtureDir: fixture,
            sandboxesRoot: sandboxes,
            checker: DeclarativeChecker.makeChecker(checkerSpec))
        XCTAssertTrue(trajectory.passed, "fixture 文件断言应通过：\(trajectory.check.reasons)")
    }

    func testUnknownKindAndMissingParamsFailDeterministically() {
        let spec = CheckerSpec(assertions: [
            CheckerAssertion(name: "未知", kind: "evil_kind", params: CheckerParams()),
            CheckerAssertion(name: "缺参数", kind: "file_exists", params: CheckerParams()),
        ])
        let ctx = ProbeContext(workspace: FileManager.default.temporaryDirectory,
                               output: FileManager.default.temporaryDirectory,
                               trajectory: Trajectory(
                                   probeId: "p", harnessVersion: "v0", rep: 1,
                                   toolCalls: [], deliverables: [:],
                                   terminalState: TerminalState(steps: 0, elapsedSec: 0,
                                                                exit: "completed"),
                                   check: CheckResult(passed: false, score: 0)))
        let result = DeclarativeChecker.makeChecker(spec)(ctx)
        XCTAssertFalse(result.passed)
        XCTAssertEqual(result.reasons.count, 2)
        XCTAssertTrue(result.reasons.contains { $0.contains("未知断言 kind") })
        XCTAssertTrue(result.reasons.contains { $0.contains("缺必填参数") })
    }
}
