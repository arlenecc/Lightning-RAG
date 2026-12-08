import XCTest
@testable import BaseAgentCore

// MARK: - P5 集成测试：真实 headless 运行器 + 工具日志归属 + 用户轨迹聚合

/// 脚本化 LLM：第一轮发出 file_tools(write) 工具调用，之后纯文字收尾。
/// 与 AgentIntegrationTests.ScriptedLLM 同构（该类为 private，此处独立定义）。
private final class RSIScriptedLLM: LLMService, ClosableLLMService, @unchecked Sendable {
    let identifier = "rsi-scripted"
    let supportsTools = true
    private let lock = NSLock()
    private var call = 0
    private var _closeCount = 0

    var closeCount: Int {
        lock.lock(); defer { lock.unlock() }
        return _closeCount
    }

    func close() {
        lock.lock()
        _closeCount += 1
        lock.unlock()
    }

    func chatStream(messages: [ChatMessage], tools: [JSONValue],
                    temperature: Double) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        lock.lock()
        let index = call
        call += 1
        lock.unlock()

        return AsyncThrowingStream { continuation in
            if index == 0 {
                continuation.yield(LLMStreamEvent(
                    kind: .done,
                    toolCalls: [ToolCall(id: "call_1", name: "file_tools",
                                         arguments: ["op": .string("write"),
                                                      "path": .string("ok.txt"),
                                                      "content": .string("ok")],
                                         rawArguments: JSONValue.object([
                                             "op": .string("write"),
                                             "path": .string("ok.txt"),
                                             "content": .string("ok"),
                                         ]).jsonString())]))
            } else {
                continuation.yield(LLMStreamEvent(kind: .content, content: "Done."))
                continuation.yield(LLMStreamEvent(kind: .done,
                                                  usage: ["total_tokens": 12]))
            }
            continuation.finish()
        }
    }
}

final class RSIIntegrationTests: XCTestCase {

    // MARK: 工具日志归属与读回

    func testToolCallLogAttributesProbeAndUserRecords() {
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-log-\(UUID().uuidString)")
        ToolCallLog.directoryOverride = tmp
        defer { ToolCallLog.directoryOverride = nil; try? FileManager.default.removeItem(at: tmp) }

        let call = ToolCall(id: "c1", name: "web_scan",
                            arguments: ["url": .string("https://x.example")])
        let ok = ToolResult.ok("ok-body")

        // 探针执行上下文：归属自动打标。
        RSIRun.$context.withValue(
            RSIRunContext(kind: .probe, probeId: "p-log-1",
                          harnessVersion: "v0", rep: 2)) {
            ToolCallLog.recordBatch([call], results: [ok])
        }
        // 用户会话（无上下文）：默认 user。
        ToolCallLog.recordBatch([call], results: [ToolResult.fail("boom")])

        let probeRecords = ToolCallLog.records(probeId: "p-log-1", rep: 2)
        XCTAssertEqual(probeRecords.count, 1)
        XCTAssertEqual(probeRecords[0].sessionKind, "probe")
        XCTAssertEqual(probeRecords[0].probeId, "p-log-1")
        XCTAssertEqual(probeRecords[0].harnessVersion, "v0")
        XCTAssertEqual(probeRecords[0].rep, 2)
        XCTAssertTrue(probeRecords[0].success)

        let userRecords = ToolCallLog.userRecords()
        XCTAssertEqual(userRecords.count, 1)
        XCTAssertEqual(userRecords[0].sessionKind, "user")
        XCTAssertEqual(userRecords[0].probeId, nil)
        XCTAssertFalse(userRecords[0].success)
        XCTAssertEqual(userRecords[0].error, "boom")
    }

    func testUserRecordsSinceFiltersByTimestamp() {
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-log2-\(UUID().uuidString)")
        ToolCallLog.directoryOverride = tmp
        defer { ToolCallLog.directoryOverride = nil; try? FileManager.default.removeItem(at: tmp) }

        let call = ToolCall(id: "c1", name: "rag_tools",
                            arguments: ["op": .string("search")])
        ToolCallLog.recordBatch([call], results: [ToolResult.ok("hit")])
        ToolCallLog.flush()

        XCTAssertEqual(ToolCallLog.userRecords(since: Date().addingTimeInterval(-60)).count, 1)
        XCTAssertEqual(ToolCallLog.userRecords(since: Date().addingTimeInterval(60)).count, 0)
    }

    // MARK: 用户轨迹聚合

    func testUserTrajectorySourceAggregatesByTraceId() {
        var records: [ToolCallRecord] = []
        for (index, trace) in ["trace-a", "trace-a", nil, "trace-b"].enumerated() {
            records.append(ToolCallRecord(
                ts: "2026-12-07T00:00:0\(index)Z", traceId: trace,
                name: "file_tools", arguments: "{}",
                success: index != 2,
                output: "out", error: index == 2 ? "denied" : ""))
        }
        let trajectories = UserTrajectorySource.aggregate(records)
        XCTAssertEqual(trajectories.count, 3)
        let byProbe = Dictionary(uniqueKeysWithValues: trajectories.map { ($0.probeId, $0) })
        XCTAssertEqual(byProbe["user-trace-a"]?.toolCalls.count, 2)
        XCTAssertTrue(byProbe["user-trace-a"]?.passed ?? false)
        XCTAssertEqual(byProbe["user-untraced"]?.toolCalls.count, 1)
        XCTAssertFalse(byProbe["user-untraced"]?.passed ?? true)
        XCTAssertEqual(byProbe["user-trace-b"]?.toolCalls.count, 1)
    }

    // MARK: Harness 版本挂载

    func testHarnessMountAppendsAlwaysOnTextAndPluginRules() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-mount-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let components = HarnessComponents(root: root)
        let version = try components.ensureDefaultTree()
        // 插件规则（C8）也应挂载。
        let pluginDir = try components.versionDirectory(version)
            .appendingPathComponent("plugin")
        try FileManager.default.createDirectory(at: pluginDir,
                                                withIntermediateDirectories: true)
        try "规则：所有输出必须给出依据。".data(using: .utf8)!
            .write(to: pluginDir.appendingPathComponent("evidence.md"))

        let prompt = HarnessMount.prompt(version: version, components: components)
        XCTAssertTrue(prompt.contains("RSI harness v\(version)"), "缺少版本标记")
        XCTAssertTrue(prompt.contains("系统提示补充段"), "缺少 C1 内容")
        XCTAssertTrue(prompt.contains("工作区纪律"), "缺少 C2 护栏")
        XCTAssertTrue(prompt.contains("规则：所有输出必须给出依据。"), "缺少 C8 插件规则")

        // 不存在的版本：返回空串，不抛错。
        XCTAssertEqual(HarnessMount.prompt(version: "nonexistent",
                                           components: components), "")
    }

    // MARK: RealLoopRunner 端到端（脚本化 LLM）

    func testRealLoopRunnerRunsProbeAndReadsBackTrajectory() async throws {
        let base = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-runner-\(UUID().uuidString)")
        let workspace = base.appendingPathComponent("workspace")
        let logDir = base.appendingPathComponent("logs")
        let componentsRoot = base.appendingPathComponent("components")
        try FileManager.default.createDirectory(at: workspace,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }
        ToolCallLog.directoryOverride = logDir
        defer { ToolCallLog.directoryOverride = nil }

        let components = HarnessComponents(root: componentsRoot)
        let version = try components.ensureDefaultTree()

        var config = AgentConfig()
        config.workspace = workspace.path
        config.llmProvider = "api"
        config.embeddingProvider = "local"

        let llm = RSIScriptedLLM()
        let runner = RealLoopRunner(llm: llm, baseConfig: config,
                                    baseSystemPrompt: "测试系统提示",
                                    componentsRoot: componentsRoot)
        let result = try await RSIRun.$context.withValue(
            RSIRunContext(kind: .probe, probeId: "e2e-probe",
                          harnessVersion: version, rep: 1)) {
            try await runner.run(taskSpec: "在交付目录创建 ok.txt，内容为单词 ok。",
                                 workspace: workspace,
                                 harnessVersion: version,
                                 budget: ProbeBudget(maxTurns: 6, maxSeconds: 60,
                                                    maxToolCalls: 20))
        }
        XCTAssertEqual(result.terminalState.exit, "completed",
                       "终态应为 completed：\(result.terminalState.exit)")
        XCTAssertFalse(result.toolCalls.isEmpty, "应从工具日志读回探针轨迹")
        XCTAssertTrue(result.toolCalls.contains { $0.name == "file_tools" },
                      "轨迹应包含 file_tools 调用")
        // 共享 LLM 不得被探针 Agent 关闭。
        XCTAssertEqual(llm.closeCount, 0, "探针 Agent 关闭时不得卸载共享主模型")
        // 交付物确实落进沙盒工作区。
        let written = try String(contentsOf: workspace.appendingPathComponent("ok.txt"),
                                 encoding: .utf8)
        XCTAssertEqual(written, "ok")
    }

    func testRealLoopRunnerInteractionGatePreempts() async throws {
        let base = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-gate-\(UUID().uuidString)")
        let workspace = base.appendingPathComponent("workspace")
        try FileManager.default.createDirectory(at: workspace,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }

        var config = AgentConfig()
        config.workspace = workspace.path
        config.llmProvider = "api"
        config.embeddingProvider = "local"

        let runner = RealLoopRunner(llm: RSIScriptedLLM(), baseConfig: config,
                                    baseSystemPrompt: "",
                                    interactionGate: { true },
                                    componentsRoot: base)
        let result = try await runner.run(taskSpec: "任意任务", workspace: workspace,
                                          harnessVersion: "0",
                                          budget: ProbeBudget())
        XCTAssertEqual(result.terminalState.exit, "cancelled")
        XCTAssertTrue(result.toolCalls.isEmpty)
    }
}
