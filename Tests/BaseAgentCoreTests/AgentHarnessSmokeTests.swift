import XCTest
import Foundation
@testable import BaseAgentCore

/// Agent harness 的**纯确定性**冒烟套件：不依赖真模型、网络或环境变量。
/// 这是 CI 上「必绿」的最小边界；新增护栏/协议字段时先在这里补断言。
final class AgentHarnessSmokeTests: XCTestCase {

    // MARK: 第 1 批：请求级预算 / 结构化协议

    func testLedgerDefaultsNeverStopAndKeepExistingBehavior() {
        let ledger = RequestLedger(limits: RequestLedger.Limits())
        for _ in 0..<200 {
            ledger.noteTurn(tokensIn: 100, tokensOut: 50)
            ledger.noteToolBatch(count: 8, ragSearchCount: 5)
        }
        XCTAssertNil(ledger.stopReasonIfExceeded(),
                     "默认限额全禁用，必须与旧版行为一致（不停止）")
        XCTAssertEqual(ledger.snapshot["turns"], 200)
        XCTAssertEqual(ledger.snapshot["tool_calls"], 1600)
    }

    func testLedgerStopsOnEachConfiguredLimit() {
        let turns = RequestLedger(limits: .init(maxTotalTurns: 2))
        turns.noteTurn(); XCTAssertNil(turns.stopReasonIfExceeded())
        turns.noteTurn(); XCTAssertEqual(turns.stopReasonIfExceeded()?.reason, "max_total_turns")

        let tools = RequestLedger(limits: .init(maxToolCalls: 3))
        tools.noteToolBatch(count: 3)
        XCTAssertEqual(tools.stopReasonIfExceeded()?.reason, "max_tool_calls")

        let fails = RequestLedger(limits: .init(maxConsecutiveFailures: 2))
        fails.noteTurn(hadFailures: true); fails.noteTurn(hadFailures: true)
        XCTAssertEqual(fails.stopReasonIfExceeded()?.reason, "consecutive_failures")
        // 成功轮清零连续失败。
        let reset = RequestLedger(limits: .init(maxConsecutiveFailures: 2))
        reset.noteTurn(hadFailures: true); reset.noteTurn(hadFailures: false)
        XCTAssertNil(reset.stopReasonIfExceeded())

        let rag = RequestLedger(limits: .init(maxRagSearches: 2))
        rag.noteToolBatch(count: 1, ragSearchCount: 2)
        XCTAssertEqual(rag.stopReasonIfExceeded()?.reason, "rag_search_budget")
    }

    func testLedgerNearingLimitWarnsOnlyWhenConfigured() {
        let off = RequestLedger(limits: RequestLedger.Limits())
        for _ in 0..<50 {
            off.noteTurn()
            off.noteToolBatch(count: 5)
        }
        XCTAssertNil(off.nearingLimit(), "限额全禁用时不得产生任何预警（零行为变化）")

        let turns = RequestLedger(limits: .init(maxTotalTurns: 10))
        turns.noteTurn(); turns.noteTurn()
        XCTAssertNil(turns.nearingLimit(), "未到 80% 不预警")
        for _ in 0..<6 { turns.noteTurn() }
        XCTAssertEqual(turns.nearingLimit()?.reason, "max_total_turns")

        let tools = RequestLedger(limits: .init(maxToolCalls: 5))
        tools.noteToolBatch(count: 4)
        XCTAssertEqual(tools.nearingLimit()?.reason, "max_tool_calls")
        XCTAssertNil(tools.stopReasonIfExceeded(), "预警不得等于停止")
    }

    func testSubAgentToolCallObeysRequestBudget() async {
        let slow = SlowTool(name: "web_search", seconds: 5)
        let call = ToolCall(id: "1", name: "web_search",
                            arguments: ["query": .string("x")])
        let text = await DelegateTaskTool.execute(
            call, tools: [slow], config: AgentConfig(), callbacks: nil,
            budget: ToolExecutionBudget(timeoutSeconds: 0.05, operation: "subagent"),
            isCancelled: { false })
        XCTAssertTrue(text.hasPrefix("ERROR"), text)
        XCTAssertTrue(text.contains("超时"), text)

        // 不注入预算（兼容旧入口）时行为不变：正常拿结果。
        let fast = StubTool(name: "web_search", output: "ok")
        let plain = await DelegateTaskTool.execute(
            call, tools: [fast], config: AgentConfig(), callbacks: nil,
            budget: nil, isCancelled: { false })
        XCTAssertEqual(plain, "ok")
    }

    func testFinishReasonParsingAndLengthTruncationContract() {
        XCTAssertEqual(LLMStreamEvent.FinishReason(raw: "stop"), .stop)
        XCTAssertEqual(LLMStreamEvent.FinishReason(raw: "tool_calls"), .toolCalls)
        XCTAssertEqual(LLMStreamEvent.FinishReason(raw: "length"), .length)
        XCTAssertEqual(LLMStreamEvent.FinishReason(raw: nil), .other)
        let done = LLMStreamEvent(kind: .done, truncated: true, finishReason: .length)
        XCTAssertTrue(done.truncated, "length 必须复用内核既有截断重试路径")
        XCTAssertEqual(done.finishReason?.rawValue, "length")
    }

    func testToolErrorKindAndInterruptFactory() {
        let permanent = ToolResult.fail("bad path", kind: .permanent)
        XCTAssertEqual(permanent.errorKind, .permanent)
        XCTAssertNil(ToolResult.ok("ok").errorKind)
        let interrupt = ToolResult.interrupt("需要用户确认")
        XCTAssertTrue(interrupt.shouldExit, ".interrupt 退出边必须可达")
        XCTAssertEqual(AgentToolDispatcher.classify(CancellationError()), .needsUser)
    }

    // MARK: 第 2 批：权限策略 / 会话快照 / 多模态

    func testToolPolicyDefaultsDoNotChangeBehavior() {
        let config = AgentConfig()
        XCTAssertFalse(config.toolReadOnlyMode)
        XCTAssertTrue(config.toolDenyList.isEmpty)
        XCTAssertFalse(config.toolHardDenyEnabled, "硬拦截默认必须关闭，避免误伤正常命令")
        XCTAssertEqual(config.requestMaxRagSearches, 0, "请求级检索预算默认必须禁用")
        if case .deny = ToolPolicy.evaluate(name: "file_tools",
                                            args: ["op": .string("read")], config: config) {
            XCTFail("默认配置不应拒绝任何正常调用")
        }
        // 默认关闭时，连灾难性命令也沿用旧的「确认后放行」链路。
        if case .deny = ToolPolicy.evaluate(
            name: "shell_run", args: ["command": .string("sudo rm -rf /")], config: config) {
            XCTFail("默认关闭的硬拦截不应生效")
        }
        var locked = config
        locked.toolDenyList = "shell_run,code_run"
        if case .deny(let reason) = ToolPolicy.evaluate(name: "code_run", args: [:], config: locked) {
            XCTAssertTrue(reason.contains("策略禁用"))
        } else { XCTFail("deny-list 未生效") }
        var readOnly = config
        readOnly.toolReadOnlyMode = true
        if case .deny = ToolPolicy.evaluate(name: "file_tools",
                                            args: ["op": .string("write")], config: readOnly) {
        } else { XCTFail("只读模式未拦下写操作") }
        var armed = config
        armed.toolHardDenyEnabled = true
        if case .deny(let reason) = ToolPolicy.evaluate(
            name: "shell_run", args: ["command": .string("sudo rm -rf /")], config: armed) {
            XCTAssertTrue(reason.contains("硬拦截"))
        } else { XCTFail("灾难性命令未被硬拦截") }
        // 关键回归：常见清理命令不得被 "rm -rf /" 子串误伤。
        for safe in ["rm -rf /tmp/build", "rm -rf /Users/me/.cache/foo",
                     "echo 'rm -rf /tmp/x'"] {
            if case .deny = ToolPolicy.evaluate(
                name: "shell_run", args: ["command": .string(safe)], config: armed) {
                XCTFail("正常命令被误伤：\(safe)")
            }
        }
    }

    func testSessionSnapshotRoundTrip() throws {
        let session = Session(budget: ContextBudget(total: 30_000))
        let rec = TurnRecord(index: 0, prompt: "hello", assistantText: "world",
                             toolResults: [ToolResultRecord(id: "1", name: "file_tools", content: "ok")],
                             summary: "greeting", tokens: 12)
        session.turns = [rec]
        session.working["key_info"] = .string("kept")
        let data = try JSONEncoder().encode(session.makeSnapshot())
        let restored = try JSONDecoder().decode(SessionSnapshot.self, from: data)
        let other = Session(budget: ContextBudget(total: 30_000))
        other.restore(from: restored)
        XCTAssertEqual(other.turns.count, 1)
        XCTAssertEqual(other.turns.first?.assistantText, "world")
        XCTAssertEqual(other.turns.first?.toolResults.first?.content, "ok")
        XCTAssertEqual(other.working["key_info"]?.stringValue, "kept")
        // 版本不符时不得假装恢复成功（调用方据此决定是否失效 KV）。
        var bad = restored
        bad.version = 99
        XCTAssertFalse(other.restore(from: bad))
        XCTAssertEqual(other.turns.count, 1, "失败恢复不得改动现有历史")
    }

    func testSessionSnapshotKeepsImages() throws {
        let image = Data([0x89, 0x50, 0x4E, 0x47])
        let session = Session(budget: ContextBudget(total: 30_000))
        session.turns = [TurnRecord(index: 0, prompt: "look", images: [image])]
        let data = try JSONEncoder().encode(session.makeSnapshot())
        let restored = try JSONDecoder().decode(SessionSnapshot.self, from: data)
        let other = Session(budget: ContextBudget(total: 30_000))
        XCTAssertTrue(other.restore(from: restored))
        XCTAssertEqual(other.turns.first?.images, [image], "含图会话恢复不得丢图片")
    }

    func testImageTokensAndWireFormat() {
        let bytes = Data(repeating: 0xFF, count: 40_960)
        XCTAssertGreaterThan(TokenEstimator.estimate(images: [bytes]), 0)
        XCTAssertEqual(TokenEstimator.estimate(images: []), 0)
        let png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 0])
        let msg = ChatMessage(role: .user, content: "看图", images: [png])
        let wire = msg.wire()
        guard let parts = wire["content"] as? [[String: Any]] else {
            return XCTFail("受支持格式的图片必须使用多模态 content 数组")
        }
        XCTAssertEqual(parts.count, 2)
        XCTAssertEqual(parts.first?["type"] as? String, "text")
        XCTAssertEqual(parts.last?["type"] as? String, "image_url")
        let urlPNG = (parts.last?["image_url"] as? [String: Any])?["url"] as? String
        XCTAssertTrue(urlPNG?.hasPrefix("data:image/png;base64,") == true,
                      "PNG 附件必须按 magic bytes 输出正确 MIME")
        let plain = ChatMessage(role: .user, content: "纯文本").wire()
        XCTAssertEqual(plain["content"] as? String, "纯文本",
                       "无图片消息格式必须保持原样（KV/API 兼容）")
        // 端点不支持的格式不能伪造 jpeg：保持纯文本结构，避免整轮 400。
        let unsupported = ChatMessage(role: .user, content: "看图", images: [bytes]).wire()
        XCTAssertEqual(unsupported["content"] as? String, "看图",
                       "未知/不支持格式应跳过而不是伪造 MIME")
        // ISO-BMFF 的 ftyp 是 MP4/MOV/HEIC/AVIF 共用签名，不能据此判图片。
        let isoBmff = Data([0, 0, 0, 24, 0x66, 0x74, 0x79, 0x70, 0x6D, 0x70, 0x34, 0x32])
        let isoWire = ChatMessage(role: .user, content: "视频?", images: [isoBmff]).wire()
        XCTAssertEqual(isoWire["content"] as? String, "视频?")
    }

    // MARK: golden 快照：提示词漂移必须人工审阅

    func testSystemPromptGoldenSnapshot() throws {
        // Fixtures 已在 Package.swift 声明为 .copy 资源：优先从测试 bundle 读，
        // 保证把 .xctest 挪到没有源码树的机器上也能跑；#filePath 作为开发态兜底。
        let url = Bundle.module.url(forResource: "system_prompt.golden",
                                    withExtension: "txt", subdirectory: "Fixtures")
            ?? URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .appendingPathComponent("Fixtures/system_prompt.golden.txt")
        let golden = try String(contentsOf: url, encoding: .utf8)
        XCTAssertEqual(BASE_SYSTEM_PROMPT.trimmingCharacters(in: .whitespacesAndNewlines),
                       golden.trimmingCharacters(in: .whitespacesAndNewlines),
                       "system prompt 已变更：请审阅改动对 KV 前缀/模型行为的影响后更新 golden")
    }

    // MARK: 预算自适应 / token 校准 / 工具自动重试 / 子代理白名单

    func testKernelContextBudgetFollowsModelWindow() {
        var config = AgentConfig()
        XCTAssertEqual(config.kernelMaxContextTokens, 0, "默认应为自动模式")
        let window = config.effectiveMainContextTokens
        XCTAssertEqual(config.effectiveKernelContextTokens,
                       max(8_192, Int(Double(window) * 0.9)),
                       "自动模式应取模型窗口的 90%")
        config.kernelMaxContextTokens = 20_000
        XCTAssertEqual(config.effectiveKernelContextTokens, min(20_000, window))
        config.kernelMaxContextTokens = 1_000_000
        XCTAssertEqual(config.effectiveKernelContextTokens, window,
                       "显式值不得超过模型实际窗口")
    }

    func testTokenCalibrationOnlyScalesUpWithEWMA() {
        let budget = ContextBudget(total: 30_000)
        XCTAssertEqual(budget.calibrationFactor, 1.0, accuracy: 1e-9)
        for _ in 0..<10 { budget.observeTokenRatio(2.0) }
        XCTAssertGreaterThan(budget.calibrationFactor, 1.5)
        XCTAssertLessThanOrEqual(budget.calibrationFactor, 2.5)
        XCTAssertGreaterThan(budget.calibrated(1_000), 1_000)
        for _ in 0..<20 { budget.observeTokenRatio(0.2) }
        XCTAssertGreaterThanOrEqual(budget.calibrationFactor, 1.0,
                                    "校准只放大不缩小，避免低估越界")
    }

    func testRunWithRetryRetryableReadOnlyOnly() async {
        let call = ToolCall(id: "c1", name: "flaky", arguments: [:])
        // 前两次 retryable 失败 → 自动重试后成功。
        let flaky = FlakyTool(failures: 2, kind: .retryable)
        let result = await AgentToolDispatcher.runWithRetry(
            flaky, call, allowRetry: true, isCancelled: { false })
        XCTAssertTrue(result.success)
        XCTAssertEqual(flaky.attempts, 3)

        // 非只读（allowRetry=false）不自动重试。
        let noRetry = FlakyTool(failures: 2, kind: .retryable)
        let r2 = await AgentToolDispatcher.runWithRetry(
            noRetry, call, allowRetry: false, isCancelled: { false })
        XCTAssertFalse(r2.success)
        XCTAssertEqual(noRetry.attempts, 1)

        // permanent 错误不重试。
        let permanent = FlakyTool(failures: 2, kind: .permanent)
        _ = await AgentToolDispatcher.runWithRetry(
            permanent, call, allowRetry: true, isCancelled: { false })
        XCTAssertEqual(permanent.attempts, 1)
    }

    func testSubAgentWhitelistBlocksWritesAndUnknownTools() async {
        let writeTool = StubTool(name: "file_tools", output: "should-not-run")
        let readTool = StubTool(name: "web_search", output: "ok")
        let writeCall = ToolCall(id: "1", name: "file_tools",
                                 arguments: ["op": .string("write")])
        let unknownCall = ToolCall(id: "2", name: "shell_run", arguments: [:])
        let readCall = ToolCall(id: "3", name: "web_search",
                                arguments: ["query": .string("x")])

        var text = await DelegateTaskTool.execute(writeCall, tools: [writeTool],
                                                  isCancelled: { false })
        XCTAssertTrue(text.hasPrefix("ERROR"), "子代理不得执行写操作")
        XCTAssertEqual(writeTool.runs, 0)

        text = await DelegateTaskTool.execute(unknownCall, tools: [],
                                              isCancelled: { false })
        XCTAssertTrue(text.hasPrefix("ERROR"), "子代理不得调用未授权工具")

        text = await DelegateTaskTool.execute(readCall, tools: [readTool],
                                              isCancelled: { false })
        XCTAssertEqual(text, "ok")
        XCTAssertEqual(readTool.runs, 1)
    }

    func testRecallHistoryFindsArchivedSnippetAndHandlesMiss() async throws {
        let root = NSTemporaryDirectory() + "recall-history-\(UUID().uuidString.prefix(6))"
        try FileManager.default.createDirectory(atPath: root,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: root) }
        let directory = MemoryDirectory(workspace: root)
        directory.ensureLayout()
        let day = MemoryDirectory.dayString(Date())
        let archived = """
        @@SESSION-BEGIN s1 | 2026-12-09T00:00:00Z
        @@USER
        我们项目的部署端口是 18080
        @@AGENT
        收到，端口 18080 已记录
        @@SESSION-END s1 | 2026-12-09T00:01:00Z

        """
        try archived.write(toFile: directory.rawFile(day: day),
                           atomically: true, encoding: .utf8)

        var config = AgentConfig()
        config.workspace = root
        let tool = RecallHistoryTool(config: config)

        let hit = try await tool.run(["query": .string("18080")])
        XCTAssertTrue(hit.success)
        XCTAssertTrue(hit.output.contains("18080"), "应命中归档原文：\(hit.output)")

        let miss = try await tool.run(["query": .string("不存在的词条")])
        XCTAssertTrue(miss.success)
        XCTAssertTrue(miss.output.contains("没有命中"))
    }

    // MARK: trace 隔离（TaskLocal，不写盘即可验证绑定关系）
    func testTraceTaskLocalIsolation() async {
        XCTAssertNil(AgentTrace.current)
        await AgentTrace.withNewTrace(id: "smoke-trace-id", enabled: false) {
            XCTAssertEqual(AgentTrace.current?.traceId, "smoke-trace-id")
            XCTAssertFalse(AgentTrace.current?.enabled ?? true)
            AgentTrace.record(phase: "noop") // 关闭开关：零写盘
        }
        XCTAssertNil(AgentTrace.current)
    }

    // MARK: 第二轮复核：生产装配回归护栏

    func testNewFeatureDefaultsPreserveExistingBehavior() {
        let config = AgentConfig()
        XCTAssertEqual(config.requestMaxRagSearches, 0)
        XCTAssertEqual(config.requestMaxToolCalls, 0)
        XCTAssertEqual(config.requestWallClockSeconds, 0)
        XCTAssertEqual(config.requestMaxConsecutiveFailures, 0)
        XCTAssertEqual(config.requestMaxCumulativeTokens, 0)
        XCTAssertFalse(config.agentTraceEnabled, "trace 默认关闭：未显式开启时零额外磁盘 IO")
        XCTAssertFalse(config.sessionSnapshotEnabled)
        XCTAssertFalse(config.memoryAutoRecallAtFoldBoundary)
        XCTAssertFalse(config.enableSubAgentTool)
        XCTAssertFalse(config.toolHardDenyEnabled)
        XCTAssertFalse(config.contextTokenizerCalibration)
        XCTAssertFalse(config.llmFallbackEnabled, "主模型降级默认关闭")
        XCTAssertFalse(config.shellSandboxEnabled, "shell 沙箱默认关闭")
        XCTAssertEqual(config.autoContinueSegments, 2)
        XCTAssertEqual(config.subAgentMaxTurns, 6)
        XCTAssertEqual(config.subAgentMaxToolCalls, 12)
        XCTAssertNotEqual(ExitReason.budgetExceeded, ExitReason.interrupt,
                          "预算耗尽与工具中断必须是两条不同的终止边")
    }

    func testLedgerFailureOutcomeIsWiredAfterACT() {
        let ledger = RequestLedger(limits: .init(maxConsecutiveFailures: 2))
        // 模拟生产装配：THINK 先 noteTurn（不传 hadFailures），ACT 后单独记账。
        ledger.noteTurn(tokensIn: 10, tokensOut: 5)
        ledger.noteFailureOutcome(true)
        XCTAssertNil(ledger.stopReasonIfExceeded())
        ledger.noteTurn(tokensIn: 10, tokensOut: 5)
        ledger.noteFailureOutcome(true)
        XCTAssertEqual(ledger.stopReasonIfExceeded()?.reason, "consecutive_failures")
        let reset = RequestLedger(limits: .init(maxConsecutiveFailures: 2))
        reset.noteTurn(); reset.noteFailureOutcome(true)
        reset.noteTurn(); reset.noteFailureOutcome(false)
        XCTAssertNil(reset.stopReasonIfExceeded(), "成功轮必须清零连续失败")
    }

    func testEmptySnapshotCannotWipeActiveSession() {
        let session = Session(budget: ContextBudget(total: 30_000))
        session.turns = [TurnRecord(index: 0, prompt: "keep")]
        XCTAssertFalse(session.restore(from: SessionSnapshot()),
                       "空快照不得覆盖活跃历史并触发无谓的全量 prefill")
        XCTAssertEqual(session.turns.count, 1)
    }

    func testHardDenyScansAllOccurrencesAndNeedsCommandPosition() {
        var config = AgentConfig()
        config.toolHardDenyEnabled = true
        for dangerous in ["rm -rf /tmp/build && rm -rf /", "sudo rm -rf /", "rm -rf /.."] {
            if case .deny = ToolPolicy.evaluate(
                name: "shell_run", args: ["command": .string(dangerous)], config: config) {
            } else { XCTFail("灾难性命令被绕过：\(dangerous)") }
        }
        if case .deny = ToolPolicy.evaluate(
            name: "shell_run", args: ["command": .string("echo 'mkfs. 是格式化工具'")],
            config: config) {
            XCTFail("引文里的裸子串不应被误拒绝")
        }
    }

    func testDoneToolCallNormalizationKeepsCompleteCalls() {
        let complete = ToolCall(id: "1", name: "file_tools",
                                arguments: ["op": .string("read")])
        let kept = OpenAILLMClient.normalizedDoneToolCalls([complete], finishReason: .length)
        XCTAssertFalse(kept.truncated, "参数完整的调用不能因 length 被误判为截断")
        XCTAssertEqual(kept.calls.count, 1)
        XCTAssertFalse(OpenAILLMClient.normalizedDoneToolCalls([], finishReason: .length).truncated,
                       "纯长文本不得触发截断重试链")
        let broken = ToolCall(id: "2", name: "file_tools",
                              arguments: ["__parse_error__": .string("Invalid JSON")])
        let dropped = OpenAILLMClient.normalizedDoneToolCalls([broken], finishReason: .length)
        XCTAssertTrue(dropped.truncated)
        XCTAssertTrue(dropped.calls.isEmpty, "残缺调用必须丢弃，让内核走截断重试")
    }

    func testFirstErrorLineScansBoundedWindowAndFindsTailSignals() {
        let filler = String(repeating: "warning: harmless progress\n", count: 9_000)
        let stderr = filler + "Traceback (most recent call last):\n"
            + "  File \"x.py\", line 1\n"
            + "PermissionError: system-prompt memory is read-only\n"
        XCTAssertTrue(ToolSupport.firstErrorLine(stderr).contains("system-prompt memory"))
        XCTAssertTrue(ToolSupport.firstErrorLine("Process exited with code 127\n")
            .contains("exited with"))
    }
}

// MARK: - 测试桩

/// 前 `failures` 次调用返回指定错误分类，之后成功。
private final class FlakyTool: AgentTool {
    let name = "flaky"
    let description = ""
    var parameters: JSONValue {
        .object(["type": .string("object"), "properties": .object([:])])
    }
    private let failures: Int
    private let kind: ToolErrorKind
    private(set) var attempts = 0

    init(failures: Int, kind: ToolErrorKind) {
        self.failures = failures
        self.kind = kind
    }

    func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        attempts += 1
        return attempts <= failures ? .fail("temporary", kind: kind) : .ok("done")
    }
}

/// 固定输出的只读桩工具。
private final class StubTool: AgentTool {
    let name: String
    let description = ""
    var parameters: JSONValue {
        .object(["type": .string("object"), "properties": .object([:])])
    }
    private let output: String
    private(set) var runs = 0

    init(name: String, output: String) {
        self.name = name
        self.output = output
    }

    func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        runs += 1
        return .ok(output)
    }
}

/// 故意慢的桩工具：验证旁路执行路径也受统一预算约束。
private final class SlowTool: AgentTool {
    let name: String
    let description = ""
    var parameters: JSONValue {
        .object(["type": .string("object"), "properties": .object([:])])
    }
    private let seconds: Double

    init(name: String, seconds: Double) {
        self.name = name
        self.seconds = seconds
    }

    func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
        return .ok("slow")
    }
}
