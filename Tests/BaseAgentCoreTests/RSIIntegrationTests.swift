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

    /// C5/C6/C7/C8 目录组件必须真正进入探针与产品的系统提示，
    /// 否则这些组件上的提案对行为没有任何影响。
    func testHarnessMountCoversSubAgentsSkillsScriptsAndPlugin() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-mount-all-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let components = HarnessComponents(root: root)
        let version = try components.ensureDefaultTree()
        let dir = try components.versionDirectory(version)

        func write(_ relative: String, _ text: String) throws {
            let target = dir.appendingPathComponent(relative)
            try FileManager.default.createDirectory(at: target.deletingLastPathComponent(),
                                                    withIntermediateDirectories: true)
            try text.data(using: .utf8)!.write(to: target)
        }
        try write("sub_agents/researcher/AGENT.md", "子代理：先检索再作答。")
        try write("skills/writer/SKILL.md", "---\nname: writer\n---\n技能：结构化写作。")
        try write("scripts/collect.py", "print('collect')")
        try write("plugin/evidence.md", "插件：所有结论给出依据。")
        // 二进制脚本不得整份塞进 prompt。
        try write("scripts/blob.bin", "PNG\u{0}\u{0}\u{0}binary")

        let prompt = HarnessMount.prompt(version: version, components: components)
        XCTAssertTrue(prompt.contains("子代理：先检索再作答。"), "缺 C5 sub_agents")
        XCTAssertTrue(prompt.contains("技能：结构化写作。"), "缺 C6 skills")
        XCTAssertTrue(prompt.contains("print('collect')"), "缺 C7 scripts")
        XCTAssertTrue(prompt.contains("插件：所有结论给出依据。"), "缺 C8 plugin")
        XCTAssertFalse(prompt.contains("binary"), "二进制脚本不得挂载")
        XCTAssertFalse(prompt.contains("scripts/blob.bin"), "二进制脚本不得挂载")

        // 挂载顺序固定 C1 → C8，目录内按路径字典序。
        let marks = ["C1 systemprompt", "C2 guardrails", "C3 LongTermMEMORY",
                     "C4 tool_guidance", "C5 sub_agents", "C6 skills",
                     "C7 scripts", "C8 plugin"]
        var last = prompt.startIndex
        for mark in marks {
            guard let range = prompt.range(of: "<!-- RSI 组件 \(mark)：",
                                           range: last..<prompt.endIndex) else {
                return XCTFail("缺组件标记 \(mark)")
            }
            last = range.upperBound
        }

        // 同版本树两次生成的追加段逐字一致（确定性）。
        XCTAssertEqual(prompt,
                       HarnessMount.prompt(version: version, components: components))
    }

    /// 组件目录/文件缺失必须容忍：不抛错、不产生空段。
    func testHarnessMountToleratesMissingComponents() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-mount-missing-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let components = HarnessComponents(root: root)
        let version = try components.ensureDefaultTree()
        // 默认树的四个目录组件为空；再删掉两个 always-on 文件。
        let dir = try components.versionDirectory(version)
        try FileManager.default.removeItem(at: dir.appendingPathComponent("guardrails.md"))
        try FileManager.default.removeItem(at: dir.appendingPathComponent("tool_guidance.md"))

        let prompt = HarnessMount.prompt(version: version, components: components)
        XCTAssertTrue(prompt.contains("RSI harness v\(version)"))
        XCTAssertTrue(prompt.contains("系统提示补充段"), "剩余组件仍应挂载")
        XCTAssertFalse(prompt.contains("C2 guardrails"), "已删除的组件不应出现")
        XCTAssertFalse(prompt.contains("C5 sub_agents"), "空目录不应产生段落")
        XCTAssertFalse(prompt.contains("C7 scripts"), "空目录不应产生段落")

        // 整个 components/ 目录都不存在：空串，不抛错、不落盘。
        let emptyRoot = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-mount-empty-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: emptyRoot) }
        let empty = HarnessComponents(root: emptyRoot)
        XCTAssertEqual(HarnessMount.prompt(version: "0", components: empty), "")
    }

    /// 单文件预算：超长文件截断并带标记。
    func testHarnessMountTruncatesOversizedFile() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-mount-file-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let components = HarnessComponents(root: root)
        let version = try components.ensureDefaultTree()
        let dir = try components.versionDirectory(version)
        let big = String(repeating: "长", count: 5_000)
        try big.data(using: .utf8)!
            .write(to: dir.appendingPathComponent("plugin/big.md"))

        let budget = HarnessMount.Budget(maxCharsPerFile: 100, maxTotalChars: 100_000)
        let prompt = HarnessMount.prompt(version: version, components: components,
                                         budget: budget)
        XCTAssertTrue(prompt.contains(HarnessMount.truncationMarker), "缺单文件截断标记")
        XCTAssertTrue(prompt.contains("plugin/big.md"))
        XCTAssertFalse(prompt.contains(String(repeating: "长", count: 101)),
                       "超出单文件预算的内容不得挂载")
    }

    /// 总预算：超出后剩余组件整体省略并列出路径。
    func testHarnessMountStopsAtTotalBudget() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-mount-total-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let components = HarnessComponents(root: root)
        let version = try components.ensureDefaultTree()
        let dir = try components.versionDirectory(version)
        let pluginDir = dir.appendingPathComponent("plugin")
        try FileManager.default.createDirectory(at: pluginDir,
                                                withIntermediateDirectories: true)
        try "插件规则：给出依据。".data(using: .utf8)!
            .write(to: pluginDir.appendingPathComponent("evidence.md"))

        let budget = HarnessMount.Budget(maxCharsPerFile: 10_000, maxTotalChars: 60)
        let prompt = HarnessMount.prompt(version: version, components: components,
                                         budget: budget)
        XCTAssertTrue(prompt.contains(HarnessMount.truncationMarker), "缺总预算截断标记")
        XCTAssertTrue(prompt.contains("总预算"), "应说明是总预算用尽")
        XCTAssertFalse(prompt.contains("插件规则：给出依据。"),
                       "总预算用尽后的组件不得挂载")
    }

    // MARK: 产品 Agent 挂载（纯函数）

    func testProductHarnessMountSkipsWhenRSIDisabled() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-product-off-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let components = HarnessComponents(root: root)
        _ = try components.ensureDefaultTree()

        let result = ProductHarnessMount.systemPrompt(base: "BASE",
                                                     rsiEnabled: false,
                                                     components: components)
        XCTAssertEqual(result.systemPrompt, "BASE", "RSI 关闭时不得追加")
        XCTAssertNil(result.mountedVersion)
        XCTAssertFalse(result.isMounted)
    }

    func testProductHarnessMountAppendsCurrentVersionWhenEnabled() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-product-on-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let components = HarnessComponents(root: root)
        let version = try components.ensureDefaultTree()

        let result = ProductHarnessMount.systemPrompt(base: "BASE",
                                                     rsiEnabled: true,
                                                     components: components)
        XCTAssertEqual(result.mountedVersion, version, "应挂载 components/current 指向的版本")
        XCTAssertTrue(result.isMounted)
        XCTAssertTrue(result.systemPrompt.hasPrefix("BASE"), "原始 base prompt 必须保留在前")
        XCTAssertTrue(result.systemPrompt.contains("RSI harness v\(version)"),
                      "缺版本标记")
        XCTAssertTrue(result.systemPrompt.contains("系统提示补充段"),
                      "缺 C1 组件内容")
    }

    /// 只读解析：只是打开 RSI 开关不得在磁盘上造出组件树。
    func testProductHarnessMountDoesNotCreateTreeWhenUnreadable() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rsi-product-empty-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let components = HarnessComponents(root: root)

        let result = ProductHarnessMount.systemPrompt(base: "BASE",
                                                     rsiEnabled: true,
                                                     components: components)
        XCTAssertEqual(result.systemPrompt, "BASE", "current 不可读时不得追加")
        XCTAssertNil(result.mountedVersion)
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: root.appendingPathComponent("components").path),
            "挂载路径必须只读，不得创建默认组件树")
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

// MARK: - 交付物契约注入

final class RealLoopRunnerTaskTextTests: XCTestCase {

    /// 探针任务文本里的「交付目录」必须被契约补齐：检查器与交付物收集只认
    /// 工作区根目录下的相对路径，契约缺失会把环境歧义变成伪失败。
    func testTaskTextAppendsDeliveryContract() {
        let text = RealLoopRunner.taskText(
            taskSpec: "读取 input.txt，产出两份交付物：summary.md 与 details.md。",
            expectedArtifacts: ["summary.md", "details.md"])
        XCTAssertTrue(text.contains("读取 input.txt"))
        XCTAssertTrue(text.contains("<delivery_contract>"))
        XCTAssertTrue(text.contains("- summary.md"))
        XCTAssertTrue(text.contains("- details.md"))
        XCTAssertTrue(text.contains("工作区根目录"))
    }

    /// 无产物声明时逐字返回任务规格（不注入空契约块）。
    func testTaskTextWithoutArtifactsIsVerbatim() {
        let spec = "回答一个问题。"
        XCTAssertEqual(RealLoopRunner.taskText(taskSpec: spec, expectedArtifacts: []),
                       spec)
        XCTAssertEqual(RealLoopRunner.taskText(taskSpec: spec,
                                               expectedArtifacts: ["  "]),
                       spec)
    }
}
