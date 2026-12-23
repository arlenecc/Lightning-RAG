import XCTest
@testable import BaseAgentCore

/// 技能执行协议：步骤结构解析、内核按技能生成计划、跟进监督与完整注入。
final class SkillExecutionProtocolTests: XCTestCase {
    private func tempWorkspace(_ tag: String) -> String {
        NSTemporaryDirectory() + "skill-proto-\(tag)-\(UUID().uuidString)"
    }

    private func toolSchema(_ name: String) -> JSONValue {
        .object(["type": .string("function"),
                 "function": .object(["name": .string(name),
                                      "description": .string("测试工具 \(name)"),
                                      "parameters": .object([:])])])
    }

    private func textStream(_ text: String) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(LLMStreamEvent(kind: .content, content: text))
            continuation.yield(LLMStreamEvent(kind: .done, rawContent: text))
            continuation.finish()
        }
    }

    private func callStream(_ call: ToolCall) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(LLMStreamEvent(kind: .done, toolCalls: [call]))
            continuation.finish()
        }
    }

    private final class CallCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func next() -> Int {
            lock.lock(); count += 1; defer { lock.unlock() }; return count
        }
    }

    /// 有序列表与编号标题都能提取，frontmatter 与 Examples 段落被排除。
    func testExtractStepsFromOrderedListAndHeadings() {
        let body = """
        ---
        name: 21-day-self-interview
        ---
        # 21 天自我访谈

        ## 准备
        1. 每天固定留出 15 分钟
        2. 准备一本笔记本

        ## Day 1
        3. 问自己：今天我在做什么？

        ## Examples
        1. 示例一（不应被当成步骤）
        2. 示例二（不应被当成步骤）

        ## When not to use
        1. 紧急任务
        """
        let steps = SkillExecutionProtocol.extractSteps(from: body)
        XCTAssertEqual(steps.count, 3)
        XCTAssertTrue(steps[0].contains("每天固定留出 15 分钟"))
        XCTAssertTrue(steps[2].contains("今天我在做什么"))
        XCTAssertFalse(steps.contains { $0.contains("示例") || $0.contains("紧急任务") })
    }

    /// 少于 2 条步骤时不强行建计划，避免把普通说明文档误当流程。
    func testMakePlanRequiresAtLeastTwoSteps() {
        XCTAssertNil(SkillExecutionProtocol.makePlan(
            skillName: "notes", body: "# Notes\n1. 只有一步"))
        let plan = SkillExecutionProtocol.makePlan(
            skillName: "demo",
            body: "## Step 1: 收集材料\n## Step 2: 汇总输出")
        XCTAssertNotNil(plan)
        XCTAssertEqual(plan?.steps.count, 2)
        XCTAssertEqual(plan?.steps.first?.status, "doing")
        XCTAssertEqual(plan?.steps.last?.status, "pending")
        XCTAssertTrue(SkillExecutionProtocol.isSkillExecutionPlan(plan!))
    }

    /// 内核在 skill_tools(op="load") 成功后：完整注入 SKILL.md（超 maxToolChars 也不裁），
    /// 并自动按步骤生成执行计划。
    func testSkillLoadInjectsFullBodyAndCreatesExecutionPlan() async throws {
        let workspace = tempWorkspace("load")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        try FileManager.default.createDirectory(atPath: workspace,
                                                withIntermediateDirectories: true)
        var config = AgentConfig()
        config.workspace = workspace
        config.kernelMaxToolChars = 300  // 故意设小，验证技能正文豁免裁剪

        let steps = (1...20).map {
            "\($0). 具体动作 \($0)：\(String(repeating: "步骤内容", count: 20))"
        }
        let body = "# 长技能\n" + steps.joined(separator: "\n")
        XCTAssertGreaterThan(body.count, config.kernelMaxToolChars)

        let counter = CallCounter()
        let call = ToolCall(id: "c1", name: "skill_tools",
                            arguments: ["op": .string("load"),
                                        "name": .string("long-skill")])
        let runtime = KernelRuntime(
            stream: { _, _, _ in
                counter.next() == 1 ? self.callStream(call) : self.textStream("已按技能执行。")
            },
            execute: { calls in calls.map { _ in ToolResult.ok(body) } },
            schemas: { [self.toolSchema("skill_tools")] },
            log: { _ in })
        let loop = KernelLoop(runtime: runtime, config: config, callbacks: nil,
                              systemPrompt: { BASE_SYSTEM_PROMPT }, maxTurns: 6)
        _ = await loop.run("使用 long-skill 完成这个任务", toolsEnabled: true)

        let record = loop.session.turns.first?.toolResults.first
        XCTAssertEqual(record?.content, body, "SKILL.md 必须完整注入，不裁剪")
        XCTAssertNil(record?.kernelNote, "SKILL.md 不应生成 spill 回读句柄")
        let plan = try XCTUnwrap(loop.session.getPlan())
        XCTAssertTrue(SkillExecutionProtocol.isSkillExecutionPlan(plan))
        XCTAssertEqual(plan.steps.count, 20)
        // 模型未实际执行步骤就文字收尾时，协议不得把未做步骤伪装成 done。
        XCTAssertTrue(plan.steps.allSatisfy { $0.status == "blocked" },
                      "实际状态：\(Set(plan.steps.map(\.status)))")
    }

    /// 技能计划未闭合时，模型只输出总结要被监督提醒继续推进（有上限）。
    func testSkillSupervisionBlocksSummaryOnlyFinish() async throws {
        let workspace = tempWorkspace("supervise")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        try FileManager.default.createDirectory(atPath: workspace,
                                                withIntermediateDirectories: true)
        var config = AgentConfig()
        config.workspace = workspace
        let body = """
        # 自我访谈
        1. 准备记录本
        2. 完成第一天提问
        """
        let counter = CallCounter()
        let load = ToolCall(id: "c1", name: "skill_tools",
                            arguments: ["op": .string("load"), "path": .string("self-interview")])
        let runtime = KernelRuntime(
            stream: { _, _, _ in
                switch counter.next() {
                case 1: return self.callStream(load)
                default: return self.textStream("这是技能文档的完整总结，建议你今晚开始第一步。")
                }
            },
            execute: { calls in calls.map { _ in ToolResult.ok(body) } },
            schemas: { [self.toolSchema("skill_tools")] },
            log: { _ in })
        let loop = KernelLoop(runtime: runtime, config: config, callbacks: nil,
                              systemPrompt: { BASE_SYSTEM_PROMPT }, maxTurns: 6)
        _ = await loop.run("加载并使用自我访谈技能", toolsEnabled: true)

        let prompts = loop.session.turns.map(\.prompt).joined(separator: "\n")
        XCTAssertTrue(prompts.contains("技能执行监督"),
                      "只总结不执行应触发技能执行监督提醒")
    }
}
