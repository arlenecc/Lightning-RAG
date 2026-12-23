import XCTest
@testable import BaseAgentCore

/// 内核决策门（complete 收尾拦截 + plan_step 计划评审）单元测试。
///
/// 用 stub 判定器驱动 KernelLoop，验证：
/// - 信息不足时拦截收尾并注入提示，预算耗尽后放行；
/// - 信息足够 / 判定不可用（nil）时静默放行，不额外消耗轮次；
/// - 计划创建后评审步骤，判「不必要」注入一次修订提示（同一计划只评一次）；
/// - 未装配判定器时行为与未接入前完全一致（回归保障）。
final class KernelDecisionGateTests: XCTestCase {

    // MARK: - Stub

    /// 决策判定 stub：按预设返回，同时记录调用内容供断言。
    private final class StubJudge: KernelDecisionJudge, @unchecked Sendable {
        let stepNecessaryResult: Bool?
        let informationSufficientResult: Bool?
        let planCompleteResult: Bool?
        private(set) var stepCalls: [(goal: String, step: String, context: String)] = []
        private(set) var completeCalls: [(task: String, evidence: String)] = []
        private(set) var planCompleteCalls: [(goal: String, steps: [String], task: String)] = []
        private let lock = NSLock()

        init(stepNecessaryResult: Bool? = nil,
             informationSufficientResult: Bool? = nil,
             planCompleteResult: Bool? = nil) {
            self.stepNecessaryResult = stepNecessaryResult
            self.informationSufficientResult = informationSufficientResult
            self.planCompleteResult = planCompleteResult
        }

        func planComplete(goal: String, steps: [String], task: String) async -> Bool? {
            lock.lock(); defer { lock.unlock() }
            planCompleteCalls.append((goal, steps, task))
            return planCompleteResult
        }

        func stepNecessary(goal: String, step: String, context: String) async -> Bool? {
            lock.lock(); defer { lock.unlock() }
            stepCalls.append((goal, step, context))
            return stepNecessaryResult
        }

        func informationSufficient(task: String, evidence: String) async -> Bool? {
            lock.lock(); defer { lock.unlock() }
            completeCalls.append((task, evidence))
            return informationSufficientResult
        }
    }

    // MARK: - 复用工具

    /// 脚本化假模型：第 1 轮按 `firstTurn` 发事件，之后每轮输出纯文本答复。
    private final class ScriptedModel {
        let firstTurn: () -> [LLMStreamEvent]
        let textAnswer: String
        var callCount = 0
        private(set) var userPrompts: [String] = []
        var kernelLogs: [String] = []

        init(firstTurn: @escaping () -> [LLMStreamEvent],
             textAnswer: String = "查询完成：北京今日晴，气温 5 到 15 摄氏度，西北风三级，空气质量优。") {
            self.firstTurn = firstTurn
            self.textAnswer = textAnswer
        }

        func stream(_ messages: [ChatMessage]) -> AsyncThrowingStream<LLMStreamEvent, Error> {
            callCount += 1
            let lastUser = messages.last { $0.role == .user }
            userPrompts.append(lastUser?.content ?? "")
            let events: [LLMStreamEvent] = callCount == 1 ? firstTurn() : [
                .init(kind: .content, content: textAnswer),
                .init(kind: .done),
            ]
            return AsyncThrowingStream { c in
                for e in events { c.yield(e) }
                c.finish()
            }
        }
    }

    private func makeRuntime(model: ScriptedModel,
                             session: Session,
                             onExecute: (([ToolCall]) -> Void)? = nil) -> KernelRuntime {
        KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                onExecute?(calls)
                return calls.map { _ in .ok("工具结果：部分信息……") }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) }
        )
    }

    private func makeConfig(maxFinishBlocks: Int = 2,
                            maxPlanReviews: Int = 1) -> AgentConfig {
        var config = AgentConfig()
        config.kernelConsolidateEvery = 24
        config.kernelRawTurns = 50
        config.kernelDecisionGateMaxFinishBlocks = maxFinishBlocks
        config.kernelDecisionGateMaxPlanReviews = maxPlanReviews
        return config
    }

    /// 多轮脚本化假模型：按 `turns` 顺序逐轮发事件，超出后重复最后一轮。
    private final class MultiTurnModel {
        let turns: [[LLMStreamEvent]]
        private(set) var userPrompts: [String] = []
        var kernelLogs: [String] = []
        private var index = 0

        init(turns: [[LLMStreamEvent]]) { self.turns = turns }

        func stream(_ messages: [ChatMessage]) -> AsyncThrowingStream<LLMStreamEvent, Error> {
            userPrompts.append(messages.last { $0.role == .user }?.content ?? "")
            let events = turns[min(index, turns.count - 1)]
            index += 1
            return AsyncThrowingStream { c in
                for e in events { c.yield(e) }
                c.finish()
            }
        }
    }

    private static func textAnswerTurn() -> [LLMStreamEvent] {
        [.init(kind: .content, content: "查询完成：北京今日晴。"), .init(kind: .done)]
    }

    private static func toolTurnEvents() -> [LLMStreamEvent] {
        [.init(kind: .done, toolCalls: [
            ToolCall(id: "t1", name: "web_search",
                     arguments: ["query": .string("测试查询")]),
        ])]
    }

    private static func planCreateCall() -> ToolCall {
        ToolCall(id: "p1", name: "update_plan",
                 arguments: ["op": .string("create"),
                             "goal": .string("完成测试任务"),
                             "steps": .string("1. 查资料; 2. 总结")])
    }

    /// 在 execute 里真实落一个两步计划（模拟 PlanTool 的行为）。
    private static func installPlan(session: Session) {
        session.setPlan(Plan(goal: "完成测试任务", steps: [
            PlanStep(id: "1", title: "检索相关资料", status: "doing"),
            PlanStep(id: "2", title: "总结给出答复", status: "pending"),
        ]))
    }

    // MARK: - 执行前计划完整性门

    /// 计划完整性不通过：拦下本批实际工具（update_plan 仍放行以便 UI 可见），
    /// 注入要求修订计划的提示，且判定只针对计划本身、不含工具结果。
    func testPlanCompleteGateBlocksToolsBeforeExecution() async {
        let judge = StubJudge(planCompleteResult: false)
        let create = ToolCall(id: "p1", name: "update_plan", arguments: [
            "op": .string("create"),
            "goal": .string("查北京天气并总结"),
            "steps": .array([
                .object(["title": .string("搜索天气"), "status": .string("pending")]),
                .object(["title": .string("总结答复"), "status": .string("pending")]),
            ]),
        ])
        let web = ToolCall(id: "t1", name: "web_search",
                           arguments: ["query": .string("北京天气")])
        let model = ScriptedModel(firstTurn: {
            [.init(kind: .done, toolCalls: [create, web])]
        })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        var executedNames: [[String]] = []
        let runtime = makeRuntime(model: model, session: session, onExecute: { calls in
            executedNames.append(calls.map(\.name))
        })
        let loop = KernelLoop(runtime: runtime,
                              config: makeConfig(maxPlanReviews: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 6)
        loop.decisionJudge = judge
        _ = await loop.run("查北京天气并总结")

        // 计划完整性判定被调用，且只拿到 goal/steps/task，没有工具结果。
        XCTAssertEqual(judge.planCompleteCalls.count, 1)
        XCTAssertEqual(judge.planCompleteCalls.first?.steps, ["搜索天气", "总结答复"])
        // 第一批实际执行里不应含 web_search（被完整性门拦下）；update_plan 放行。
        XCTAssertTrue(executedNames.first?.contains("web_search") != true,
            "计划完整性未通过时实际工具不应被执行：\(executedNames)")
        // 下一轮 prompt 必须带「完善计划」的提示。
        XCTAssertTrue(model.userPrompts.contains { $0.contains("完善") || $0.contains("修订") },
            "应提示模型先完善计划：\(model.userPrompts)")
    }

    /// 两批模式：第一批只 create 计划（本批无实际工具），第二批才发工具。
    /// 门必须靠 session 里的现有计划在第二批执行前评审——不能只在 create 同批评审。
    func testPlanCompleteGateCoversPlanFromPreviousTurn() async {
        let judge = StubJudge(planCompleteResult: false)
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        Self.installPlan(session: session)
        let web = ToolCall(id: "t1", name: "web_search",
                           arguments: ["query": .string("北京天气")])
        let model = ScriptedModel(firstTurn: {
            [.init(kind: .done, toolCalls: [web])]
        })
        var executedNames: [[String]] = []
        let runtime = makeRuntime(model: model, session: session, onExecute: { calls in
            executedNames.append(calls.map(\.name))
        })
        let loop = KernelLoop(runtime: runtime,
                              config: makeConfig(maxPlanReviews: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 6)
        loop.decisionJudge = judge
        _ = await loop.run("查北京天气并总结")

        XCTAssertEqual(judge.planCompleteCalls.count, 1,
            "第二批纯工具也必须先评审 session 里的计划：\(judge.planCompleteCalls)")
        XCTAssertTrue(executedNames.first?.contains("web_search") != true,
            "计划完整性未通过时第二批工具也应被拦：\(executedNames)")
    }

    /// 计划完整性通过：实际工具照常执行（不误伤正常流程）。
    func testPlanCompleteGatePassesToolsWhenComplete() async {
        let judge = StubJudge(planCompleteResult: true)
        let create = ToolCall(id: "p1", name: "update_plan", arguments: [
            "op": .string("create"),
            "goal": .string("查北京天气并总结"),
            "steps": .array([
                .object(["title": .string("搜索天气"), "status": .string("pending")]),
            ]),
        ])
        let web = ToolCall(id: "t1", name: "web_search",
                           arguments: ["query": .string("北京天气")])
        let model = ScriptedModel(firstTurn: {
            [.init(kind: .done, toolCalls: [create, web])]
        })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        var executedNames: [[String]] = []
        let runtime = makeRuntime(model: model, session: session, onExecute: { calls in
            executedNames.append(calls.map(\.name))
        })
        let loop = KernelLoop(runtime: runtime,
                              config: makeConfig(maxPlanReviews: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 6)
        loop.decisionJudge = judge
        _ = await loop.run("查北京天气并总结")
        XCTAssertTrue(executedNames.first?.contains("web_search") == true,
            "计划完整性通过时实际工具应正常执行：\(executedNames)")
    }

    /// patch 修订计划（标题变化 → 签名变化）后再次带着工具来，必须重新评审，
    /// 不能因为旧计划被拦过就永久跳过、或永久拦死。
    func testPlanCompleteGateReevaluatesAfterPatch() async {
        let judge = StubJudge(planCompleteResult: false)
        let makeCreate = { (title: String) in
            ToolCall(id: "p", name: "update_plan", arguments: [
                "op": .string("create"),
                "goal": .string("查北京天气并总结"),
                "steps": .array([.object(["title": .string(title), "status": .string("pending")])]),
            ])
        }
        let web = ToolCall(id: "t", name: "web_search",
                           arguments: ["query": .string("北京天气")])
        let model = MultiTurnModel(turns: [
            [.init(kind: .done, toolCalls: [makeCreate("笼统步骤"), web])],
            // 第二轮：只 patch 把步骤写具体（本轮无实际工具，签名在下一轮生效）。
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "p2", name: "update_plan", arguments: [
                    "op": .string("patch"), "step_id": .string("1"),
                    "title": .string("用 web_search 查北京今日天气并核对温度"),
                ]),
            ])],
            // 第三轮：修订后的计划 + 工具，应触发重新评审。
            [.init(kind: .done, toolCalls: [web])],
            [.init(kind: .content, content: "完成"), .init(kind: .done)],
        ])
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { tc in
                    if tc.name == "update_plan", tc.arguments["op"]?.stringValue == "create",
                       let goal = tc.arguments["goal"]?.stringValue {
                        let titles = (tc.arguments["steps"]?.arrayValue ?? []).compactMap {
                            $0.objectValue?["title"]?.stringValue
                        }
                        session.setPlan(Plan(goal: goal, steps: titles.enumerated().map {
                            PlanStep(id: "\($0.offset + 1)", title: $0.element, status: "doing")
                        }))
                    } else if tc.name == "update_plan", tc.arguments["op"]?.stringValue == "patch",
                              let title = tc.arguments["title"]?.stringValue,
                              var plan = session.getPlan(), !plan.steps.isEmpty {
                        plan.steps[0].title = title
                        session.setPlan(plan)
                    }
                    return .ok("ok")
                }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) }
        )
        let loop = KernelLoop(runtime: runtime,
                              config: makeConfig(maxPlanReviews: 3),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 6)
        loop.decisionJudge = judge
        _ = await loop.run("查北京天气并总结")
        XCTAssertGreaterThanOrEqual(judge.planCompleteCalls.count, 2,
            "patch 改变步骤签名后应重新评审计划：\(judge.planCompleteCalls)")
    }

    // MARK: - complete 门

    /// 信息不足：拦截收尾并注入提示，预算耗尽后放行。
    func testCompleteGateBlocksInsufficientFinish() async {
        let judge = StubJudge(informationSufficientResult: false)
        let model = ScriptedModel(firstTurn: { Self.events(Self.toolTurnEvents()) })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let loop = KernelLoop(runtime: makeRuntime(model: model, session: session),
                              config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        let result = await loop.run("北京今天的天气怎么样")
        print("=== kernel logs ===")
        model.kernelLogs.forEach { print("LOG: \($0)") }
        model.userPrompts.enumerated().forEach { i, p in
            print("PROMPT[\(i)]: \(p.prefix(600))")
        }

        // B1：打回后脚本模型没有产生新工具调用（无信息增量），不再二次判定/拦截。
        XCTAssertEqual(judge.completeCalls.count, 1,
                       "无新信息时不应再打回一次，避免白跑一轮")
        XCTAssertTrue(model.userPrompts.contains {
            $0.contains("决策模型判定当前收集的信息可能不足")
        }, "拦截提示应作为 pending 注入下一轮 user 提示")
        // 首轮工具 → 生成前拦截 → 1 次放行文本 = 2 次调用。
        XCTAssertEqual(model.callCount, 2)
    }

    /// 信息足够：判定放行，不额外消耗轮次。
    func testCompleteGatePassesWhenSufficient() async {
        let judge = StubJudge(informationSufficientResult: true)
        let model = ScriptedModel(firstTurn: { Self.events(Self.toolTurnEvents()) })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let loop = KernelLoop(runtime: makeRuntime(model: model, session: session),
                              config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        let result = await loop.run("北京今天的天气怎么样")

        XCTAssertEqual(judge.completeCalls.count, 1)
        XCTAssertEqual(model.callCount, 2, "足够时应直接放行：工具轮 + 文本轮")
        XCTAssertTrue(result.text.contains("北京今日晴"),
                      "最终文本应原样交付")
    }

    /// rag_tools 的 status（清单）与 outline（大纲）是结构性答案：即使判定器
    /// 返回不足也直接放行，避免「知识库里有什么 / 这本书讲什么」被误判后反复检索。
    func testKBStructureResultBypassesDecisionGate() async {
        for op in ["status", "outline"] {
            let judge = StubJudge(informationSufficientResult: false)
            let model = ScriptedModel(firstTurn: {
                Self.events([.init(kind: .done, toolCalls: [
                    ToolCall(id: "t1", name: "rag_tools",
                             arguments: ["op": .string(op)]),
                ])])
            })
            let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
            let loop = KernelLoop(runtime: makeRuntime(model: model, session: session),
                                  config: makeConfig(maxFinishBlocks: 2),
                                  systemPrompt: { "SYS" }, session: session, maxTurns: 8)
            loop.decisionJudge = judge
            let result = await loop.run("你知识库内有什么")

            XCTAssertEqual(judge.completeCalls.count, 0, "\(op) 结果不应再送判定")
            XCTAssertEqual(model.callCount, 2, "\(op) 应直接进入文本作答：工具轮 + 文本轮")
            XCTAssertFalse(model.userPrompts.contains {
                $0.contains("决策模型判定当前收集的信息可能不足")
            }, "\(op) 不应注入继续检索的拦截提示")
            XCTAssertTrue(model.kernelLogs.contains {
                $0.contains("清单/大纲结果直接放行")
            }, "\(op) 应记录放行日志")
            XCTAssertTrue(result.text.contains("北京今日晴"))
        }
    }

    /// rag_search 返回最高相似度 > 0.5：检索已找到匹配材料，生成前门与
    /// 收尾门都不再送完成度判定（即使判定器会返回「不足」）。
    func testHighConfidenceRagSearchBypassesDecisionGate() async {
        let judge = StubJudge(informationSufficientResult: false)
        let model = ScriptedModel(firstTurn: {
            Self.events([.init(kind: .done, toolCalls: [
                // 不带 op：rag_tools 会按 query 推断为 search，内核也必须识别。
                ToolCall(id: "t1", name: "rag_tools",
                         arguments: ["query": .string("苹果是什么颜色")]),
            ])])
        })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { _ in
                    ToolResult(success: true,
                               output: "### [1] 来源: apple.md\n- 苹果是红色的。",
                               metrics: ["rag_max_score": 0.82])
                }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        let result = await loop.run("苹果是什么颜色")

        XCTAssertEqual(judge.completeCalls.count, 0, "高置信检索不应再送判定")
        XCTAssertEqual(model.callCount, 2, "应直接进入文本作答：工具轮 + 文本轮")
        XCTAssertTrue(model.kernelLogs.contains {
            $0.contains("最高相似度 > 0.5")
        }, "应记录高置信放行日志")
        XCTAssertTrue(result.text.contains("北京今日晴"))
    }

    /// 最高相似度未超过阈值（如重排关闭时的 RRF 分数）：仍走原有完成度判定。
    func testLowConfidenceRagSearchStillJudged() async {
        let judge = StubJudge(informationSufficientResult: false)
        let model = ScriptedModel(firstTurn: {
            Self.events([.init(kind: .done, toolCalls: [
                ToolCall(id: "t1", name: "rag_tools",
                         arguments: ["query": .string("苹果是什么颜色")]),
            ])])
        })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { _ in
                    ToolResult(success: true,
                               output: "### [1] 来源: apple.md\n- 苹果是红色的。",
                               metrics: ["rag_max_score": 0.02])
                }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("苹果是什么颜色")

        XCTAssertEqual(judge.completeCalls.count, 1,
                       "低置信检索仍应触发生成前判定；打回后无新信息则不再二次判定")
        XCTAssertEqual(model.callCount, 2)
    }

    /// 向量检索：最高分只有 0.02（如重排关闭的 RRF），但相关度判定确认存在
    /// 相关切片——两个条件满足其一即放行。极速检索没有最高分指标时同样适用。
    func testRelevanceConfirmedRagSearchBypassesDecisionGate() async {
        let judge = StubJudge(informationSufficientResult: false)
        let model = ScriptedModel(firstTurn: {
            Self.events([.init(kind: .done, toolCalls: [
                ToolCall(id: "t1", name: "rag_tools",
                         arguments: ["query": .string("苹果是什么颜色")]),
            ])])
        })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { _ in
                    ToolResult(success: true,
                               output: "### [1] 来源: apple.md\n- 苹果是红色的。",
                               metrics: ["rag_max_score": 0.02,
                                         "rag_relevance_confirmed": 1])
                }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        let result = await loop.run("苹果是什么颜色")

        XCTAssertEqual(judge.completeCalls.count, 0, "确认相关切片后不应再送判定")
        XCTAssertEqual(model.callCount, 2, "应直接进入文本作答：工具轮 + 文本轮")
        XCTAssertTrue(model.kernelLogs.contains {
            $0.contains("存在与问句相关的切片")
        }, "应记录极速检索的相关切片放行日志")
        XCTAssertTrue(result.text.contains("北京今日晴"))
    }

    /// 极速检索：判定未确认相关切片（全部不相关或判定不可用）时，
    /// 仍走原有完成度判定，不能凭 MaxSim 分数直接放行。
    func testRelevanceNotConfirmedRagSearchStillJudged() async {
        let judge = StubJudge(informationSufficientResult: false)
        let model = ScriptedModel(firstTurn: {
            Self.events([.init(kind: .done, toolCalls: [
                ToolCall(id: "t1", name: "rag_tools",
                         arguments: ["query": .string("苹果是什么颜色")]),
            ])])
        })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { _ in
                    ToolResult(success: true,
                               output: "（知识库中未找到与问句相关的内容）",
                               metrics: ["rag_relevance_confirmed": 0])
                }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("苹果是什么颜色")

        XCTAssertEqual(judge.completeCalls.count, 1,
                       "未确认相关切片时仍应触发生成前判定；打回后无新信息则不再二次判定")
        XCTAssertEqual(model.callCount, 2)
    }

    /// 判定不可用（nil）：静默放行，主流程不受影响。
    func testCompleteGateNilJudgePassesThrough() async {
        let judge = StubJudge(informationSufficientResult: nil)
        let model = ScriptedModel(firstTurn: { Self.events(Self.toolTurnEvents()) })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let loop = KernelLoop(runtime: makeRuntime(model: model, session: session),
                              config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        let result = await loop.run("北京今天的天气怎么样")

        XCTAssertEqual(judge.completeCalls.count, 1)
        XCTAssertEqual(model.callCount, 2, "nil 判定应放行：工具轮 + 文本轮")
        XCTAssertTrue(result.text.contains("北京今日晴"))
    }

    /// 未装配判定器：行为与未接入决策门前完全一致。
    func testNoJudgeKeepsLegacyBehavior() async {
        let model = ScriptedModel(firstTurn: { Self.events(Self.toolTurnEvents()) })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let loop = KernelLoop(runtime: makeRuntime(model: model, session: session),
                              config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        let result = await loop.run("北京今天的天气怎么样")

        XCTAssertEqual(model.callCount, 2)
        XCTAssertTrue(result.text.contains("北京今日晴"))
    }

    // MARK: - plan_step 门

    /// 计划评审发现不必要步骤：注入一次修订提示（同一计划只评一次）。
    func testPlanReviewFlagsUnnecessaryStep() async {
        let judge = StubJudge(stepNecessaryResult: false)
        let model = ScriptedModel(firstTurn: { Self.events([.init(kind: .done, toolCalls: [Self.planCreateCall()])]) })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = makeRuntime(model: model, session: session) { calls in
            if calls.contains(where: {
                $0.name == "update_plan"
                    && $0.arguments["op"]?.stringValue == "create"
            }) {
                Self.installPlan(session: session)
            }
        }
        let loop = KernelLoop(runtime: runtime, config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("完成测试任务")

        XCTAssertEqual(judge.stepCalls.count, 2, "两个未完成步骤都应被评审")
        XCTAssertTrue(model.userPrompts.contains {
            $0.contains("决策模型认为计划中以下步骤可能对目标并非必要")
        }, "评审提示应作为 pending 注入下一轮 user 提示")
    }

    /// 步骤均必要：不注入提示，正常推进。
    func testPlanReviewSilentWhenNecessary() async {
        let judge = StubJudge(stepNecessaryResult: true)
        let model = ScriptedModel(firstTurn: { Self.events([.init(kind: .done, toolCalls: [Self.planCreateCall()])]) })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = makeRuntime(model: model, session: session) { calls in
            if calls.contains(where: {
                $0.name == "update_plan"
                    && $0.arguments["op"]?.stringValue == "create"
            }) {
                Self.installPlan(session: session)
            }
        }
        let loop = KernelLoop(runtime: runtime, config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("完成测试任务")

        XCTAssertEqual(judge.stepCalls.count, 2)
        XCTAssertFalse(model.userPrompts.contains {
            $0.contains("决策模型认为计划中以下步骤")
        }, "全部必要时不注入修订提示")
    }

    /// stepNecessary 能看到上下文：内核把「已成功获取的工具结果概要」传给判定器，
    /// 供其收紧「跳过信息获取步骤」的语义。
    func testStepNecessaryReceivesEvidenceContext() async {
        let judge = StubJudge(stepNecessaryResult: true)
        let model = MultiTurnModel(turns: [
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "w1", name: "web_search",
                         arguments: ["query": .string("北京天气")]),
            ])],
            [.init(kind: .done, toolCalls: [Self.planCreateCall()])],
            Self.textAnswerTurn(),
        ])
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { call in
                    if call.name == "update_plan",
                       call.arguments["op"]?.stringValue == "create" {
                        Self.installPlan(session: session)
                    }
                    return call.name == "web_search"
                        ? .ok("北京今日晴，气温 5 到 15 摄氏度。")
                        : .ok("工具结果：部分信息……")
                }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("北京今天的天气怎么样")

        XCTAssertEqual(judge.stepCalls.count, 2, "两个未完成步骤都应被评审")
        XCTAssertTrue(judge.stepCalls.allSatisfy { $0.context.contains("web_search") },
                      "context 应包含已成功的 web_search 结果概要")
        XCTAssertTrue(judge.stepCalls.contains {
            $0.context.contains("北京今日晴")
        }, "context 应带上工具结果内容片段")
    }

    // MARK: - 检索步骤 skip 硬护栏

    /// 计划已落盘：没有任何成功检索结果时，把检索类步骤标 skipped 的 patch
    /// 被内核拒绝，步骤状态不被修改，并注入更强的纠正提示。
    func testHardGuardBlocksSkipWithoutRetrievalResults() async {
        let judge = StubJudge(stepNecessaryResult: true)
        let model = MultiTurnModel(turns: [
            [.init(kind: .done, toolCalls: [Self.planCreateCall()])],
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "p1", name: "update_plan",
                         arguments: ["op": .string("patch"), "step_id": .string("1"),
                                     "status": .string("skipped")]),
            ])],
            Self.textAnswerTurn(),
        ])
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { call in
                    if call.name == "update_plan",
                       call.arguments["op"]?.stringValue == "create" {
                        Self.installPlan(session: session)
                    }
                    return .ok("工具结果：部分信息……")
                }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("完成测试任务")

        XCTAssertTrue(model.userPrompts.contains {
            $0.contains("内核已拒绝把「检索相关资料」标为 skipped")
        }, "应注入强纠正提示")
        XCTAssertTrue(model.userPrompts.contains {
            $0.contains("立刻执行该检索步骤")
        }, "提示应指明先检索")
        XCTAssertEqual(session.getPlan()?.steps.first?.status, "doing",
                       "被拒绝的 patch 不应修改步骤状态")
        XCTAssertTrue(model.kernelLogs.contains {
            $0.contains("硬护栏：无检索结果，拒绝 skip")
        })
    }

    /// create+patch 同轮发出：计划尚未落盘时回退到本批 create 参数解析，
    /// 同样拦截对检索步骤的 skip。
    func testHardGuardBlocksSkipInSameBatchAsCreate() async {
        let judge = StubJudge(stepNecessaryResult: true)
        let model = MultiTurnModel(turns: [
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "c1", name: "update_plan",
                         arguments: ["op": .string("create"),
                                     "goal": .string("完成测试任务"),
                                     "steps": .array([.string("检索相关资料"),
                                                      .string("总结答复")])]),
                ToolCall(id: "p1", name: "update_plan",
                         arguments: ["op": .string("patch"), "step_id": .string("1"),
                                     "status": .string("skipped")]),
            ])],
            Self.textAnswerTurn(),
        ])
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { call in
                    if call.name == "update_plan",
                       call.arguments["op"]?.stringValue == "create" {
                        Self.installPlan(session: session)
                    }
                    return .ok("工具结果：部分信息……")
                }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("完成测试任务")

        XCTAssertTrue(model.userPrompts.contains {
            $0.contains("内核已拒绝把「检索相关资料」标为 skipped")
        }, "create+patch 同轮也应被硬护栏拦截")
    }

    /// 已有成功检索结果后再 skip：硬护栏不拦截（材料已就位，跳过合理）。
    func testHardGuardAllowsSkipAfterRetrievalSuccess() async {
        let judge = StubJudge(stepNecessaryResult: true)
        let model = MultiTurnModel(turns: [
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "r1", name: "rag_tools",
                         arguments: ["query": .string("苹果是什么颜色")]),
            ])],
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "p1", name: "update_plan",
                         arguments: ["op": .string("patch"), "step_id": .string("1"),
                                     "status": .string("skipped")]),
            ])],
            Self.textAnswerTurn(),
        ])
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { messages, _, _ in model.stream(messages) },
            execute: { calls in
                calls.map { _ in .ok("### [1] 来源: apple.md\n- 苹果是红色的。") }
            },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("苹果是什么颜色")

        XCTAssertFalse(model.userPrompts.contains {
            $0.contains("内核已拒绝")
        }, "已有成功检索结果时不应拦截 skip")
    }

    // MARK: - 真机集成（模型文件缺失时自动跳过）

    /// judgeBinary 真机验证：加载仓库内 Meteor 决策模型，断言二元判定方向正确。
    func testJudgeBinaryWithRealModel() async throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // .../Tests/BaseAgentCoreTests/
            .deletingLastPathComponent()  // .../Tests/
            .deletingLastPathComponent()  // repo root
        let modelDir = repoRoot.appendingPathComponent("models/PKU-KCL-Meteor-0.8B-mlx-int4")
        guard FileManager.default.fileExists(
            atPath: modelDir.appendingPathComponent("readout.safetensors").path) else {
            throw XCTSkip("决策模型文件不存在，跳过真机集成测试")
        }
        let scorer = MeteorDecisionScorer(modelDir: modelDir.path)
        // 足够的证据 → sufficient 概率应偏 true。
        let enough = try await scorer.judgeBinary(
            state: "User task: 查询今天北京的天气\n\nCollected tool results (evidence):\n"
                + "北京今日晴，气温 5 到 15 摄氏度，西北风三级，空气质量优。",
            question: "Is the collected evidence sufficient to fully answer the user's task?",
            trueOption: "sufficient", falseOption: "insufficient")
        // 证据只覆盖任务所需 3 项信息中的 1 项 → sufficient 概率应偏 false
        // （对应模拟实验 premature 场景：信息不齐就收尾）。
        let partial = try await scorer.judgeBinary(
            state: "User task: 查询今天北京的天气（需要气温、风力、空气质量三项信息）\n\n"
                + "Collected tool results (evidence):\n"
                + "北京今日晴，气温 5 到 15 摄氏度。",
            question: "Is the collected evidence sufficient to fully answer the user's task?",
            trueOption: "sufficient", falseOption: "insufficient")
        XCTAssertGreaterThan(enough, 0.5, "证据充分时 sufficient 概率应 > 0.5（实测 \(enough)）")
        XCTAssertLessThan(partial, 0.5, "证据缺失时 sufficient 概率应 < 0.5（实测 \(partial)）")
    }

    // MARK: - A1 / B1 / B2 / C1 / C2 反过度拦截回归

    private final class CapturingScorer: BinaryDecisionScoring, @unchecked Sendable {
        let isReady = true
        let isModelAvailable = true
        private(set) var lastState = ""
        private(set) var lastQuestion = ""
        func judgeBinary(state: String, question: String,
                         trueOption: String, falseOption: String,
                         maxStateChars: Int) async throws -> Double {
            lastState = state; lastQuestion = question
            return 0.9
        }
        func score(query: String, passages: [String], coreSentenceCount: Int,
                   useCoreSentences: Bool, progress: ((Int, Int) -> Void)?) async throws -> [Double] {
            passages.map { _ in 0.5 }
        }
        func warmup() {}
    }

    /// A1：完成度门只判「材料是否足以回答任务」，草稿质量不得混入打分输入。
    func testA1InformationSufficientDoesNotIncludeDraft() async {
        let scorer = CapturingScorer()
        let judge = MeteorKernelJudge(scorer: scorer, finishThreshold: 0.45)
        let ok = await judge.informationSufficient(
            task: "提供认识自己的方法",
            evidence: "材料：日记法、正念练习、自我反思。",
            draft: "这是一份质量很差、不完整、没有执行技能的草稿 ANSWER_MARKER")
        XCTAssertEqual(ok, true)
        XCTAssertFalse(scorer.lastState.contains("ANSWER_MARKER"),
                       "草稿不得进入完成度门的判定输入")
        XCTAssertFalse(scorer.lastState.contains("Draft answer"))
        XCTAssertTrue(scorer.lastQuestion.contains("material sufficient"),
                      "问题应只问材料充分性")
    }

    /// C2：开放式咨询/建议类已有实质长答复时，不触发 complete 门拦截。
    func testC2OpenEndedAdvisoryWithLongDraftIsExempt() async {
        XCTAssertTrue(KernelLoop.isOpenEndedAdvisory("如何能够更好地认识自己？"))
        XCTAssertFalse(KernelLoop.isOpenEndedAdvisory("今天 CNN 的前 5 条新闻是什么"))
        let judge = StubJudge(informationSufficientResult: false)
        let longAnswer = String(repeating: "结合心理学与哲学给出具体可执行的自我认知建议。", count: 20)
        let model = ScriptedModel(firstTurn: { Self.events(Self.toolTurnEvents()) },
                                  textAnswer: longAnswer)
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let loop = KernelLoop(runtime: makeRuntime(model: model, session: session),
                              config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 6)
        loop.decisionJudge = judge
        _ = await loop.run("如何能够更好地认识自己？")
        XCTAssertEqual(judge.completeCalls.count, 0,
                       "开放式咨询有实质答复应完全豁免 complete 门")
        XCTAssertEqual(model.callCount, 2, "不应被打回重跑")
    }

    /// B1 对照：打回后若换了新目标检索（带来新信息），仍允许二次判定/拦截。
    func testB1NewTargetAfterBlockAllowsSecondJudgement() async {
        let judge = StubJudge(informationSufficientResult: false)
        let model = MultiTurnModel(turns: [
            Self.toolTurnEvents(),
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "t2", name: "web_search",
                         arguments: ["query": .string("换一个新关键词")]),
            ])],
            Self.textAnswerTurn(),
        ])
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { _, _, _ in model.stream([]) },
            execute: { calls in calls.map { _ in .ok("新来源的工具结果") } },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("北京今天的天气怎么样")
        XCTAssertEqual(judge.completeCalls.count, 2,
                       "打回后带来新信息时应允许第二次完成度判定")
    }

    /// B1 防绕过：打回后只改 count/top_k 重搜同一目标，不算新信息，不再二次打回。
    func testB1SameTargetDifferentParamIsNotNewInformation() async {
        let judge = StubJudge(informationSufficientResult: false)
        let model = MultiTurnModel(turns: [
            Self.toolTurnEvents(),
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "t2", name: "web_search",
                         arguments: ["query": .string("测试查询"),
                                     "count": .int(10)]),
            ])],
            Self.textAnswerTurn(),
        ])
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let runtime = KernelRuntime(
            stream: { _, _, _ in model.stream([]) },
            execute: { calls in calls.map { _ in .ok("同一目标的结果") } },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("北京今天的天气怎么样")
        XCTAssertEqual(judge.completeCalls.count, 1,
                       "仅改检索参数重跑同一目标不应触发二次完成度判定")
    }

    /// B2：交互式任务打回时提示向用户提问，而不是逼模型补搜。
    func testB2InteractiveTaskHintAsksUser() async {
        let judge = StubJudge(informationSufficientResult: false)
        let model = ScriptedModel(firstTurn: { Self.events(Self.toolTurnEvents()) })
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        let loop = KernelLoop(runtime: makeRuntime(model: model, session: session),
                              config: makeConfig(maxFinishBlocks: 2),
                              systemPrompt: { "SYS" }, session: session, maxTurns: 6)
        loop.decisionJudge = judge
        _ = await loop.run("使用21天自我访谈技能每天向我提问")
        let prompts = model.userPrompts.joined(separator: "\n")
        XCTAssertTrue(prompts.contains("向用户提出"), prompts)
        XCTAssertFalse(prompts.contains("补齐缺失信息"), "交互式任务不应逼补搜")
    }

    /// C1：收尾打回后若撞上周期折叠点，延后本轮 CONSOLIDATE，避免 KV 重建三连击。
    func testC1FinishBlockDefersPeriodicConsolidation() async {
        let judge = StubJudge(informationSufficientResult: false)
        // 第 1 轮工具 → 打回 1/2；第 2 轮换目标工具 → 打回 2/2；
        // 第 3 轮 THINK 前 turn=2 命中 consolidateEvery=2，应被 C1 错峰延后。
        let model = MultiTurnModel(turns: [
            Self.toolTurnEvents(),
            [.init(kind: .done, toolCalls: [
                ToolCall(id: "t2", name: "web_search",
                         arguments: ["query": .string("另一来源")]),
            ])],
            Self.textAnswerTurn(),
        ])
        let session = Session(budget: ContextBudget(total: 60_000), rawTurns: 50)
        var config = makeConfig(maxFinishBlocks: 2)
        config.kernelConsolidateEvery = 2
        let runtime = KernelRuntime(
            stream: { _, _, _ in model.stream([]) },
            execute: { calls in calls.map { _ in .ok("新来源的工具结果") } },
            schemas: { [] },
            log: { model.kernelLogs.append($0) })
        let loop = KernelLoop(runtime: runtime, config: config,
                              systemPrompt: { "SYS" }, session: session, maxTurns: 8)
        loop.decisionJudge = judge
        _ = await loop.run("北京今天的天气怎么样")
        let logs = model.kernelLogs.joined(separator: "\n")
        XCTAssertTrue(logs.contains("CONSOLIDATE 与收尾打回错峰"), logs)
        XCTAssertFalse(logs.contains("CONSOLIDATE (每"), "打回后不应周期折叠")
    }
}

private extension KernelDecisionGateTests {
    /// 便捷构造事件数组（保持类型推断一致）。
    static func events(_ list: [LLMStreamEvent]) -> [LLMStreamEvent] { list }
}
