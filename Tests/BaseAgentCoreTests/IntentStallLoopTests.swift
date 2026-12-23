import XCTest
import Foundation
@testable import BaseAgentCore

/// 回归：2026-11-08「获取 cnn.com 今日新闻并总结」事故。
///
/// 小模型把 system 里的 `update_plan` 协议复述成「我需要先创建任务计划……
/// 现在开始执行第一步」，一次工具都不发；旧内核把这段元陈述当正常正文
/// 收下（reason=done、plan 仍空、不触发自动续跑），用户反复点「继续」
/// 只得到同样的自我复述，计划与第一步永远不推进。
final class IntentStallLoopTests: XCTestCase {

    private final class State: @unchecked Sendable {
        private let lock = NSLock()
        private var _calls = 0
        private var _prompts: [String] = []
        private var _executed: [String] = []
        var calls: Int { lock.lock(); defer { lock.unlock() }; return _calls }
        var prompts: [String] { lock.lock(); defer { lock.unlock() }; return _prompts }
        var executed: [String] { lock.lock(); defer { lock.unlock() }; return _executed }
        func nextCall(_ prompt: String) -> Int {
            lock.lock(); defer { lock.unlock() }
            _calls += 1
            _prompts.append(prompt)
            return _calls
        }
        func record(_ names: [String]) {
            lock.lock(); defer { lock.unlock() }
            _executed.append(contentsOf: names)
        }
    }

    /// 事故现场摘录：纯意图声明，没有任何工具调用、没有任何结果。
    private let metaStatement = """
    我需要先创建任务计划，将任务分解为 2~7 个可验证的步骤。
    目标：获取 cnn.com 今日新闻并总结
    步骤：
    1. 获取 cnn.com 今日新闻页面内容
    2. 阅读并理解页面内容
    3. 总结主要内容
    现在我开始执行第一步：获取 cnn.com 今日新闻页面内容。
    """

    private func schema(_ name: String) -> JSONValue {
        .object([
            "type": .string("function"),
            "function": .object([
                "name": .string(name),
                "description": .string("测试工具 \(name)"),
                "parameters": .object([:]),
            ]),
        ])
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

    private final class PlanCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var _plans: [Plan] = []
        func append(_ plan: Plan) { lock.lock(); _plans.append(plan); lock.unlock() }
        func snapshot() -> [Plan] { lock.lock(); defer { lock.unlock() }; return _plans }
    }

    private final class PlanRecordingCallbacks: AgentCallbacks {
        let plans: PlanCollector
        init(plans: PlanCollector) { self.plans = plans }
        func onPlanUpdated(_ plan: Plan?) {
            if let plan { plans.append(plan) }
        }
    }

    private func makeLoop(_ state: State,
                          reply: @escaping (Int) -> AsyncThrowingStream<LLMStreamEvent, Error>,
                          maxTurns: Int = 12,
                          dynamicContext: @escaping () -> String = { "" },
                          callbacks: AgentCallbacks? = nil) -> KernelLoop {
        let runtime = KernelRuntime(
            stream: { messages, _, _ in
                let prompt = messages.last(where: { $0.role == .user })?.content ?? ""
                return reply(state.nextCall(prompt))
            },
            execute: { calls in
                state.record(calls.map(\.name))
                return calls.map { _ in ToolResult.ok("CNN 今日要闻：示例标题一、示例标题二。") }
            },
            schemas: { ["update_plan", "web_scan", "shell_run"].map(self.schema) },
            log: { _ in }
        )
        return KernelLoop(runtime: runtime, config: AgentConfig(), callbacks: callbacks,
                          systemPrompt: { BASE_SYSTEM_PROMPT },
                          dynamicContext: dynamicContext, maxTurns: maxTurns)
    }

    /// 回归 2026-12-22 CNN 定时任务：实质结果已输出后，后续轮次模型只给
    /// 「任务已完成，我已经在对话中输出了…」的确认语 + <review>pass</review>，
    /// 内核不得把确认语当最终答复，必须保留实质新闻列表。
    func testOutcomeReviewDoesNotDeliverCompletionMetaStatement() async {
        let news = """
        1. US House approves bill | https://edition.cnn.com/2026/12/21/politics/chip-smuggling
        2. Nvidia CEO email | https://edition.cnn.com/2026/12/21/tech/nvidia-email
        """
        let meta = "任务已完成。我已经在对话中输出了前5条 CNN 新闻的标题和链接。"
        let state = State()
        let loop = makeLoop(state, reply: { index in
            switch index {
            case 1:
                let call = ToolCall(id: "scan", name: "web_scan",
                                    arguments: ["url": .string("https://www.cnn.com")])
                return self.callStream(call)
            case 2: return self.textStream(news)
            case 3: return self.textStream(meta)
            default: return self.textStream("<review>pass</review>")
            }
        }, maxTurns: 8)
        let result = await loop.run("抓取 https://www.cnn.com 的今日热点新闻，列出前5条标题和链接")
        XCTAssertTrue(result.text.contains("https://edition.cnn.com"),
            "最终答复应保留实质新闻列表，而非完成确认语：\(result.text)")
        XCTAssertFalse(KernelLoop.isCompletionMetaStatement(result.text),
            "最终答复不得是元陈述：\(result.text)")
    }

    /// 自动续跑跨段必须保留「成功调用重发 / 计划原样重建」的拦截签名。
    /// 旧实现每段 run() 都清空，第 2/3 段从零开始，模型得以把上段已成功
    /// 执行过的调用/计划原样重跑一遍——验收再次打回，白跑到额度耗尽。
    func testFailureSnapshotPreservesReplayGuardSigs() {
        let snapshot = FailureSnapshot(
            successSigs: ["call-web_scan-a", "call-web_scan-b"],
            goalSuccessSigs: ["web_scan::https://cnn.com", "rag_tools::search::news"],
            planCreateGoals: ["goal=获取新闻;steps=...": 2]
        )
        XCTAssertEqual(snapshot.successSigs, ["call-web_scan-a", "call-web_scan-b"])
        XCTAssertEqual(snapshot.goalSuccessSigs,
                       ["web_scan::https://cnn.com", "rag_tools::search::news"])
        XCTAssertEqual(snapshot.planCreateGoals["goal=获取新闻;steps=..."], 2)

        // 默认快照的拦截字段应为空，证明这是新增的、不污染既有构造点。
        let empty = FailureSnapshot()
        XCTAssertTrue(empty.successSigs.isEmpty)
        XCTAssertTrue(empty.goalSuccessSigs.isEmpty)
        XCTAssertTrue(empty.planCreateGoals.isEmpty)
    }

    /// 段末快照必须带上本段成功调用的目标签名，req 才能在续跑段拦截原样重发。
    func testFailureSnapshotExportsReplayGuardSigsAfterRun() async {
        let url = "https://cnn.com/replay-guard"
        let call = ToolCall(id: "scan", name: "web_scan",
                            arguments: ["url": .string(url)])
        let state = State()
        let loop = makeLoop(state, reply: { index in
            index == 1 ? self.callStream(call) : self.textStream("收尾")
        }, maxTurns: 4)
        _ = await loop.run("获取新闻", toolsEnabled: true)
        let snap = loop.failureSnapshot()
        XCTAssertTrue(snap.goalSuccessSigs.contains("web_scan::\(url)"),
            "成功调用的目标签名应进段末快照：\(snap.goalSuccessSigs)")
    }

    /// 2026-12-22 CNN 定时任务事故：模型在 outcome_review 输出「任务已完成。
    /// 我已经在对话中输出了前5条…」这类确认语，被记成 reviewCandidate 后
    /// <review>pass</review> 直接交付，真正的 5 条新闻却被 onContentReset 清掉。
    func testCompletionMetaStatementDetection() {
        let metas = [
            "任务已完成。我已经在对话中输出了前5条 CNN 新闻的标题和链接（2026-12-21的最新内容）。",
            "已经完成，结果已输出，无需重复。",
            "系统告诉我计划不够完整，我需要重写计划。",
            "任务已经完成。已输出。",
            "已完成抓取，结果见上文。",
            "已为您整理好，以上即为所需内容。",
        ]
        for text in metas {
            XCTAssertTrue(KernelLoop.isCompletionMetaStatement(text),
                "应判为完成确认语：\(text)")
        }
        let substantive = [
            "1. US House approves bill | https://edition.cnn.com/2026/12/21/politics/x",
            "CNN 今日头条：\n1. 第一条\n2. 第二条\n3. 第三条",
            "北京今日晴，气温 5 到 15 摄氏度，西北风三级。",
        ]
        for text in substantive {
            XCTAssertFalse(KernelLoop.isCompletionMetaStatement(text),
                "不应误判实质答复：\(text)")
        }
    }

    /// 回退历史实质正文不得跨用户请求串台：请求 2 只输出确认语且自身无实质
    /// 正文时，绝不能把请求 1 的结果当成请求 2 的答复交付。
    func testSubstantiveFallbackDoesNotLeakAcrossRequests() async {
        let firstResult = "CNN 今日新闻：\n1. 标题一 | https://edition.cnn.com/2026/12/21/a"
        let state = State()
        let loop = makeLoop(state, reply: { index in
            index == 1 ? self.textStream(firstResult)
                       : self.textStream("任务已完成。我已经在对话中输出了结果。")
        }, maxTurns: 4)
        _ = await loop.run("抓取 CNN 今日新闻")
        loop.beginUserRequest()
        let second = await loop.run("帮我写个脚本")
        XCTAssertFalse(second.text.contains("edition.cnn.com"),
            "第二个用户请求不得串台拿到第一个请求的新闻：\(second.text)")
    }

    // MARK: - 纯函数

    func testIntentOnlyDetection() {
        XCTAssertTrue(KernelLoop.looksLikeIntentOnly(metaStatement))
        XCTAssertTrue(KernelLoop.looksLikeIntentOnly(
            "用户要求获取新闻并总结，我需要：1. 用 update_plan 创建计划；"
            + "2. 紧接着发出第一步的实际工具调用。让我创建计划并立即开始执行。"))
        // 正常的结果性回复不能被误判
        XCTAssertFalse(KernelLoop.looksLikeIntentOnly(
            "KV cache 缓存注意力键值，避免每轮重复计算历史 token。"))
        XCTAssertFalse(KernelLoop.looksLikeIntentOnly(
            "CNN 今日要闻有三条：一、……；二、……；三、……。"))
        XCTAssertFalse(KernelLoop.looksLikeIntentOnly("2"))
        XCTAssertFalse(KernelLoop.looksLikeIntentOnly(""))
    }

    /// 2026-12-09「你都能干什么」事故：能力清单列举了工具名和动作词，
    /// 旧兜底规则把它判成意图空转，内核强制发工具调用，模型转而捡起旧
    /// CNN 便签重新执行了一遍任务。结构化清单是正常答复。
    private let capabilityAnswer = """
    我是一个自主智能体，可以完成多种任务：

    **知识检索与查询**
    - 使用 RAG 检索知识库中的文档内容
    - 使用 web_search 和 web_scan 获取实时信息
    - 搜索新闻、事件等实时信息

    **文件操作**
    - 读取、写入、修改本地文件
    - 批量处理文件任务

    **系统操作**
    - 执行 shell 命令和脚本
    - 管理定时任务

    **记忆与规划**
    - 管理长期记忆和短期工作笔记
    - 制定和执行多步骤任务计划
    """

    func testCapabilityListIsNotIntentOnly() {
        XCTAssertFalse(KernelLoop.looksLikeIntentOnly(capabilityAnswer),
            "能力清单不是只说不做：列举工具名 + 动作词不应触发空转门")
        // 原有短元陈述仍必须被识别，避免放宽后漏掉真实空转。
        XCTAssertTrue(KernelLoop.looksLikeIntentOnly("需要调用 long_memory 工具获取"))
    }

    func testCapabilityQuestionEndsWithoutForcedToolCall() async {
        let state = State()
        let loop = makeLoop(state) { _ in self.textStream(self.capabilityAnswer) }
        let result = await loop.run("你都能干什么", toolsEnabled: true)

        XCTAssertEqual(state.calls, 1, "能力问询已有实质答复，不应再强制工具调用")
        XCTAssertTrue(state.executed.isEmpty, "不应因误判空转而执行任何工具")
        XCTAssertTrue(result.text.contains("web_scan"))
        XCTAssertFalse(result.text.contains("没有发出任何工具调用"))
    }

    /// 2026-12-09 22:11「你都有什么工具」同样被判空转，强制调用 rag_tools
    /// 后从知识库召回「未来能源」这种与问题完全无关的文本切片。
    private let toolListAnswer = """
    我目前可用的工具包括：

    **检索类**
    - `rag_tools` - 知识库检索（支持语义/关键词/混合检索）
    - `web_search` - 实时网络搜索
    - `web_scan` - 网页正文抓取

    **执行类**
    - `code_run` - Python 脚本执行（支持导入、API 调用、文件操作）
    - `shell_run` - 系统命令执行（bash/sh/python 等）

    **任务管理类**
    - `update_plan` - 创建与管理多步骤任务计划
    - `schedule_task` - 定时/周期性任务调度
    - `update_working_checkpoint` - 保存工作笔记上下文

    **其他类**
    - `ask_user` - 用户交互与确认
    - `recall_history` - 历史对话检索
    - `start_long_term_update` - 长期记忆更新
    """

    func testToolListQuestionEndsWithoutForcedToolCall() async {
        XCTAssertFalse(KernelLoop.looksLikeIntentOnly(toolListAnswer),
            "工具清单是逐项说明，不是意图声明")
        let state = State()
        let loop = makeLoop(state) { _ in self.textStream(self.toolListAnswer) }
        let result = await loop.run("你都有什么工具", toolsEnabled: true)

        XCTAssertEqual(state.calls, 1, "工具清单问询不应触发空转门")
        XCTAssertTrue(state.executed.isEmpty, "不应强制调用 rag_tools 召回无关切片")
        XCTAssertTrue(result.text.contains("rag_tools"))
        XCTAssertFalse(result.text.contains("没有发出任何工具调用"))
    }

    // MARK: - 循环收敛

    /// 模型始终只输出元陈述：不得把元陈述当最终答复，必须有界收敛，
    /// 且提示必须跳过计划门、点名真实工具，不能继续要求「先建计划」。
    func testIntentOnlyRepliesNeverBecomeFinalAnswer() async {
        let state = State()
        let loop = makeLoop(state) { _ in self.textStream(self.metaStatement) }
        let result = await loop.run("获取 cnn.com 今日新闻并总结", toolsEnabled: true)

        XCTAssertEqual(state.calls, 3, "两次强制 + 一次收敛，不应无限循环")
        XCTAssertFalse(result.text.contains("创建任务计划"),
            "元陈述绝不能成为最终答复：\(result.text)")
        XCTAssertTrue(result.text.contains("没有发出任何工具调用"),
            "应给出明确的失败说明：\(result.text)")
        let prompts = state.prompts.dropFirst()
        XCTAssertEqual(prompts.count, 2)
        for prompt in prompts {
            XCTAssertTrue(prompt.contains("跳过 update_plan"), "提示必须去掉计划前置：\(prompt)")
            XCTAssertTrue(prompt.contains("web_scan"), "提示必须点名真实工具：\(prompt)")
            XCTAssertFalse(prompt.contains("计划建好之前不要先发实际工具调用"),
                "不能再注入自相矛盾的规划提示：\(prompt)")
        }
    }

    /// 模型第二次真的发出工具调用：规划前置门必须放行（不能再用「还没有
    /// 执行计划」把它拦回去），任务要能实际执行并基于结果收尾。
    func testToolCallAfterIntentStallBypassesPlanGate() async {
        let state = State()
        let call = ToolCall(id: "call-1", name: "web_scan",
                            arguments: ["url": .string("https://cnn.com")])
        let loop = makeLoop(state) { index in
            switch index {
            case 1: return self.textStream(self.metaStatement)
            case 2: return self.callStream(call)
            default: return self.textStream("CNN 今日要闻：示例标题一、示例标题二。")
            }
        }
        let result = await loop.run("获取 cnn.com 今日新闻并总结", toolsEnabled: true)

        XCTAssertEqual(state.executed, ["web_scan"],
            "真实工具调用必须被执行，不能被规划前置门拦截：\(state.executed)")
        XCTAssertTrue(result.text.contains("CNN 今日要闻"),
            "应基于工具结果收尾：\(result.text)")
        XCTAssertFalse(result.text.contains("创建任务计划"),
            "不得把元陈述当答复：\(result.text)")
    }

    /// 规划前置门已移除：模型第 1 轮就发出可用工具调用时，必须当轮执行，
    /// 不能再因为 plan 为空把调用丢弃、额外花一轮要求「先建计划」。
    func testFirstToolCallIsNeverDiscarded() async {
        let state = State()
        let call = ToolCall(id: "call-1", name: "web_scan",
                            arguments: ["url": .string("https://cnn.com")])
        let loop = makeLoop(state) { index in
            index == 1
                ? self.callStream(call)
                : self.textStream("CNN 今日要闻：示例标题一、示例标题二。")
        }
        let result = await loop.run(
            "请按步骤获取 cnn.com 今日新闻并总结", toolsEnabled: true)

        XCTAssertEqual(state.executed, ["web_scan"],
            "首个工具调用必须被真正执行：\(state.executed)")
        // 工具轮 + 收尾轮 + 核验轮（模型给出相同文本，被判「无实质改进」直接收下）。
        XCTAssertEqual(state.calls, 3,
            "不应有额外的『请先创建计划』重答轮，但允许核验反思轮：\(state.calls)")
        XCTAssertTrue(result.text.contains("CNN 今日要闻"),
            "应基于工具结果收尾：\(result.text)")
    }

    /// 成果核验反思：多步任务收尾时，模型输出 <review>pass</review> 表示通过，
    /// 内核收下上一轮候选答复，不再多耗轮次，pass 标记本身不成为答案。
    func testReviewReflectionAcceptsPass() async {
        let state = State()
        let call = ToolCall(id: "call-1", name: "web_scan",
                            arguments: ["url": .string("https://cnn.com")])
        let loop = makeLoop(state) { index in
            switch index {
            case 1: return self.callStream(call)
            case 2: return self.textStream("CNN 今日要闻：示例标题一、示例标题二。")
            default: return self.textStream("<review>pass</review>")
            }
        }
        let result = await loop.run("请按步骤获取 cnn.com 今日新闻并总结",
                                    toolsEnabled: true)
        XCTAssertEqual(state.calls, 3, "工具 + 收尾 + 一次核验通过：\(state.calls)")
        XCTAssertTrue(result.text.contains("CNN 今日要闻"),
            "应收下候选答复：\(result.text)")
        XCTAssertFalse(result.text.contains("pass"), "pass 标记本身不应成为答案")
    }

    /// 成果核验反思：模型不给 pass 时最多打回 2 次完善，第 2 次后收下当前答复。
    func testReviewReflectionMaxTwoRevisions() async {
        let state = State()
        let call = ToolCall(id: "call-1", name: "web_scan",
                            arguments: ["url": .string("https://cnn.com")])
        let loop = makeLoop(state) { index in
            switch index {
            case 1: return self.callStream(call)
            case 2: return self.textStream("初稿")
            case 3: return self.textStream("修订一")
            default: return self.textStream("修订二")
            }
        }
        let result = await loop.run("请按步骤获取 cnn.com 今日新闻并总结",
                                    toolsEnabled: true)
        XCTAssertEqual(state.calls, 4, "工具 + 初稿 + 2 次修订收尾：\(state.calls)")
        XCTAssertTrue(result.text.hasPrefix("修订二"),
            "达到上限后收下最后一轮：\(result.text)")
    }

    // MARK: - 结果性答复 / 上下文膨胀 / 跨段预算

    /// 长期记忆问询空转：模型连续只说「需要调用 long_memory 工具获取」却不发
    /// 调用时，内核应在意图空转耗尽后代发一次 long_memory(op="search")，
    /// 把真实记忆交给模型收尾，而不是直接返回失败说明。
    func testMemoryQuestionIntentStallFallsBackToLongMemorySearch() async {
        let state = State()
        let meta = "用户询问的是长期记忆内容，需要调用 long_memory 工具获取"
        let runtime = KernelRuntime(
            stream: { messages, _, _ in
                let prompt = messages.last(where: { $0.role == .user })?.content ?? ""
                _ = state.nextCall(prompt)
                return prompt.contains("内核已代你执行 long_memory")
                    ? self.textStream("你之前说过：项目使用 Swift。")
                    : self.textStream(meta)
            },
            execute: { calls in
                state.record(calls.map(\.name))
                return calls.map { _ in
                    ToolResult.ok("{\"hits\":[{\"text\":\"项目使用 Swift\"}]}")
                }
            },
            schemas: { ["update_plan", "long_memory", "web_scan"].map(self.schema) },
            log: { _ in }
        )
        let loop = KernelLoop(runtime: runtime, config: AgentConfig(), callbacks: nil,
                              systemPrompt: { BASE_SYSTEM_PROMPT }, maxTurns: 8)
        let result = await loop.run("你还记得我们项目用什么语言吗？", toolsEnabled: true)

        XCTAssertTrue(state.executed.contains("long_memory"),
            "意图空转耗尽后应代发长期记忆检索：\(state.executed)")
        XCTAssertTrue(result.text.contains("Swift"),
            "应基于真实记忆收尾，而不是返回失败说明：\(result.text)")
        XCTAssertFalse(result.text.contains("没有发出任何工具调用"),
            "兜底成功后不应再返回空转失败说明：\(result.text)")
    }

    /// 搜索类任务空转：模型连续只说「需要先建计划再搜索」却不发调用，
    /// 内核应在意图空转耗尽后代发一次 web_search，把真实搜索结果交给模型收尾。
    func testSearchQuestionIntentStallFallsBackToWebSearch() async {
        let state = State()
        let meta = "我需要先创建计划，然后搜索今天最新的 AI 新闻。"
        let runtime = KernelRuntime(
            stream: { messages, _, _ in
                let prompt = messages.last(where: { $0.role == .user })?.content ?? ""
                _ = state.nextCall(prompt)
                return prompt.contains("内核已代你执行 web_search")
                    ? self.textStream("AI 新闻：A、B。")
                    : self.textStream(meta)
            },
            execute: { calls in
                state.record(calls.map(\.name))
                return calls.map { _ in
                    ToolResult.ok("1. AI 新闻 A\n2. AI 新闻 B\nhttps://example.com/a")
                }
            },
            schemas: { ["update_plan", "web_search", "web_scan"].map(self.schema) },
            log: { _ in }
        )
        let loop = KernelLoop(runtime: runtime, config: AgentConfig(), callbacks: nil,
                              systemPrompt: { BASE_SYSTEM_PROMPT }, maxTurns: 8)
        let result = await loop.run("搜索今天最新的 AI 新闻", toolsEnabled: true)

        XCTAssertTrue(state.executed.contains("web_search"),
            "搜索类空转应代发 web_search：\(state.executed)")
        XCTAssertTrue(result.text.contains("AI 新闻"),
            "应基于真实搜索结果收尾：\(result.text)")
        XCTAssertFalse(result.text.contains("没有发出任何工具调用"),
            "兜底成功后不应返回空转失败说明：\(result.text)")
    }

    func testIntentOnlyDetectsMentionedToolWithoutCall() {
        XCTAssertTrue(KernelLoop.looksLikeIntentOnly("需要调用 long_memory 工具获取"),
            "点名工具 + 动作词应判为空转")
        XCTAssertTrue(KernelLoop.looksLikeIntentOnly("我将使用 skill_tools 查询技能"))
        XCTAssertTrue(KernelLoop.looksLikeIntentOnly("需要先 file_tools 读取文件"),
            "工具名 + 读取动作应判为空转")
        XCTAssertTrue(KernelLoop.looksLikeIntentOnly("我需要先查看文件内容"),
            "第一人称意图句 + 查看动作应判为空转")
        XCTAssertFalse(KernelLoop.looksLikeIntentOnly("我检查了一下结果，没有问题。"),
            "已完成的陈述不应判为空转")
        XCTAssertFalse(KernelLoop.looksLikeIntentOnly("这是一段正常的最终答复。"))
    }

    func testIntentExamplesForSkillAndLocalFile() {
        XCTAssertTrue(KernelLoop.looksLikeSkillQuestion("有没有处理 PDF 的技能"))
        XCTAssertTrue(KernelLoop.looksLikeSkillQuestion("skill 里有什么"))
        XCTAssertEqual(KernelLoop.firstLocalPath(in: "读一下 /tmp/a.md"), "/tmp/a.md")
        XCTAssertEqual(KernelLoop.firstLocalPath(in: "打开 report.xlsx"), "report.xlsx")
        XCTAssertNil(KernelLoop.firstLocalPath(in: "访问 https://a.com/x.md"))
        XCTAssertEqual(KernelLoop.jsonExampleString("a\"b\\c"), "a\\\"b\\\\c")
    }

    func testLooksLikeResult() {
        XCTAssertTrue(KernelLoop.looksLikeResult(
            "已完成：CNN 今日要闻共 3 条，分别是 A、B、C。"))
        XCTAssertTrue(KernelLoop.looksLikeResult(
            "1. 检查 CPU；2. 检查磁盘。结论是 I/O 瓶颈。"))
        XCTAssertFalse(KernelLoop.looksLikeResult(metaStatement))
        XCTAssertFalse(KernelLoop.looksLikeResult("请问要继续吗？"))
        XCTAssertFalse(KernelLoop.looksLikeResult(""))
    }

    /// 没执行任何工具就给「已完成」：不得被当最终答复直接放行（v1.2.27 的
    /// looksLikeResult 豁免导致用户实测「根本没执行就判定结束」），但也不得
    /// 无限重答——反思门 3 次后有界放行。
    func testUnverifiedAnswerIsNotAcceptedWithoutWork() async {
        let state = State()
        let answer = "已完成：CNN 今日要闻共 3 条，分别是 A、B、C。"
        let loop = makeLoop(state) { _ in self.textStream(answer) }
        let result = await loop.run(
            "请按步骤获取 cnn.com 今日新闻并总结", toolsEnabled: true)
        XCTAssertEqual(state.calls, 4,
            "3 次推进提醒 + 1 次有界放行：\(state.calls)")
        XCTAssertEqual(result.text, answer)
        XCTAssertGreaterThanOrEqual(state.executed.count, 0)
    }

    /// 计划面板保障：模型连续多轮不建计划时，内核先给带正确示例的纠正
    /// 提示（计划面板保持为空），纠正预算耗尽后才代建最小计划；代建不
    /// 拦截工具执行，收尾后计划自动标完成。
    func testKernelAutoCreatesPlanForMultistepTask() async {
        let state = State()
        let plans = PlanCollector()
        let callbacks = PlanRecordingCallbacks(plans: plans)
        let loop = makeLoop(state,
                            reply: { index in
                                if index <= 3 {
                                    let call = ToolCall(
                                        id: "c\(index)", name: "web_scan",
                                        arguments: ["url": .string("https://cnn.com/\(index)")])
                                    return self.callStream(call)
                                }
                                return self.textStream("已完成：CNN 今日要闻共 3 条。")
                            },
                            callbacks: callbacks)
        let result = await loop.run(
            "请按步骤获取 cnn.com 今日新闻并总结", toolsEnabled: true)

        XCTAssertEqual(state.executed, ["web_scan", "web_scan", "web_scan"],
            "代建计划不得拦截工具执行：\(state.executed)")
        let prompts = state.prompts
        XCTAssertTrue(prompts.dropFirst().contains { $0.contains("剩余纠正机会") },
            "代建前应先给纠正提示：\(prompts)")
        XCTAssertGreaterThanOrEqual(plans.snapshot().count, 1,
            "纠正预算耗尽后计划面板应收到代建计划：\(plans.snapshot().count)")
        let created = plans.snapshot().first
        XCTAssertTrue(created?.goal.hasPrefix("请按步骤获取") == true,
            "goal 应来自用户输入：\(created?.goal ?? "?")")
        XCTAssertEqual(created?.steps.count, 2)
        XCTAssertEqual(created?.steps[0].status, "doing")
        if let final = plans.snapshot().last {
            XCTAssertTrue(final.steps.allSatisfy { $0.status == "done" },
                "收尾后计划应自动标完成：\(final.steps)")
        }
        XCTAssertEqual(result.reason, .done)
        XCTAssertTrue(result.text.contains("已完成"),
            "应基于工具结果收尾：\(result.text)")
    }

    /// 多步任务模型空转（只描述计划、零工具调用）时，意图空转分支在强制
    /// 「直接调工具」之外，还会补建最小计划，保证计划面板不一直为空——
    /// 这正是「反复描述计划却像什么都没做就失败」的根因修复点。
    func testIntentStallStillCreatesPlanPanel() async {
        let state = State()
        let collector = PlanCollector()
        let callbacks = PlanRecordingCallbacks(plans: collector)
        // 纯文本空转：模型反复声称要建立计划，但不发任何工具调用。
        let loop = makeLoop(state,
                            reply: { _ in self.textStream("建立计划：2 步获取并总结") },
                            maxTurns: 6, callbacks: callbacks)
        _ = await loop.run("获取 cnn.com 今日新闻并总结", toolsEnabled: true)
        let plans = collector.snapshot()
        XCTAssertFalse(plans.isEmpty,
            "空转场景内核应补建计划面板，不该一直为空")
        XCTAssertEqual(plans.last?.steps.first?.status, "doing")
    }

    /// resume（自动续跑）段也必须保留意图空转检测。
    func testResumeSegmentStillRejectsIntentOnlyReply() async {
        let state = State()
        let loop = makeLoop(state,
                            reply: { _ in self.textStream(self.metaStatement) },
                            maxTurns: 8)
        _ = await loop.run("请按步骤获取 cnn.com 今日新闻并总结", toolsEnabled: true)
        loop.seedFailures(loop.failureSnapshot())
        let resumed = await loop.run("[System] 继续执行。", resume: true,
                                     emitFinished: false, toolsEnabled: true)
        XCTAssertFalse(resumed.text.contains("创建任务计划"),
            "续跑段不得把元陈述当最终答复：\(resumed.text)")
    }

    /// 轮次耗尽时应把已取得的工具结果交付给用户，而不是只给模板句。
    /// 每轮发不同 URL，避免触发「相同调用重复终止」的提前退出，确保走 maxTurns。
    func testMaxTurnsReturnsToolHighlights() async {
        let state = State()
        let loop = makeLoop(state, reply: { index in
            let call = ToolCall(id: "call-\(index)", name: "web_scan",
                                arguments: ["url": .string("https://cnn.com/\(index)")])
            return self.callStream(call)
        }, maxTurns: 4)
        let result = await loop.run("请按步骤获取 cnn.com 今日新闻并总结",
                                    toolsEnabled: true)
        XCTAssertEqual(result.reason, .maxTurns)
        XCTAssertTrue(result.text.contains("已取得的进展"),
            "应汇总已执行工具的结果：\(result.text)")
        XCTAssertGreaterThanOrEqual(state.executed.count, 1)
    }

    /// 同一 goal 反复 create→patch→clear→create 是空转：第 2 次 create 必须被
    /// 拦截，逼模型在现有计划上推进或直接作答（实测 2026-12-18 日志循环 4 次）。
    func testSameGoalPlanCreateIsBlocked() async {
        let state = State()
        let planCreate = ToolCall(id: "plan-create", name: "update_plan",
                                  arguments: [
                                    "op": .string("create"),
                                    "goal": .string("列出《病毒星球》的所有章节标题"),
                                    "steps": .array([.object([
                                        "title": .string("获取目录树"),
                                        "status": .string("done")])]),
                                  ])
        let loop = makeLoop(state, reply: { _ in self.callStream(planCreate) },
                            maxTurns: 6)
        _ = await loop.run("列出病毒星球章节", toolsEnabled: true)

        let turns = loop.session.turns
        let createResults = turns.compactMap { turn -> ToolResultRecord? in
            turn.toolResults.first { $0.name == "update_plan" }
        }
        XCTAssertGreaterThanOrEqual(createResults.count, 2, "应有至少两次 create 调用")
        let second = createResults[1]
        XCTAssertTrue(second.content.hasPrefix("ERROR:"),
                      "同一 goal 第 2 次 create 应被拦截：\(second.content)")
        XCTAssertTrue(second.content.contains("原样创建过"),
                      "应提示计划已原样创建过：\(second.content)")
    }

    /// 计划被判不完整后按评审建议修订步骤再 create：goal 相同但 steps 不同，
    /// 属于合理重建，不能被「重复建计划」护栏误拦。
    func testRevisedPlanCreateIsNotBlocked() async {
        let state = State()
        let first = ToolCall(id: "plan-1", name: "update_plan",
                             arguments: [
                                "op": .string("create"),
                                "goal": .string("列出《病毒星球》的所有章节标题"),
                                "steps": .array([.object([
                                    "title": .string("获取目录树"),
                                    "status": .string("done")])]),
                             ])
        let revised = ToolCall(id: "plan-2", name: "update_plan",
                               arguments: [
                                "op": .string("create"),
                                "goal": .string("列出《病毒星球》的所有章节标题"),
                                "steps": .array([
                                    .object(["title": .string("获取目录树"),
                                             "status": .string("done")]),
                                    .object(["title": .string("核对章节数量"),
                                             "status": .string("pending")]),
                                ]),
                               ])
        let loop = makeLoop(state, reply: { index in
            index == 1 ? self.callStream(first) : self.callStream(revised)
        }, maxTurns: 6)
        _ = await loop.run("列出病毒星球章节", toolsEnabled: true)

        let createResults = loop.session.turns.compactMap { turn -> ToolResultRecord? in
            turn.toolResults.first { $0.name == "update_plan" }
        }
        XCTAssertGreaterThanOrEqual(createResults.count, 2, "应有两次 create 调用")
        XCTAssertFalse(createResults[1].content.hasPrefix("ERROR:"),
                       "修订了步骤的重建不应被拦截：\(createResults[1].content)")
    }

    /// 动态上下文一次请求只注入首个 THINK 轮：旧实现每个工具循环轮都把
    /// 同一份 ~7.5k 字符重复写进历史，快速吃满 raw 窗口触发提前折叠。
    /// 已注入的轮原样保留（KV 对齐），因此断言的是「每轮当前 user 消息」。
    func testDynamicContextInjectedOncePerRequest() async {
        let state = State()
        let dynamic = "# Knowledge base\nIndexed locally: demo-docs."
        let call = ToolCall(id: "call-1", name: "web_scan",
                            arguments: ["url": .string("https://cnn.com")])
        let loop = makeLoop(state,
                            reply: { _ in self.callStream(call) },
                            maxTurns: 5,
                            dynamicContext: { dynamic })
        _ = await loop.run("请按步骤获取 cnn.com 今日新闻并总结", toolsEnabled: true)
        let injected = state.prompts.filter { $0.contains(dynamic) }
        XCTAssertEqual(injected.count, 1,
            "动态上下文一次请求只注入首轮，出现 \(injected.count) 次")
        XCTAssertGreaterThanOrEqual(state.calls, 3,
            "需要多轮工具循环才能验证只注入一次：\(state.calls)")
    }

    // MARK: - 空正文（思考无正文）修复

    private func reasoningOnlyStream() -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(LLMStreamEvent(kind: .reasoning,
                                              content: "正在分析页面内容，稍后给出总结。"))
            continuation.yield(LLMStreamEvent(kind: .done, rawContent: ""))
            continuation.finish()
        }
    }

    /// 2026-11-08 cnn.com 事故：thinking 模式下模型长思考耗尽预算/未闭合
    /// </think>，正文为空被判 retry，3 次同样失败后空手退出。修复后第 2 次
    /// 起必须请求级关闭 thinking，耗尽后交付失败说明与已有进展。
    func testEmptyReplyRetriesWithoutThinkingThenExplains() async {
        let state = State()
        var optionsSeen: [LLMRequestOptions] = []
        let runtime = KernelRuntime(
            stream: { messages, _, _ in
                _ = state.nextCall(messages.last(where: { $0.role == .user })?.content ?? "")
                return self.reasoningOnlyStream()
            },
            streamWithOptions: { messages, _, _, options in
                _ = state.nextCall(messages.last(where: { $0.role == .user })?.content ?? "")
                optionsSeen.append(options)
                return self.reasoningOnlyStream()
            },
            execute: { calls in
                state.record(calls.map(\.name))
                return calls.map { _ in ToolResult.ok("CNN 今日要闻：A、B、C。") }
            },
            schemas: { ["update_plan", "web_scan"].map(self.schema) },
            log: { _ in }
        )
        let loop = KernelLoop(runtime: runtime, config: AgentConfig(), callbacks: nil,
                              systemPrompt: { BASE_SYSTEM_PROMPT }, maxTurns: 8)
        let result = await loop.run("请按步骤获取 cnn.com 今日新闻并总结",
                                    toolsEnabled: true)

        XCTAssertEqual(state.calls, 4,
            "3 次重试 + 1 次收尾，共 4 次调用：\(state.calls)")
        XCTAssertEqual(optionsSeen.count, 3,
            "默认首调用走 3 参通道，仅 3 次重试走 options 通道：\(optionsSeen.count)")
        XCTAssertTrue(optionsSeen.allSatisfy { $0.enableThinking == false },
            "空正文后必须请求级关闭 thinking")
        XCTAssertFalse(result.text.contains("正在分析页面内容"),
            "思考内容不得成为最终答复：\(result.text)")
        XCTAssertTrue(result.text.contains("未输出可见正文"),
            "应给出明确的失败说明：\(result.text)")
        XCTAssertTrue(result.text.contains("建议：换用"),
            "失败说明应包含可执行的下一步建议：\(result.text)")
    }

    /// 关闭 thinking 后模型给出正文：应当轮收下，任务不中断。
    func testRetryWithoutThinkingRecovers() async {
        let state = State()
        var optionsSeen: [LLMRequestOptions] = []
        let runtime = KernelRuntime(
            stream: { _, _, _ in self.reasoningOnlyStream() },
            streamWithOptions: { messages, _, _, options in
                let index = state.nextCall(messages.last(where: { $0.role == .user })?.content ?? "")
                optionsSeen.append(options)
                return index == 1
                    ? self.reasoningOnlyStream()
                    : self.textStream("已完成：CNN 今日要闻共 3 条。")
            },
            execute: { calls in
                state.record(calls.map(\.name))
                return calls.map { _ in ToolResult.ok("done") }
            },
            schemas: { ["update_plan", "web_scan"].map(self.schema) },
            log: { _ in }
        )
        let loop = KernelLoop(runtime: runtime, config: AgentConfig(), callbacks: nil,
                              systemPrompt: { BASE_SYSTEM_PROMPT }, maxTurns: 8)
        // 单步输入：专注验证 options 通道，避开多步任务的计划推进门。
        let result = await loop.run("总结一下这个话题", toolsEnabled: true)

        XCTAssertEqual(state.calls, 2, "降 thinking 后应一次成功：\(state.calls)")
        XCTAssertEqual(optionsSeen.dropFirst().first?.enableThinking, false)
        XCTAssertTrue(result.text.contains("已完成"),
            "应基于重试成功收尾：\(result.text)")
    }
}
