import XCTest
import PDFKit
import CoreText
import AppKit
@testable import BaseAgentCore

private final class ScriptedAskLLM: LLMService, @unchecked Sendable {
    let identifier = "scripted-ask"
    private let lock = NSLock()
    private var call = 0

    func chatStream(messages: [ChatMessage], tools: [JSONValue],
                    temperature: Double) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        lock.lock(); let index = call; call += 1; lock.unlock()
        return AsyncThrowingStream { continuation in
            if index == 0 {
                continuation.yield(LLMStreamEvent(
                    kind: .done,
                    toolCalls: [ToolCall(id: "ask_1", name: "ask_user",
                                         arguments: ["prompt": .string("which value?")],
                                         rawArguments: "{\"prompt\":\"which value?\"}")]))
            } else {
                continuation.yield(LLMStreamEvent(kind: .content, content: "finished"))
                continuation.yield(LLMStreamEvent(kind: .done))
            }
            continuation.finish()
        }
    }
}

private final class AnswerCallbacks: AgentCallbacks {
    func askUser(_ prompt: String) -> String? { "42" }
}

final class RegressionTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("base-agent-reg-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    func testL3FoldDeduplicatesByBodyIgnoringTurnPrefix() {
        let lines = (1...4).map { "[T\($0)] 重复的摘要" }
        let folded = l3Fold(lines, maxLines: 40, dedupeWindow: 10)
        XCTAssertTrue(folded.contains("4 turns"), folded)
        XCTAssertEqual(folded.components(separatedBy: "\n").count, 1)
    }

    func testOutlineSkipsFencedCodeAndSentence() {
        let text = """
        # 真标题

        ```swift
        # 不是标题
        1. 也不是标题
        ```

        第二章介绍方法。这里继续正文。
        """
        let nodes = DocumentOutline.extract(text)
        XCTAssertEqual(nodes.map(\.title), ["真标题"])
    }

    func testCheckpointSynchronizesSession() async throws {
        var config = AgentConfig()
        config.workspace = directory.path
        let session = Session(budget: ContextBudget(total: 30_000))
        let registry = ToolRegistry(config: config)
        registry.session = session
        let tool = UpdateWorkingCheckpointTool(config: config, callbacks: nil, registry: registry)

        let result = try await tool.run(["key_info": .string("port=8080"), "persist": .bool(true)])
        XCTAssertTrue(result.success)
        XCTAssertEqual(session.getKeyInfo(), "port=8080")
        XCTAssertEqual(CheckpointStore.readPersisted(config), "port=8080")

        _ = try await tool.run(["key_info": .string(""), "persist": .bool(false)])
        XCTAssertTrue(session.getKeyInfo().isEmpty)
        XCTAssertTrue(CheckpointStore.readPersisted(config).isEmpty)
    }

    /// 2026-12-09「你都能干什么」事故：能力问询被上一任务残留的持久化便签
    /// 带偏，重新执行 CNN 摘要任务。简单请求不应写跨会话便签；明确续接则放行。
    func testSimpleRequestDoesNotPersistCheckpoint() async throws {
        var config = AgentConfig()
        config.workspace = directory.path
        let session = Session(budget: ContextBudget(total: 30_000))
        let registry = ToolRegistry(config: config)
        registry.session = session
        registry.setCurrentUserText("你都能干什么")
        let tool = UpdateWorkingCheckpointTool(config: config, callbacks: nil, registry: registry)

        let result = try await tool.run([
            "key_info": .string("CNN 新闻替换策略"), "persist": .bool(true),
        ])
        XCTAssertTrue(result.success)
        XCTAssertEqual(session.getKeyInfo(), "CNN 新闻替换策略")
        XCTAssertTrue(CheckpointStore.readPersisted(config).isEmpty,
            "能力问询不应把旧任务便签落盘")
        XCTAssertTrue(result.output.contains("persist skipped"))

        registry.setCurrentUserText("继续昨天的 CNN 任务")
        let continued = try await tool.run([
            "key_info": .string("继续用 12 条摘要"), "persist": .bool(true),
        ])
        XCTAssertTrue(continued.success)
        XCTAssertEqual(CheckpointStore.readPersisted(config), "继续用 12 条摘要")
    }

    func testPersistentStateGateAllowsOnlyTaskOrContinuationRequests() {
        XCTAssertFalse(CheckpointStore.allowsPersistentState(for: "你都能干什么"))
        XCTAssertFalse(CheckpointStore.allowsPersistentState(for: "你好"))
        XCTAssertTrue(CheckpointStore.allowsPersistentState(for: "继续昨天的 CNN 任务"))
        XCTAssertTrue(CheckpointStore.allowsPersistentState(for: "获取 cnn.com 今日新闻并总结"))
        XCTAssertTrue(CheckpointStore.allowsPersistentState(for: ""))
    }

    func testSimpleRequestSuppressesOldTaskContextWithoutClearingIt() {
        let session = Session(budget: ContextBudget(total: 30_000))
        session.setKeyInfo("CNN 新闻替换策略")
        session.setPlan(Plan(goal: "旧 CNN 任务", steps: [
            PlanStep(id: "1", title: "展示新闻摘要", status: "doing"),
        ]))
        session.working["__plan_boundary__"] = .string("旧任务边界提示")
        XCTAssertTrue(session.anchorPrompt().contains("CNN 新闻替换策略"))

        session.suppressTaskContextForCurrentRequest = true
        let anchor = session.anchorPrompt()
        XCTAssertFalse(anchor.contains("CNN 新闻替换策略"), "能力问询不应看到旧便签")
        XCTAssertFalse(anchor.contains("### [PLAN]"), "能力问询不应看到旧计划")
        XCTAssertFalse(anchor.contains("旧任务边界提示"), "能力问询不应看到旧任务边界")

        session.suppressTaskContextForCurrentRequest = false
        XCTAssertTrue(session.anchorPrompt().contains("CNN 新闻替换策略"),
            "状态不应被清空，续接请求仍能看到旧便签")
    }

    // MARK: - 任务锚点与折叠摘要保目标（2026-12-15 串台修复）

    /// 后续 THINK 轮（requestTurn > 1）必须重注「当前任务锚点」：用户问题所在轮
    /// 被折叠后，模型只剩一行摘要，实测问 A 书却检索上一任务的书名。
    func testAnchorPromptInjectsTaskAnchorOnLaterRounds() {
        let session = Session(budget: ContextBudget(total: 30_000))
        session.currentRequestInput = "不如去死这本书主要讲什么"

        let first = session.anchorPrompt(extra: "不如去死这本书主要讲什么", requestTurn: 1)
        XCTAssertFalse(first.contains("[当前任务]"),
            "首轮 extra 已含问题原文，不应重复注入锚点")

        let later = session.anchorPrompt(extra: "\n", requestTurn: 3)
        XCTAssertTrue(later.contains("[当前任务] 用户问题：不如去死这本书主要讲什么"), later)
        XCTAssertTrue(later.contains("不要沿用"), later)
    }

    /// 寒暄抑制态不应注入任务锚点（与 key_info / 计划同规则）。
    func testAnchorPromptTaskAnchorSuppressedForTrivialRequests() {
        let session = Session(budget: ContextBudget(total: 30_000))
        session.currentRequestInput = "不如去死这本书主要讲什么"
        session.suppressTaskContextForCurrentRequest = true
        let anchor = session.anchorPrompt(extra: "\n", requestTurn: 2)
        XCTAssertFalse(anchor.contains("[当前任务]"), anchor)
    }

    /// 折叠摘要行必须保留用户问题原文：digestLine 过去只有「工具名/回答前 40 字」，
    /// 用户问题被折叠后就彻底消失。
    func testDigestLinePreservesUserQuestion() {
        // 带工具调用、无 summary 的轮（status 直答轮的典型形态）。
        let toolTurn = TurnRecord(index: 2, prompt: "你知识库里有什么\n\n### [WORKING MEMORY]\n")
        toolTurn.toolCalls = [ToolCall(id: "c1", name: "rag_tools",
                                       arguments: ["op": .string("status")])]
        let line = toolTurn.digestLine()
        XCTAssertTrue(line.contains("问：你知识库里有什么"), line)
        XCTAssertTrue(line.contains("调用 rag_tools"), line)

        // 纯提问轮（未发出任何工具就被折叠）。
        let askTurn = TurnRecord(index: 3, prompt: "不如去死这本书主要讲什么")
        XCTAssertTrue(askTurn.digestLine().contains("问：不如去死这本书主要讲什么"))

        // 有 summary 的轮仍以 summary 为主，问题作为后缀补充。
        let summarized = TurnRecord(index: 4, prompt: "柏林谈话录主要讲些什么")
        summarized.summary = "完成检索"
        XCTAssertTrue(summarized.digestLine().hasPrefix("[T4] 完成检索"))
        XCTAssertTrue(summarized.digestLine().contains("问：柏林谈话录主要讲些什么"))

        // 注入行（WORKING MEMORY / [System] / 续跑哨兵）不应被当成问题。
        let injected = TurnRecord(index: 5, prompt: "\n### [WORKING MEMORY]\nCurrent turn: 9")
        XCTAssertFalse(injected.digestLine().contains("问："), injected.digestLine())
    }

    /// spill 尾注附省略段头部预览：大纲类结果的关键结构常在省略段开头，
    /// 预览可让模型免于反复绕圈读 spill 文件（实测浪费约 10 轮）。
    func testSpillNoteIncludesOmittedPreview() throws {
        let workspace = directory.path
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let head = String(repeating: "A", count: 200)
        let omitted = "第一章、柏林谈自由\n第二章、民族主义\n"
        let tail = String(repeating: "B", count: 300)
        let raw = head + omitted + String(repeating: "正文。", count: 2_000) + tail
        let trimmed = head + "…[省略]…" + tail
        let note = ToolOutputSpill.noteIfTruncated(name: "rag_tools", raw: raw,
                                                   trimmed: trimmed, workspace: workspace)
        let unwrapped = try XCTUnwrap(note)
        XCTAssertTrue(unwrapped.contains("省略段开头预览"), unwrapped)
        XCTAssertTrue(unwrapped.contains("第一章、柏林谈自由"), unwrapped)
        XCTAssertTrue(unwrapped.contains("不要用 shell/code 绕路"), unwrapped)
    }

    func testOmittedPreviewIsSingleLineAndBounded() {
        let omitted = String(repeating: "细节内容\n", count: 200)
        let raw = String(repeating: "H", count: 100) + omitted
        let preview = ToolOutputSpill.omittedPreview(raw: raw, trimmed: String(repeating: "H", count: 100))
        XCTAssertLessThanOrEqual(preview.count, 402)
        XCTAssertFalse(preview.contains("\n"))
    }


    /// 超长便签不再直接截断：先走注入的压缩器（LLM 压缩）；压缩器不可用
    /// 或输出仍超长时，保头保尾并显式标注中间省略，总长仍受 maxKeyInfo 约束。
    func testCheckpointOverlongCompressesInsteadOfTruncating() async throws {
        var config = AgentConfig()
        config.workspace = directory.path
        let session = Session(budget: ContextBudget(total: 30_000))
        let registry = ToolRegistry(config: config)
        registry.session = session
        let long = String(repeating: "A", count: 3_000) + "B"
            + String(repeating: "C", count: 2_000)

        // 压缩器正常：直接采用压缩结果，不丢任何内容。
        let compressed = UpdateWorkingCheckpointTool(
            config: config, callbacks: nil, registry: registry,
            compressor: { _ in "compressed-summary" })
        let result = try await compressed.run(["key_info": .string(long)])
        XCTAssertTrue(result.success)
        XCTAssertEqual(session.getKeyInfo(), "compressed-summary")

        // 压缩器不可用（nil）：保头保尾，中间显式省略。
        let fallback = UpdateWorkingCheckpointTool(config: config, callbacks: nil, registry: registry)
        let result2 = try await fallback.run(["key_info": .string(long)])
        XCTAssertTrue(result2.success)
        let stored = session.getKeyInfo()
        XCTAssertLessThanOrEqual(stored.count, CheckpointStore.maxKeyInfo)
        XCTAssertTrue(stored.hasPrefix(String(repeating: "A", count: 100)))
        XCTAssertTrue(stored.contains("[…中间已省略]"))
        XCTAssertTrue(stored.hasSuffix("CCC"))

        // 压缩器输出仍超长：同样退回保头保尾。
        let badCompressor = UpdateWorkingCheckpointTool(
            config: config, callbacks: nil, registry: registry,
            compressor: { _ in String(repeating: "X", count: 5_000) })
        let result3 = try await badCompressor.run(["key_info": .string(long)])
        XCTAssertTrue(result3.success)
        XCTAssertLessThanOrEqual(session.getKeyInfo().count, CheckpointStore.maxKeyInfo)
    }

    func testAskUserAnswerIsInjectedAndRunContinues() async {
        var config = AgentConfig()
        config.workspace = directory.path
        config.llmProvider = "api"
        config.maxIterations = 3
        let agent = Agent(llm: ScriptedAskLLM(), config: config, callbacks: AnswerCallbacks())
        let answer = await agent.run("need value")
        XCTAssertTrue(answer.hasPrefix("finished"), "实际答复：\(answer)")
        agent.close()
    }

    func testCodeRunBlocksWritesOutsideWorkspace() async throws {
        var config = AgentConfig()
        config.workspace = directory.path
        let tool = CodeRunTool(config: config, callbacks: NoopCallbacks())
        let outside = directory.deletingLastPathComponent()
            .appendingPathComponent("outside-\(UUID().uuidString).txt").path
        let escaped = outside.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        let code = "open(\"\(escaped)\", \"w\").write(\"bad\")"
        let result = try await tool.run(["code": .string(code), "timeout": .double(20)])
        XCTAssertFalse(result.success)
        XCTAssertFalse(FileManager.default.fileExists(atPath: outside))
    }

    func testCodeRunAllowsWorkspaceWriteAndSubprocess() async throws {
        var config = AgentConfig()
        config.workspace = directory.path
        let tool = CodeRunTool(config: config, callbacks: NoopCallbacks())
        let code = """
        import subprocess
        open("inside.txt", "w").write("ok")
        print(subprocess.run(["echo", "child-ok"], capture_output=True, text=True).stdout.strip())
        """
        let result = try await tool.run(["code": .string(code), "timeout": .double(20)])
        XCTAssertTrue(result.success, result.error)
        XCTAssertTrue(result.output.contains("child-ok"))
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: directory.appendingPathComponent("inside.txt").path))
    }

    func testSessionDigestOverflowKeepsRealLinesAndMarker() {
        let session = Session(budget: ContextBudget(total: 4_000),
                              rawTurns: 1, maxDigestLines: 5)
        for index in 1...7 {
            session.appendDigest("line-\(index)")
        }
        XCTAssertLessThanOrEqual(session.extraDigest.count, 5)
        XCTAssertTrue(session.extraDigest.first?.contains("已折叠省略") == true,
                      session.extraDigest.first ?? "")
        // 前 3 条被省略，4~7 必须完整保留；不能因为写入标记再多丢一条。
        XCTAssertEqual(Array(session.extraDigest.suffix(4)),
                       ["line-4", "line-5", "line-6", "line-7"])
    }

    func testDocumentCleanerPreservesCodeFenceCJKAndBodyNumbers() {
        let input = """
        <!-- page 1 -->
        标题
        第一行
        第二行
        2024
        第三行
        第四行
        第五行

        ```swift
        let value = 1
        print("这是一个示例")
        ```

        <!-- page 2 -->
        """
        let cleaned = DocumentCleaner.clean(input)
        XCTAssertTrue(cleaned.contains("```swift"), cleaned)
        XCTAssertTrue(cleaned.contains("let value = 1"), cleaned)
        XCTAssertFalse(cleaned.contains("CODE0"), cleaned)
        XCTAssertTrue(cleaned.contains("第一行第二行"), cleaned)
        XCTAssertTrue(cleaned.contains("2024"), "正文中的年份不应被当作页码删除")
    }

    func testSkillIndexFallsBackToSkillMarkdownEntry() throws {
        let skillsDirectory = directory.appendingPathComponent("skills")
        let skillDirectory = skillsDirectory.appendingPathComponent("demo")
        try FileManager.default.createDirectory(at: skillDirectory, withIntermediateDirectories: true)
        try """
        {"name":"demo","description":"demo skill","entry":"prompt.md"}
        """.write(to: skillDirectory.appendingPathComponent("skill.json"),
                  atomically: true, encoding: .utf8)
        try "# Demo\nbody".write(to: skillDirectory.appendingPathComponent("SKILL.md"),
                                 atomically: true, encoding: .utf8)

        let index = SkillIndex(skillsDirectory: skillsDirectory.path)
        _ = index.scan(force: true)
        let entries = index.listAll()
        XCTAssertEqual(entries.count, 1)
        XCTAssertEqual(entries.first?.entry, "SKILL.md")
        XCTAssertTrue(index.readSkillContent(path: "demo")?.contains("body") == true)
    }

    func testVectorStoreRebuildsEmptyStoreForLateDiscoveredDimension() throws {
        let store = try VectorStore(dbPath: directory.appendingPathComponent("late.sqlite").path,
                                    dimension: 768)
        let chunks = [Chunk(text: "hello world", source: "a.md", chunkIndex: 0)]
        XCTAssertEqual(try store.add(chunks: chunks, vectors: [[1, 0, 0]]), 1)
        XCTAssertEqual(store.dimension, 3)
        XCTAssertTrue(store.didResetForDimensionChange)
        let hits = try store.search(vector: [1, 0, 0], topK: 1)
        XCTAssertEqual(hits.first?.text, "hello world")
    }

    func testOvisUsesTextLayerWithoutCallingVLM() throws {
        let url = directory.appendingPathComponent("text.pdf")
        var mediaBox = CGRect(x: 0, y: 0, width: 612, height: 792)
        guard let consumer = CGDataConsumer(url: url as CFURL),
              let context = CGContext(consumer: consumer, mediaBox: &mediaBox, nil) else {
            return XCTFail("cannot create pdf context")
        }
        context.beginPDFPage(nil)
        let text = String(repeating: "Digital text layer paragraph. ", count: 10)
        let attributed = NSAttributedString(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: 20),
        ])
        let framesetter = CTFramesetterCreateWithAttributedString(attributed)
        let path = CGPath(rect: CGRect(x: 40, y: 60, width: 532, height: 660), transform: nil)
        let frame = CTFramesetterCreateFrame(framesetter, CFRange(location: 0, length: 0), path, nil)
        CTFrameDraw(frame, context)
        context.endPDFPage()
        context.closePDF()

        let fake = CountingVLM()
        let parser = OvisPDFParser(vlm: fake)
        let sem = DispatchSemaphore(value: 0)
        var parsed: ParsedDocument?
        Task {
            parsed = try? await parser.parse(url: url, options: ParserOptions(pdfEngine: .ovis), progress: nil)
            sem.signal()
        }
        _ = sem.wait(timeout: .now() + 30)
        XCTAssertNotNil(parsed)
        XCTAssertTrue(parsed?.text.contains("Digital text layer") == true)
        XCTAssertEqual(fake.calls, 0, "文本层充足时不应调用 Ovis")
    }

    func testSummaryStreamFilterSeparatesSplitTags() {
        var filter = SummaryStreamFilter()
        var content = ""
        var summary = ""
        let chunks = ["<sum", "mary>用户要求确认任务需求", "，这是计划的第一步</sum",
                      "mary>好的，我来确认。"]
        for chunk in chunks {
            let out = filter.feed(chunk)
            content += out.content
            summary += out.summary
        }
        let tail = filter.finish()
        content += tail.content
        summary += tail.summary

        XCTAssertEqual(content, "好的，我来确认。")
        XCTAssertEqual(summary.trimmingCharacters(in: .whitespacesAndNewlines),
                       "用户要求确认任务需求，这是计划的第一步")
    }

    func testSummaryStreamFilterHandlesMultipleAndUnclosedSummaries() {
        var filter = SummaryStreamFilter()
        let first = filter.feed("<summary>第一步</summary>正文A<summary>第二步")
        XCTAssertEqual(first.content, "正文A")
        XCTAssertEqual(first.summary, "第一步\n")
        let tail = filter.finish()
        XCTAssertEqual(tail.summary, "第二步\n")
        XCTAssertTrue(tail.content.isEmpty)
    }

    /// 回归：模型复述的 `### [WORKING MEMORY]` 段不得被 l2Summary 当成回合摘要，
    /// 否则折叠后随 digestLine 回注 <earlier_context>，诱发「折叠后复读不推进」。
    func testL2SummaryDropsAnchorProtocolEcho() {
        let echo = """
        ### [WORKING MEMORY]
        Current turn: 12
        #Knowledgebase
        2228chunksin5 file(s): 伊朗四千年.pdf, 病毒星球.pdf. 这些文档名是向量库的索引标识、不是磁盘文件路径。
        Follow the knowledge-base strategy in the system prompt.
        """
        let summary = l2Summary(echo)
        XCTAssertFalse(summary.contains("WORKING MEMORY"))
        XCTAssertFalse(summary.contains("Knowledgebase"))
        XCTAssertFalse(summary.contains("Current turn"))
        // 全是协议复述且无工具名时应回退到无文本占位，而不是把协议文本当成果。
        XCTAssertEqual(summary, "（无文本输出）")

        // <summary> 里夹带锚点复述时同样要剥掉，保留真正的摘要正文。
        let withTag = "<summary>已完成检索 ### [PLAN] Goal: 查找资料 Now: 继续</summary>"
        let s2 = l2Summary(withTag)
        XCTAssertTrue(s2.contains("已完成检索"))
        XCTAssertFalse(s2.contains("Goal:"))
    }

    /// 回归：几十个 <summary> 块被剥离后，块间换行不得在正文里累积成大段空白。
    func testSummaryStreamFilterCollapsesWhitespaceAroundSummaries() {
        var filter = SummaryStreamFilter()
        var content = ""
        var summary = ""
        let chunk = "概览。\n\n---\n\n"
            + (1...30).map { "<summary>结构要点\($0)</summary>\n\n" }.joined()
            + "---\n\n## 标题\n"
        let out = filter.feed(chunk)
        content += out.content
        summary += out.summary
        let tail = filter.finish()
        content += tail.content
        summary += tail.summary

        XCTAssertEqual(content, "概览。\n\n---\n\n---\n\n## 标题")
        XCTAssertEqual(summary.split(separator: "\n").count, 30)
    }

    /// 回归：模型漏掉 `<think>` 起始标签、直接以 `</think>` 收尾时，
    /// 关闭标签前的内容必须归入思考，不能留在正文或入库。
    func testSplitStrayThinkingWithoutOpenTag() {
        let raw = "先确认知识库状态，再回答。</think>知识库中有 422 个切片。"
        let split = splitStrayThinking(raw)
        XCTAssertEqual(split.content, "知识库中有 422 个切片。")
        XCTAssertEqual(split.reasoning, "先确认知识库状态，再回答。")

        // 完整思考块交给 LLM 层切分，这里不重复处理。
        let paired = "<think>思考</think>答案"
        XCTAssertEqual(splitStrayThinking(paired).content, paired)

        // 没有关闭标签时保持原样。
        XCTAssertEqual(splitStrayThinking("普通回答").content, "普通回答")
    }

    /// 回归：`</thinking>` 方言的游离关闭标签同样要把前面内容归入思考。
    func testSplitStrayThinkingThinkingDialect() {
        let raw = "先确认知识库状态，再回答。</thinking>知识库中有 422 个切片。"
        let split = splitStrayThinking(raw)
        XCTAssertEqual(split.content, "知识库中有 422 个切片。")
        XCTAssertEqual(split.reasoning, "先确认知识库状态，再回答。")

        let paired = "<thinking>思考</thinking>答案"
        XCTAssertEqual(splitStrayThinking(paired).content, paired)
    }

    /// 回归：模型只吐 `</summary>`（起始标签已被上游吞掉）时，
    /// 协议噪声不能进对话气泡。
    func testSummaryStreamFilterDropsStrayCloseTag() {
        var filter = SummaryStreamFilter()
        let out = filter.feed("答案A</summary>答案B")
        XCTAssertEqual(out.content, "答案A答案B")
        XCTAssertTrue(out.summary.isEmpty)
        let tail = filter.finish()
        XCTAssertTrue(tail.content.isEmpty)
        XCTAssertTrue(tail.summary.isEmpty)
    }

    /// 回归：兜底答案里残留的 `<thinking>` 块与孤立 summary 标签都要剥干净。
    func testStripSummaryTagsRemovesThinkingBlockAndStrayTags() {
        let raw = "<thinking>内部推理</thinking><summary>摘要</summary>答案</summary>"
        XCTAssertEqual(stripSummaryTags(raw), "答案")
    }

    func testSkillRequestClassificationSkipsGreetingsAndSimpleQueries() {
        XCTAssertTrue(SkillManager.isTrivialRequest("你好"))
        XCTAssertTrue(SkillManager.isTrivialRequest("今天天气怎么样？"))
        XCTAssertTrue(SkillManager.isTrivialRequest("你是谁"))
        XCTAssertFalse(SkillManager.isTrivialRequest("帮我写一个脚本"))
        XCTAssertFalse(SkillManager.isTrivialRequest("修复这个文件的编译错误"))
        XCTAssertFalse(SkillManager.isTrivialRequest("你好，帮我分析这个项目"))
    }
}

private final class CountingVLM: VLMService {
    let identifier = "counting"
    let isAvailable = true
    var calls = 0
    func recognize(image: CGImage, prompt: String, maxTokens: Int) async throws -> String {
        calls += 1
        return "vlm"
    }
}
