import XCTest
@testable import BaseAgentCore

private final class OutlineTestEmbedding: EmbeddingProvider {
    let identifier = "outline-test"
    let dimension = 8

    func embedDocuments(_ texts: [String]) async throws -> [[Float]] {
        texts.map { text in
            var vector = [Float](repeating: 0, count: dimension)
            for (index, scalar) in text.unicodeScalars.enumerated() {
                vector[Int(scalar.value + UInt32(index)) % dimension] += 1
            }
            return VectorCodec.normalize(vector)
        }
    }

    func embedQuery(_ text: String) async throws -> [Float] {
        try await embedDocuments([text])[0]
    }
}

final class RagOutlineToolTests: XCTestCase {
    private var root: URL!
    private var knowledgeBase: URL!
    private var config: AgentConfig!

    override func setUpWithError() throws {
        root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("base-agent-outline-tool-\(UUID().uuidString)")
        knowledgeBase = root.appendingPathComponent("kb")
        try FileManager.default.createDirectory(at: knowledgeBase, withIntermediateDirectories: true)
        var config = AgentConfig()
        config.workspace = root.path
        config.knowledgeBase = knowledgeBase.path
        config.ragRerankEnabled = false
        config.ragChunkSize = 60
        config.ragChunkOverlap = 10
        // 本组用例断言「后台逐章摘要尚未完成」的 outline 状态；
        // 默认 coreSentences 会在入库时直接补齐摘要，必须走 auxModel 保留原流程。
        config.bookSummaryMode = .auxModel
        self.config = config
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func write(_ markdown: String, relativePath: String) throws {
        let url = knowledgeBase.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try markdown.write(to: url, atomically: true, encoding: .utf8)
    }

    private func makeEngine() -> RAGEngine {
        RAGEngine(config: config, knowledgeBase: knowledgeBase.path,
                  embedding: OutlineTestEmbedding(), reranker: nil)
    }

    /// 直接写摘要表，模拟后台任务完成后的持久化状态。
    private func seedSummaries(engine: RAGEngine, docName: String,
                               chapterCount: Int?, withBookSummary: Bool) throws {
        guard let record = engine.getDocumentOutline(docName: docName) else {
            return XCTFail("入库后应能查到 \(docName)")
        }
        let markdown = try String(contentsOfFile: record.mdPath, encoding: .utf8)
        let store = try VectorStore(dbPath: engine.indexDBPath, dimension: 8,
                                    enableSQLiteVec: false)
        defer { store.close() }
        let resolved = BookSummaryEngine(store: store).resolve(record, markdown: markdown)
        let count = min(chapterCount ?? resolved.sections.count, resolved.sections.count)
        for section in resolved.sections.prefix(count) {
            try store.upsertChapterSummary(ChapterSummaryRecord(
                docID: record.docID, sectionIndex: section.index,
                heading: section.heading, title: section.title,
                level: section.level,
                summary: "摘要\(section.index + 1)：本节介绍主题\(section.index + 1)。",
                contentHash: section.contentHash))
        }
        let status: BookSummaryJobStatus = withBookSummary ? .completed
            : (count >= resolved.sections.count ? .summarizingBook : .pending)
        try store.upsertSummaryJob(SummaryJobRecord(
            docID: record.docID, status: status, nextSection: count,
            totalSections: resolved.sections.count, updatedAt: 1_000))
        if withBookSummary {
            try store.upsertBookSummary(BookSummaryRecord(
                docID: record.docID,
                summary: String(repeating: "全书内容概括。", count: 50),
                outline: resolved.digest, chapterCount: resolved.sections.count,
                sourceHash: "seed", updatedAt: 1_000))
        }
    }

    func testRagOutlinePrefersBookSummaryAndChapterSummaries() async throws {
        let markdown = """
        # 第一章 水果

        Apple and banana are common fruits. 苹果和香蕉都是常见水果。

        # 第二章 机械

        Turbines and engines are machines. 涡轮和发动机属于机械。

        # 第三章 天文

        Planets orbit stars. 行星围绕恒星运行。
        """
        try write(markdown, relativePath: "book.md")
        let engine = makeEngine()
        _ = await engine.ingest()
        try seedSummaries(engine: engine, docName: "book.md",
                          chapterCount: 3, withBookSummary: true)

        let tool = RagOutlineTool(config: config, engine: engine)
        let result = try await tool.run(["book_name": .string("book.md")])
        XCTAssertTrue(result.success, result.error)
        XCTAssertTrue(result.output.contains("全书摘要:"))
        XCTAssertTrue(result.output.contains("全书内容概括。"))
        XCTAssertTrue(result.output.contains("摘要1：本节介绍主题1。"))
        XCTAssertTrue(result.output.contains("章节摘要进度: 3/3"))
        XCTAssertTrue(result.output.contains("目录树:"), "纯目录树应始终输出")
        XCTAssertTrue(result.output.contains("\"title\""), "目录树应为 JSON 纯标题结构")
    }

    /// 结构化格式应信任解析器标题，避免把 HTML/Word 的有序列表项当成章节；
    /// digest 与 chapters 必须来自同一份大纲。
    func testStructuredIngestUsesParserOutlineForDigestAndChapters() async throws {
        let html = """
        <html><body>
        <h1>第一章 概述</h1>
        <p>本章介绍主题的背景、目标与范围。Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.</p>
        <h2>1.1 背景</h2>
        <p>背景部分说明为什么需要这项研究，以及现有的问题与限制。</p>
        <ol>
        <li>列表要点一</li>
        <li>列表要点二</li>
        </ol>
        <p>补充正文继续展开细节，确保清洗后的有效正文超过入库阈值。</p>
        </body></html>
        """
        try write(html, relativePath: "outline.html")
        let engine = makeEngine()
        _ = await engine.ingest()
        guard let record = engine.getDocumentOutline(docName: "outline.html") else {
            return XCTFail("入库后应能查到 outline.html")
        }

        XCTAssertTrue(record.digest.contains("第一章"))
        XCTAssertTrue(record.digest.contains("概述"))
        XCTAssertTrue(record.digest.contains("1.1 背景"))
        XCTAssertFalse(record.digest.contains("列表要点"))
        XCTAssertFalse(record.chapters.contains("列表要点"))

        let chapters = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(record.chapters.utf8)) as? [[String: Any]])
        XCTAssertEqual(chapters.count, 2)
    }

    func testRagOutlineShowsProgressWhenPartial() async throws {
        let markdown = """
        # 第一章 水果

        苹果和香蕉都是常见水果。
        Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.

        # 第二章 机械

        涡轮和发动机属于机械。

        # 第三章 天文

        行星围绕恒星运行。
        """
        try write(markdown, relativePath: "book.md")
        let engine = makeEngine()
        _ = await engine.ingest()
        try seedSummaries(engine: engine, docName: "book.md",
                          chapterCount: 2, withBookSummary: false)

        let tool = RagOutlineTool(config: config, engine: engine)
        let result = try await tool.run(["book_name": .string("book.md")])
        XCTAssertTrue(result.success, result.error)
        XCTAssertTrue(result.output.contains("章节摘要进度: 2/3"))
        XCTAssertTrue(result.output.contains("后台仍在补充"))
        XCTAssertTrue(result.output.contains("目录树:"), "无全书摘要时仍应输出纯目录树")
        XCTAssertFalse(result.output.contains("全书摘要:"))
    }

    func testRagOutlineReportsNoChaptersForPlainTextDocument() async throws {
        try write("""
        这是一段没有章节标题的纯正文。

        另一段继续说明内容。
        Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.
        """, relativePath: "plain.md")
        let engine = makeEngine()
        _ = await engine.ingest()

        let tool = RagOutlineTool(config: config, engine: engine)
        let result = try await tool.run(["book_name": .string("plain.md")])
        XCTAssertTrue(result.success, result.error)
        XCTAssertTrue(result.output.contains("章节摘要进度: 0/0"), result.output)
        XCTAssertTrue(result.output.contains("无可识别章节"), result.output)
        XCTAssertFalse(result.output.contains("后台仍在补充"), result.output)
    }

    func testEnrichedOutlineCanBeLoadedDirectlyFromRecord() async throws {
        try write("""
        # 第一章 水果

        苹果和香蕉都是常见水果。
        Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.
        """, relativePath: "book.md")
        let engine = makeEngine()
        _ = await engine.ingest()
        guard let record = engine.getDocumentOutline(docName: "book.md") else {
            return XCTFail("入库后应能查到文档记录")
        }
        let enriched = engine.getEnrichedOutline(for: record)
        XCTAssertEqual(enriched?.record.docID, record.docID)
    }

    func testRagOutlineListsAmbiguousCandidates() async throws {
        try write("""
        # 第一章 甲报告

        bookA 的独有正文。
        Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.
        """, relativePath: "bookA/report.md")
        try write("""
        # 第一章 乙报告

        bookB 的独有正文。
        Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.
        """, relativePath: "bookB/report.md")
        let engine = makeEngine()
        _ = await engine.ingest()

        let tool = RagOutlineTool(config: config, engine: engine)
        let result = try await tool.run(["book_name": .string("report.md")])
        XCTAssertTrue(result.success, result.error)
        XCTAssertTrue(result.output.contains("匹配到多个文档"))
        XCTAssertTrue(result.output.contains("bookA/report.md"))
        XCTAssertTrue(result.output.contains("bookB/report.md"))
    }

    func testRagOutlineFallsBackToLegacyDigestWithoutSummaries() async throws {
        let markdown = """
        # 第一章 水果

        苹果和香蕉都是常见水果。
        Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.

        # 第二章 机械

        涡轮和发动机属于机械。
        """
        try write(markdown, relativePath: "book.md")
        let engine = makeEngine()
        _ = await engine.ingest()

        let tool = RagOutlineTool(config: config, engine: engine)
        let result = try await tool.run(["book_name": .string("book.md")])
        XCTAssertTrue(result.success, result.error)
        XCTAssertTrue(result.output.contains("目录树:"), result.output)
        XCTAssertTrue(result.output.contains("第一章"), result.output)
        XCTAssertTrue(result.output.contains("第二章"), result.output)
    }

    func testDocumentLookupPrefersExactFullPath() async throws {
        try write("""
        # 第一章 甲报告

        bookA 的独有正文。
        Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.
        """, relativePath: "bookA/report.md")
        try write("""
        # 第一章 乙报告

        bookB 的独有正文。
        Additional sentences make the body long enough for indexing, so the document is kept in the knowledge base.
        """, relativePath: "bookB/report.md")
        let engine = makeEngine()
        _ = await engine.ingest()

        guard case .found(let exact) = engine.lookupDocument("bookA/report.md") else {
            return XCTFail("完整相对路径应精确命中")
        }
        XCTAssertEqual(exact.docName, "bookA/report.md")

        guard case .ambiguous(let candidates) = engine.lookupDocument("report.md") else {
            return XCTFail("同名 basename 应返回歧义候选")
        }
        XCTAssertEqual(Set(candidates.map(\.docName)),
                       ["bookA/report.md", "bookB/report.md"])

        guard case .found(let absolute) = engine.lookupDocument(exact.mdPath) else {
            return XCTFail("完整 md_path 应精确命中")
        }
        XCTAssertEqual(absolute.docName, "bookA/report.md")
    }
}
