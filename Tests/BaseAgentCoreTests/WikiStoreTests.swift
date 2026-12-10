import XCTest
@testable import BaseAgentCore

// MARK: - WikiPageParser（解析 / 清洗 / 双链 / frontmatter）

final class WikiPageParserTests: XCTestCase {

    func testFrontmatterFieldsAndBlockList() {
        let markdown = """
        ---
        name: transformer
        title: Transformer 架构
        description: 自注意力机制的核心模型
        tags: [深度学习, NLP]
        aliases:
          - Attention
          - 自注意力
        ---
        正文开始。
        """
        let record = WikiPageParser.parse(markdown: markdown,
                                          filePath: "/tmp/wiki/transformer.md")
        XCTAssertEqual(record.title, "Transformer 架构")
        XCTAssertEqual(record.description, "自注意力机制的核心模型")
        XCTAssertTrue(record.tags.contains("深度学习"))
        XCTAssertTrue(record.tags.contains("NLP"))
        XCTAssertTrue(record.tags.contains("Attention"), "块列表 aliases 应并入 tags")
        XCTAssertTrue(record.tags.contains("自注意力"))
    }

    func testTitlePriorityTitleOverNameOverFileName() {
        let withTitle = WikiPageParser.parse(
            markdown: "---\nname: slug-a\ntitle: 显式标题\n---\n正文",
            filePath: "/tmp/x.md")
        XCTAssertEqual(withTitle.title, "显式标题")
        let nameOnly = WikiPageParser.parse(
            markdown: "---\nname: slug-b\n---\n正文",
            filePath: "/tmp/file-c.md")
        XCTAssertEqual(nameOnly.title, "slug-b", "无 title 时回退 name")
        let bare = WikiPageParser.parse(markdown: "无 frontmatter",
                                        filePath: "/tmp/file-d.md")
        XCTAssertEqual(bare.title, "file-d", "无 frontmatter 时回退文件名")
    }

    func testUnclosedFrontmatterTreatedAsBody() {
        let markdown = "---\ntitle: 没有闭合\n正文第一行"
        let record = WikiPageParser.parse(markdown: markdown, filePath: "/tmp/e.md")
        XCTAssertEqual(record.title, "e", "未闭合 frontmatter 整体回退无 frontmatter")
        XCTAssertTrue(record.body.contains("正文第一行"), "正文不能被吞掉")
    }

    func testExtractWikilinksTargetAndAlias() {
        let body = "参考 [[注意力机制]] 与 [[Transformer|变换器]]，重复 [[注意力机制]]。"
        let links = WikiPageParser.extractWikilinks(body)
        XCTAssertTrue(links.contains("注意力机制"))
        XCTAssertTrue(links.contains("Transformer"))
        XCTAssertTrue(links.contains("变换器"), "别名也算实体关键词")
        XCTAssertEqual(links.filter { $0 == "注意力机制" }.count, 1, "重复双链去重")
    }

    func testCleanBodyStripsMeaninglessFormatSymbols() {
        let body = """
        ## 二级标题
        **加粗** 与 *斜体* 与 `code` 与 ==高亮==
        - 列表项一
        1. 有序项
        > 引用文字
        | a | b |
        |---|---|
        [链接文字](https://example.com)
        ![图片](img.png)
        <b>HTML壳</b>
        ```swift
        let x = 1
        ```
        CONFLICT: 两份文档说法冲突
        """
        let cleaned = WikiPageParser.cleanBody(body)
        for forbidden in ["##", "**", "*斜体*", "`", "==", "```swift", "|---|", "<b>"] {
            XCTAssertFalse(cleaned.contains(forbidden), "应剥离 \(forbidden)：\(cleaned)")
        }
        for kept in ["二级标题", "加粗", "code", "高亮", "列表项一", "有序项",
                     "引用文字", "链接文字", "HTML壳", "let x = 1",
                     "CONFLICT: 两份文档说法冲突"] {
            XCTAssertTrue(cleaned.contains(kept), "应保留 \(kept)：\(cleaned)")
        }
    }

    func testParseRecordLinksFromFullMarkdown() {
        let markdown = """
        ---
        name: rag
        tags: 检索
        ---
        详见 [[embedding]] 与 [[BM25]]。
        """
        let record = WikiPageParser.parse(markdown: markdown, filePath: "/tmp/rag.md")
        XCTAssertEqual(record.tags, ["检索"], "标量逗号列表直接拆分")
        XCTAssertTrue(record.links.contains("embedding"))
        XCTAssertTrue(record.links.contains("BM25"))
    }
}

// MARK: - WikiStore（FTS5 建库 / 加权检索 / 原文回读）

final class WikiStoreTests: XCTestCase {

    private func makeTempDirectory() -> String {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("wiki-test-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(atPath: dir.path,
                                                 withIntermediateDirectories: true)
        return dir.path
    }

    private func cleanup(_ path: String) {
        try? FileManager.default.removeItem(atPath: path)
    }

    /// title 命中（权重 10）应排在 body 命中（权重 1）之前。
    func testWeightedSearchRanksTitleAboveBody() throws {
        let dir = makeTempDirectory()
        defer { cleanup(dir) }
        let store = try WikiStore(path: (dir as NSString)
            .appendingPathComponent("wiki.db"))
        defer { store.close() }

        let titleHit = WikiPageRecord(
            filePath: "/w/transformer.md", title: "Transformer 架构",
            tags: [], links: [], body: "完全无关的正文内容")
        let bodyHit = WikiPageRecord(
            filePath: "/w/other.md", title: "别的词条",
            tags: [], links: [], body: "这里提到 Transformer 但只是顺带一提")
        try store.upsert(titleHit)
        try store.upsert(bodyHit)

        let hits = try store.search(query: "Transformer", limit: 5)
        XCTAssertEqual(hits.count, 2, "两个词条都应命中")
        XCTAssertEqual(hits.first?.filePath, "/w/transformer.md",
                       "title 权重 10 必须压过 body 权重 1：\(hits)")
        XCTAssertTrue(hits[0].score > hits[1].score, "分数应按相关性降序")
    }

    /// tags / links 字段参与检索，且 file_path 不参与全文匹配。
    func testTagsAndLinksAreSearchable() throws {
        let dir = makeTempDirectory()
        defer { cleanup(dir) }
        let store = try WikiStore(path: (dir as NSString)
            .appendingPathComponent("wiki.db"))
        defer { store.close() }
        let record = WikiPageRecord(
            filePath: "/w/rag.md", title: "RAG 综述",
            tags: ["检索增强"], links: ["向量数据库"], body: "普通正文")
        try store.upsert(record)

        XCTAssertTrue(try store.search(query: "检索增强", limit: 5)
            .contains { $0.filePath == "/w/rag.md" }, "tags 应可检索")
        XCTAssertTrue(try store.search(query: "向量数据库", limit: 5)
            .contains { $0.filePath == "/w/rag.md" }, "links 应可检索")
        XCTAssertTrue(try store.search(query: "普通正文", limit: 5)
            .contains { $0.filePath == "/w/rag.md" }, "body 应可检索")
    }

    func testUpsertOverwritesAndRemoveClears() throws {
        let dir = makeTempDirectory()
        defer { cleanup(dir) }
        let store = try WikiStore(path: (dir as NSString)
            .appendingPathComponent("wiki.db"))
        defer { store.close() }
        let path = "/w/dup.md"
        try store.upsert(WikiPageRecord(filePath: path, title: "旧标题",
                                        body: "旧正文"))
        try store.upsert(WikiPageRecord(filePath: path, title: "新标题",
                                        body: "新正文"))
        XCTAssertEqual(store.pageCount(), 1, "同路径覆盖写入不得产生重复行")
        let hits = try store.search(query: "新标题", limit: 5)
        XCTAssertEqual(hits.first?.filePath, path, "应命中覆盖后的内容")

        try store.remove(filePath: path)
        XCTAssertEqual(store.pageCount(), 0, "remove 后行数归零")

        try store.upsert(WikiPageRecord(filePath: path, title: "再写入",
                                        body: "x"))
        try store.clear()
        XCTAssertEqual(store.pageCount(), 0, "clear 清空全部索引")
    }

    func testSourceFilterNarrowsResults() throws {
        let dir = makeTempDirectory()
        defer { cleanup(dir) }
        let store = try WikiStore(path: (dir as NSString)
            .appendingPathComponent("wiki.db"))
        defer { store.close() }
        try store.upsert(WikiPageRecord(filePath: "/books/a/第一章.md",
                                        title: "量子计算", body: "qubit 介绍"))
        try store.upsert(WikiPageRecord(filePath: "/books/b/第二章.md",
                                        title: "量子计算", body: "另一段介绍"))
        let filtered = try store.search(query: "量子计算", limit: 10,
                                        source: "第二章")
        XCTAssertEqual(filtered.count, 1)
        XCTAssertEqual(filtered.first?.filePath, "/books/b/第二章.md")
    }

    /// 检索命中 → readOriginal 回读 markdown 原文（含 frontmatter）。
    func testReadOriginalReturnsMarkdownAndParsedTitle() throws {
        let dir = makeTempDirectory()
        defer { cleanup(dir) }
        let pagePath = (dir as NSString).appendingPathComponent("kv.md")
        let markdown = """
        ---
        name: kv
        title: KV Cache 量化
        description: int8 KV 缓存
        tags: 推理优化
        ---
        [[LLM 推理]] 中的 [[KV Cache]] 原理说明。
        """
        try markdown.write(toFile: pagePath, atomically: true, encoding: .utf8)
        let original = WikiStore.readOriginal(filePath: pagePath)
        XCTAssertNotNil(original)
        XCTAssertEqual(original?.markdown, markdown, "必须回读原文而非清洗文本")
        XCTAssertEqual(original?.title, "KV Cache 量化")
        XCTAssertNil(WikiStore.readOriginal(filePath: "/nonexistent/x.md"),
                     "文件被外部删除时返回 nil")
    }

    /// 端到端：markdown 解析 → upsert → 加权检索 → 原文回读全链路。
    func testEndToEndParseIndexSearchReadBack() throws {
        try XCTSkipUnless(JiebaTokenizer.isAvailable, "jieba 词典未随测试 bundle 分发")
        let dir = makeTempDirectory()
        defer { cleanup(dir) }
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        let pagePath = (pagesDir as NSString).appendingPathComponent("colbert.md")
        let markdown = """
        ---
        name: colbert
        title: ColBERT 精排
        description: 多向量 late interaction 检索
        tags: [极速检索, 精排]
        aliases:
          - late interaction
        ---
        ColBERT 把文档编码成多向量，查询时做 MaxSim 精排。
        参考 [[向量检索]] 与 [[reranker]]。
        """
        try markdown.write(toFile: pagePath, atomically: true, encoding: .utf8)

        let record = WikiPageParser.parse(markdown: markdown, filePath: pagePath)
        let store = try WikiStore(path: (dir as NSString)
            .appendingPathComponent("wiki.db"))
        defer { store.close() }
        try store.upsert(record)
        XCTAssertEqual(store.pageCount(), 1)

        let hits = try store.search(query: "极速检索", limit: 3)
        XCTAssertEqual(hits.first?.filePath, pagePath, "tags 权重 5 应命中")
        let original = WikiStore.readOriginal(filePath: hits[0].filePath)
        XCTAssertEqual(original?.markdown, markdown,
                       "命中后回读 markdown 原文供模型总结")
    }
}

// MARK: - WikiBuilder（批次划分 / 输出解析 / slug 规范化）

final class WikiBuilderTests: XCTestCase {

    func testParsePagesWithSeparator() {
        let output = """
        =====PAGE: alpha.md=====
        ---
        name: alpha
        title: 词条甲
        tags: [测试]
        ---
        内容甲，引用 [[beta]]。
        =====PAGE: beta.md=====
        ---
        name: beta
        ---
        内容乙。
        """
        let pages = WikiBuilder.parsePages(output)
        XCTAssertEqual(pages.count, 2)
        // slug 优先取 frontmatter 的 name（写盘文件名与之保持一致）。
        XCTAssertEqual(pages[0].slug, "alpha")
        XCTAssertTrue(pages[0].markdown.contains("词条甲"))
        XCTAssertEqual(pages[1].slug, "beta")
    }

    func testParsePagesFallbackWithoutSeparator() {
        let output = """
        ---
        name: solo
        title: 单页输出
        ---
        没有分隔符时整体作为单页兜底。
        """
        let pages = WikiBuilder.parsePages(output)
        XCTAssertEqual(pages.count, 1, "无分隔符输出回退为单页")
        XCTAssertTrue(pages[0].markdown.contains("单页输出"))
    }

    func testSanitizeSlug() {
        XCTAssertEqual(WikiBuilder.sanitizeSlug("合法-slug_1"), "合法-slug_1")
        let dirty = WikiBuilder.sanitizeSlug("a/b\\c:d*e?<f>")
        XCTAssertFalse(dirty.contains("/") && dirty.contains("\\"),
                       "路径分隔符必须被清理：\(dirty)")
        XCTAssertEqual(WikiBuilder.sanitizeSlug("///"), "page",
                       "全非法字符回退固定占位 slug")
        XCTAssertEqual(WikiBuilder.sanitizeSlug(String(repeating: "长", count: 100)).count, 64,
                       "slug 长度收敛到 64")
    }

    func testMakeBatchesSplitsOnBudgetAndSourceChange() {
        let chunks = [
            KnowledgeGraphStore.ChunkListItem(
                id: "1", text: String(repeating: "字", count: 4000),
                source: "book-a", heading: "h"),
            KnowledgeGraphStore.ChunkListItem(
                id: "2", text: String(repeating: "字", count: 4000),
                source: "book-a", heading: "h"),
            KnowledgeGraphStore.ChunkListItem(
                id: "3", text: "短文本", source: "book-b", heading: "h"),
        ]
        let batches = WikiBuilder.makeBatches(chunks)
        // 每批 6k 字符预算：两个 4k 切片不能同批 → 3 批（budget×2 + source 切换）。
        XCTAssertGreaterThanOrEqual(batches.count, 2, "超预算必须切批")
        XCTAssertEqual(batches.reduce(0) { $0 + $1.count }, 3, "全部切片都要覆盖")
    }
}

// MARK: - RAGEngine 端到端（wiki 构建 → 索引 → 检索回读）

/// 固定输出的假模型：模拟一次批次抽取的完整输出。
private final class ScriptedWikiLLM: LLMService, @unchecked Sendable {
    let identifier = "wiki-scripted-llm"
    private let output: String

    init(output: String) {
        self.output = output
    }

    func chatStream(messages: [ChatMessage], tools: [JSONValue],
                    temperature: Double) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            continuation.yield(LLMStreamEvent(kind: .content, content: output))
            continuation.yield(LLMStreamEvent(kind: .done))
            continuation.finish()
        }
    }
}

final class WikiEngineFlowTests: XCTestCase {

    /// 全链路：wiki 模式引擎 + mock LLM 抽取 → pages/_index/wiki.db 落盘 →
    /// wikiSearch 命中 → citation 回读 markdown 原文。
    func testBuildThenSearchReadsOriginalBack() async throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("wiki-engine-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var config = AgentConfig()
        config.workspace = root.path
        config.knowledgeBase = root.appendingPathComponent("kb").path
        config.ragMode = "wiki"
        let engine = RAGEngine(config: config, knowledgeBase: config.knowledgeBase,
                               embedding: nil, reranker: nil)
        defer { engine.close() }

        let pageOutput = """
        =====PAGE: kv-cache=====
        ---
        name: kv-cache
        title: KV Cache 量化
        description: int8 量化 KV 缓存降低推理内存
        tags: [推理优化, 内存]
        ---
        KV Cache 量化把 int8 用于 KV 缓存，内存约减半。参考 [[flash-attention]]。
        """
        let llm = ScriptedWikiLLM(output: pageOutput)
        let extraChunks = [
            KnowledgeGraphStore.ChunkListItem(id: "c1",
                                              text: "KV cache 量化技术细节正文。",
                                              source: "推理手册.md", heading: "KV 一章"),
        ]
        let stats = await engine.buildKnowledgeWiki(auxLLM: llm, extraChunkRefs: extraChunks)
        XCTAssertEqual(stats.batches, 1, "单批应成功")
        XCTAssertEqual(stats.failedBatches, 0)
        XCTAssertFalse(stats.usedMainModelFallback, "显式传入 auxLLM 时不兜底")
        XCTAssertGreaterThanOrEqual(stats.pagesWritten, 1)

        // 落盘检查：词条页 + _index.md + wiki.db。
        let pagePath = (engine.wikiDirectory as NSString)
            .appendingPathComponent("pages/kv-cache.md")
        XCTAssertTrue(FileManager.default.fileExists(atPath: pagePath), "词条页应落盘")
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: (engine.wikiDirectory as NSString).appendingPathComponent("_index.md")),
            "_index.md 应确定性重建")
        XCTAssertGreaterThan(engine.wikiPageCount(), 0, "FTS5 索引应有词条")

        // 检索：tags 命中 → 原文回读。
        let outcome = try await engine.wikiSearch(query: "推理优化", topK: 3)
        XCTAssertEqual(outcome.citations.count, 1)
        XCTAssertEqual(outcome.citations.first?.source, "KV Cache 量化",
                       "citation.source 应是 frontmatter 解析出的标题")
        let original = WikiStore.readOriginal(filePath: pagePath)
        XCTAssertEqual(outcome.citations.first?.text, original?.markdown,
                       "citation 必须携带 markdown 原文（供模型总结）")
        XCTAssertTrue(outcome.context.contains("【wiki 词条 #1】"),
                      "上下文应含主词条全文段")
        XCTAssertTrue(outcome.relevanceConfirmed, "命中即视为材料就位")
    }
}
