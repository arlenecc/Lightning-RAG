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
        // 真机验证发现的缺陷：模型在 PAGE 分隔符里重复带扩展名，落盘成 x.md.md。
        XCTAssertEqual(WikiBuilder.sanitizeSlug("kaligat-banque-atm.md"), "kaligat-banque-atm")
        XCTAssertEqual(WikiBuilder.sanitizeSlug("x.md.md"), "x")
        XCTAssertEqual(WikiBuilder.sanitizeSlug(".md"), "page")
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
        // 6k 预算 +20% 上限 = 7200：两个 4k 切片合计 8000 超上限 → 切批；换 source 再切。
        XCTAssertGreaterThanOrEqual(batches.count, 2, "超上限必须切批")
        XCTAssertEqual(batches.reduce(0) { $0 + $1.count }, 3, "全部切片都要覆盖")
        XCTAssertEqual(Set(batches.flatMap { $0.map { $0.id } }).count, 3, "切片整片装入、不重复不切碎")
    }

    /// 20% 容差：装得下就整片塞进同一批，不必为卡死 6k 把相邻切片拆开。
    func testMakeBatchesAllowsTwentyPercentHeadroom() {
        let chunks = [
            KnowledgeGraphStore.ChunkListItem(
                id: "1", text: String(repeating: "字", count: 4000),
                source: "book", heading: "h"),
            KnowledgeGraphStore.ChunkListItem(
                id: "2", text: String(repeating: "字", count: 3000),
                source: "book", heading: "h"),
        ]
        let batches = WikiBuilder.makeBatches(chunks)
        XCTAssertEqual(batches.count, 1, "4000+3000=7000 在 6k×1.2=7200 内，同批")
        XCTAssertEqual(batches.first?.map { $0.id }, ["1", "2"])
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

    /// 构建后切片溯源须写进 wiki.db 而非 md frontmatter（否则首次构建溯源全丢）。
    func testBuildCommitsSourceChunksToDBNotMarkdown() async throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("wiki-sc-commit-\(UUID().uuidString)", isDirectory: true)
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
        XCTAssertEqual(stats.failedBatches, 0)
        XCTAssertGreaterThanOrEqual(stats.pagesWritten, 1)

        let pagePath = (engine.wikiDirectory as NSString)
            .appendingPathComponent("pages/kv-cache.md")
        // 1) md 里不得再有 source_chunks 行
        let md = try String(contentsOfFile: pagePath, encoding: .utf8)
        XCTAssertFalse(md.contains("source_chunks:"), "词条 md 不应写切片溯源")
        // 2) db 映射表应有本批两个切片的溯源
        let store = try engine.ensureWikiStore()
        let refs = store.sourceChunks(for: pagePath)
        XCTAssertEqual(Set(refs.map { $0.chunkID }), ["c1"],
                       "build 结束时须把内存切片溯源提交到 db")
        XCTAssertTrue(refs.allSatisfy { $0.source == "推理手册.md" })
    }

    /// 实测 wiki 模式双轨检索返回模型的 context 字数与分段预算。
    /// 用一个超长词条页验证 wiki 段封顶 6000；原文/核心句段在本用例中
    /// 无切片库命中，因此只验证 wiki 段与总量不超预算。
    func testWikiSearchContextBudget() async throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("wiki-budget-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var config = AgentConfig()
        config.workspace = root.path
        config.knowledgeBase = root.appendingPathComponent("kb").path
        config.ragMode = "wiki"
        let engine = RAGEngine(config: config, knowledgeBase: config.knowledgeBase,
                               embedding: nil, reranker: nil)
        defer { engine.close() }

        // 直接落一个超长词条页（8000 字正文），跳过构建以隔离检索预算。
        let pagesDir = (engine.wikiDirectory as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        let longBody = String(repeating: "量化缓存降低内存占用。", count: 800)  // 约 8800 字
        let markdown = """
        ---
        name: budget-page
        title: 预算验证
        description: 长页预算测试
        tags: [预算]
        ---
        \(longBody)
        """
        let pagePath = (pagesDir as NSString).appendingPathComponent("budget-page.md")
        try markdown.write(toFile: pagePath, atomically: true, encoding: .utf8)
        try engine.ensureWikiStore().rebuildAll(records: [
            WikiPageParser.parse(markdown: markdown, filePath: pagePath)
        ])

        // 往 index.sqlite 写原文切片，让 FTS 轨也命中：三段预算同时生效。
        let store = try VectorStore.openForMetadata(dbPath: engine.indexDBPath)
        let longSlice = String(repeating: "预算验证关键词与量化缓存。", count: 200)  // ~2600 字
        let chunks = (0..<4).map { i in
            Chunk(text: "预算验证关键词 \(i)：\(longSlice)",
                  source: "预算手册.md", chunkIndex: i, heading: "第 \(i) 节")
        }
        _ = try store.addTextsOnly(chunks: chunks, enqueuePending: false)
        store.close()

        let outcome = try await engine.wikiSearch(query: "预算", topK: 3)
        let total = outcome.context.count
        let hasWiki = outcome.context.contains("【wiki 词条 #1】")
        let hasText = outcome.context.contains("【原文切片 #1】")
        let hasCore = outcome.context.contains("【核心观点句")
        print("[wiki-budget] context 总字数=\(total) chars "
            + "wiki=\(hasWiki) text=\(hasText) core=\(hasCore) "
            + "citations=\(outcome.citations.count)")
        XCTAssertGreaterThan(total, 0)
        XCTAssertTrue(hasWiki)
        XCTAssertTrue(hasText, "原文轨应有命中")
        XCTAssertTrue(hasCore, "核心句段应存在")
        // 预算上限：wiki 6000 + 原文 1000 + 核心句 2000 + 标题/分隔约 500。
        // 实测总字数约 7.2k（核心句提取会去重压缩，实际常低于上限）。
        XCTAssertLessThanOrEqual(total, 10_500,
                                 "三段预算合计不应超过 ~9.5k（含标题开销）")
        XCTAssertGreaterThan(total, 6_500, "三段都在时应明显大于单 wiki 段")
    }
}

// MARK: - 多分区构建数据源选择（buildKnowledgeWiki.resolveSourceChunks）

final class WikiSourceChunksTests: XCTestCase {

    private func chunk(_ id: String, source: String = "doc.md") -> KnowledgeGraphStore.ChunkListItem {
        .init(id: id, text: "文本 \(id)", source: source, heading: "")
    }

    /// extraChunkRefs 非空 = 调用方已提供完整跨分区聚合（含本分区），
    /// 直接按 id 去重使用，不再拼接自身 chunks——否则默认分区切片被蒸馏两遍。
    func testNonEmptyExtraRefsReplaceOwnChunksAndDedup() {
        let own = [chunk("a"), chunk("b")]
        let aggregate = [chunk("zone1|a"), chunk("zone1|b"), chunk("zone2|c"), chunk("zone2|c")]
        let resolved = RAGEngine.resolveSourceChunks(own: own, extraChunkRefs: aggregate)
        XCTAssertEqual(resolved.map(\.id), ["zone1|a", "zone1|b", "zone2|c"],
                       "重复 id 只留一份，自身 chunks 不再拼接")
    }

    /// 无跨分区聚合（extraChunkRefs 为空）时回退本引擎 chunks 表，行为不变。
    func testEmptyExtraRefsFallBackToOwnChunks() {
        let own = [chunk("a"), chunk("b")]
        XCTAssertEqual(RAGEngine.resolveSourceChunks(own: own, extraChunkRefs: [])
                           .map(\.id),
                       own.map(\.id))
    }

    /// 加载已有词条时来源切片取「db 映射 + 旧 md 残留」并集，按 chunkID 去重。
    /// 保证升级迁移期：旧页 md 仍有字段、新页只存 db，两者都不丢。
    func testLoadExistingPagesMergesDBAndLegacyChunks() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("wiki-load-\(UUID().uuidString)")
        let pagesDir = dir.appendingPathComponent("pages")
        try FileManager.default.createDirectory(at: pagesDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let legacy = WikiChunkRef(chunkID: "old_1", source: "旧页.pdf", heading: "一")
        let fromDB = WikiChunkRef(chunkID: "db_1", source: "db.pdf", heading: "二")
        let md = """
        ---
        name: topic
        title: 主题
        sources: ["旧页.pdf"]
        source_chunks: ["\(legacy.frontmatterValue)"]
        ---
        正文
        """
        let path = pagesDir.appendingPathComponent("topic.md").path
        try md.write(toFile: path, atomically: true, encoding: .utf8)
        let pages = WikiBuilder.loadExistingPages(in: pagesDir.path,
                                                  sourceChunksByPath: [path: [fromDB]])
        let loaded = try XCTUnwrap(pages["topic"])
        XCTAssertEqual(Set(loaded.sourceChunks.map { $0.chunkID }), ["old_1", "db_1"])
        XCTAssertEqual(loaded.sources, ["旧页.pdf"])
    }
}

// MARK: - 词条清单预算 + 归并 pass

final class WikiConsolidateTests: XCTestCase {

    private func makeTempWikiDir(_ pages: [String: String]) -> String {
        let dir = NSTemporaryDirectory() + "wiki-consolidate-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try? FileManager.default.createDirectory(atPath: pagesDir,
                                                 withIntermediateDirectories: true)
        for (slug, markdown) in pages {
            try? markdown.write(
                toFile: (pagesDir as NSString).appendingPathComponent("\(slug).md"),
                atomically: true, encoding: .utf8)
        }
        return dir
    }

    private func page(_ name: String, description: String, body: String = "正文") -> String {
        "---\nname: \(name)\ntitle: \(name)\ndescription: \(description)\n---\n\(body)\n"
    }

    // MARK: ① 清单预算

    /// 描述截断 + 双约束：短描述时覆盖面超过旧版 80 条上限。
    func testListingCoversBeyondOldLimitWithBudget() {
        var existing: [String: WikiBuilder.ExistingPage] = [:]
        for i in 0..<200 {
            existing["s-\(String(format: "%03d", i))"] =
                WikiBuilder.ExistingPage(markdown: page("s-\(i)", description: "d"),
                                         description: "d")
        }
        let messages = WikiBuilder.extractionMessages(
            batch: [], existing: existing)
        let user = messages.last?.content ?? ""
        // 行形如 "- s-000 — d"（≈13 字符），200 条 ≈ 2600 字符 < 3200 预算，应全量下发。
        XCTAssertTrue(user.contains("- s-199 — d"), "预算内词条应全部下发（覆盖面 > 旧版 80）")
    }

    /// 长描述截断到上限，单条不再撑爆清单。
    func testListingTruncatesLongDescriptions() {
        let long = String(repeating: "长", count: 300)
        let messages = WikiBuilder.extractionMessages(
            batch: [], existing: ["a": WikiBuilder.ExistingPage(
                markdown: page("a", description: long), description: long)])
        let user = messages.last?.content ?? ""
        XCTAssertTrue(user.contains(String(repeating: "长", count: 60)))
        XCTAssertFalse(user.contains(String(repeating: "长", count: 61)))
    }

    /// 字符预算到顶即停：每条长描述时下发的条数有限，总字符不超预算。
    func testListingStopsAtCharBudget() {
        var existing: [String: WikiBuilder.ExistingPage] = [:]
        for i in 0..<300 {
            existing["s-\(String(format: "%03d", i))"] = WikiBuilder.ExistingPage(
                markdown: page("s-\(i)", description: String(repeating: "述", count: 60)),
                description: String(repeating: "述", count: 60))
        }
        let messages = WikiBuilder.extractionMessages(batch: [], existing: existing)
        let user = messages.last?.content ?? ""
        XCTAssertFalse(user.contains("- s-299"), "超预算的尾部词条不应下发")
        let listingStart = user.range(of: "=== 已有词条清单")
        let listingEnd = user.range(of: "=== 来源文档") ?? user.range(of: "=== 任务")
        if let s = listingStart, let e = listingEnd {
            let listing = user[s.lowerBound..<e.lowerBound]
            XCTAssertLessThan(listing.count, WikiBuilder.existingPageListCharBudget + 200,
                              "清单主体应压在字符预算内")
        }
    }

    // MARK: ③ 归并计划解析

    func testParseMergePlanTolerant() {
        XCTAssertTrue(WikiBuilder.parseMergePlan(#"{"merges":[]}"#).isEmpty)
        let plan = WikiBuilder.parseMergePlan(
            "前置杂文本 {\"merges\":[{\"from\":\"a\",\"into\":\"b\"}]} 后置")
        XCTAssertEqual(plan.count, 1)
        XCTAssertEqual(plan[0].from, "a")
        XCTAssertEqual(plan[0].into, "b")
        XCTAssertTrue(WikiBuilder.parseMergePlan("完全不是 JSON").isEmpty)
        XCTAssertTrue(WikiBuilder.parseMergePlan(
            #"{"merges":[{"from":"a","into":"a"}]}"#).isEmpty, "from == into 应被丢弃")
    }

    func testResolveTargetFollowsChains() {
        let redirected = ["a": "b", "b": "c"]
        XCTAssertEqual(WikiBuilder.resolveTarget("a", redirected: redirected), "c")
        XCTAssertEqual(WikiBuilder.resolveTarget("x", redirected: redirected), "x")
    }

    // MARK: ③ 机械执行

    /// 合并后：保留页获得合并段与 aliases，源页删除，第三方页双链改写。
    func testApplyMergeFoldsPageRewritesLinksAndDeletesSource() throws {
        let dir = makeTempWikiDir([
            "alpha": page("alpha", description: "阿尔法主条目", body: "阿尔法正文"),
            "alpha-old": page("alpha-old", description: "旧命名",
                              body: "旧内容，另见 [[gamma]]"),
            "gamma": page("gamma", description: "第三方", body: "引用 [[alpha-old]]"),
        ])
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        var pages = WikiBuilder.loadExistingPages(in: pagesDir)

        WikiBuilder.applyMerge(from: "alpha-old", into: "alpha",
                               pages: &pages, pagesDirectory: pagesDir)

        XCTAssertNil(pages["alpha-old"], "源页应从内存移除")
        XCTAssertTrue(FileManager.default.fileExists(atPath: (pagesDir as NSString)
            .appendingPathComponent("alpha.md")))
        XCTAssertFalse(FileManager.default.fileExists(atPath: (pagesDir as NSString)
            .appendingPathComponent("alpha-old.md")), "源页文件应删除")

        let merged = pages["alpha"]!.markdown
        XCTAssertTrue(merged.contains("## 合并自 [[alpha-old]]"), "合并段应存在")
        XCTAssertTrue(merged.contains("旧内容"), "源页事实应保留")
        XCTAssertTrue(merged.contains("aliases:"), "aliases 块应写入")
        XCTAssertTrue(merged.contains("\"alpha-old\""), "源 slug 应进 aliases")
        XCTAssertTrue(merged.contains("[[gamma]]"), "源页双链应保留")
        let gamma = pages["gamma"]!.markdown
        XCTAssertTrue(gamma.contains("[[alpha]]"), "第三方页双链应改写")
        XCTAssertFalse(gamma.contains("[[alpha-old]]"), "旧链接不应残留")
    }

    /// 端到端：脚本化 LLM 返回合并计划 → consolidate 落盘生效并重建 _index.md。
    func testConsolidateEndToEndWritesFilesAndIndex() async throws {
        let dir = NSTemporaryDirectory() + "wiki-consolidate-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try? FileManager.default.createDirectory(atPath: pagesDir,
                                                 withIntermediateDirectories: true)
        let seed: [String: String] = [
            "transformer": page("transformer", description: "Transformer 架构", body: "主体"),
            "transformer-arch": page("transformer-arch", description: "架构说明", body: "重复"),
            "attention": page("attention", description: "注意力机制", body: "无关词条"),
            "kv-cache": page("kv-cache", description: "KV 缓存", body: "无关词条"),
            "colbert": page("colbert", description: "多向量检索", body: "无关词条"),
            "bm25": page("bm25", description: "词频检索", body: "无关词条"),
            "fts5": page("fts5", description: "全文索引", body: "无关词条"),
            "reranker": page("reranker", description: "重排序", body: "无关词条"),
        ]
        defer { try? FileManager.default.removeItem(atPath: dir) }
        for (slug, markdown) in seed {
            try markdown.write(
                toFile: (pagesDir as NSString).appendingPathComponent("\(slug).md"),
                atomically: true, encoding: .utf8)
        }

        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            #"{"merges":[{"from":"transformer-arch","into":"transformer"}]}"#
        }
        let stats = await builder.consolidate(log: nil)

        XCTAssertEqual(stats.merges, 1)
        let finalPages = WikiBuilder.loadExistingPages(in: pagesDir)
        XCTAssertNil(finalPages["transformer-arch"], "源页文件应删除")
        XCTAssertTrue(finalPages["transformer"]!.markdown.contains("重复"),
                      "保留页应包含被并入内容")
        let index = try String(contentsOfFile: (dir as NSString)
            .appendingPathComponent("_index.md"), encoding: .utf8)
        XCTAssertFalse(index.contains("transformer-arch"), "_index.md 应随归并重建")
        XCTAssertTrue(index.contains("[[transformer]]"))
    }

    /// 词条少于下限时不发起任何调用。
    func testConsolidateSkipsSmallWikis() async {
        let dir = makeTempWikiDir([
            "a": page("a", description: "1"), "b": page("b", description: "2"),
            "c": page("c", description: "3"),
        ])
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            XCTFail("小库不应发起归并调用")
            return ""
        }
        let stats = await builder.consolidate(log: nil)
        XCTAssertEqual(stats.calls, 0)
        XCTAssertEqual(stats.merges, 0)
    }
}

// MARK: - 输出预算与批次耗时留痕

final class WikiBuildBudgetTests: XCTestCase {

    /// SOP 必须带整批输出预算条款（构建慢的主因是无预算长输出）。
    func testSystemPromptCarriesOutputBudget() {
        let prompt = WikiBuilder.extractionSystemPrompt()
        XCTAssertTrue(prompt.contains("≤ 6000 字符"))
        XCTAssertTrue(prompt.contains("预算将尽"))
        // 输出止损线从 12k 下调到 8k：小模型输出越长越容易退化成复读循环。
        // 输入预算 20k→6k：本地 4B 主模型在 20k 大批次下复读/覆盖塌缩。
        XCTAssertEqual(WikiBuilder.batchCharBudget, 6_000)
        XCTAssertEqual(WikiBuilder.maxOutputChars, 8_000)
        XCTAssertLessThan(WikiBuilder.maxOutputChars, 10_000)
        // 时序纪律与长页图景（参考实现 valid_from/valid_to 与 Current picture）：
        // 旧值不得静默丢弃；长页须维护当前值摘要。
        XCTAssertTrue(prompt.contains("时序纪律"))
        XCTAssertTrue(prompt.contains("不得静默删掉旧事实"))
        XCTAssertTrue(prompt.contains("当前图景"))
        XCTAssertTrue(prompt.contains("最多 8 条要点"))
    }

    /// 当前图景小节提取：到下一个二级标题为止；空节视为不存在。
    func testCurrentPictureSection() {
        let body = """
        引言一行。

        ## 当前图景
        - 单价 46.50 美元（2022 年起）。
        - 董事会 5 人。

        ## 交易条款
        - 旧价 44.00 美元（2019 年）。
        """
        let picture = WikiBuilder.currentPictureSection(in: body)
        XCTAssertNotNil(picture)
        XCTAssertTrue(picture!.contains("46.50"))
        XCTAssertFalse(picture!.contains("交易条款"))
        XCTAssertFalse(picture!.contains("旧价"), "图景只到下一个二级标题")
        XCTAssertNil(WikiBuilder.currentPictureSection(in: "## 当前图景\n\n## 其他\n内容"))
        XCTAssertNil(WikiBuilder.currentPictureSection(in: "无小节正文"))
    }

    /// 检索注入：短页原样；长页保留「当前图景 + 正文前缀」并标注截断与回读方式。
    func testRetrievalExcerpt() {
        let short = "---\nname: a\n---\n短正文。"
        XCTAssertEqual(WikiBuilder.retrievalExcerpt(markdown: short), short)
        let long = "---\nname: big\ntitle: 大页\n---\n\n## 当前图景\n"
            + (0..<8).map { "- 当前结论\($0)" }.joined(separator: "\n")
            + "\n\n## 历史\n" + String(repeating: "历史事实句。", count: 2_000)
        let excerpt = WikiBuilder.retrievalExcerpt(markdown: long)
        XCTAssertLessThan(excerpt.count, long.count, "长页必须被截断")
        XCTAssertLessThanOrEqual(excerpt.count,
                                 WikiBuilder.retrievalBodyCharLimit + 200,
                                 "截断后不超过预算（含标注）")
        XCTAssertTrue(excerpt.contains("## 当前图景"), "图景优先保留")
        XCTAssertTrue(excerpt.contains("当前结论7"), "图景条目完整")
        XCTAssertTrue(excerpt.contains("已按检索上下文预算截断"))
        XCTAssertTrue(excerpt.contains("file_tools"), "告知模型可回读全文")
        XCTAssertEqual(excerpt.components(separatedBy: "## 当前图景").count - 1, 1,
                       "图景不重复注入")
        XCTAssertTrue(excerpt.contains("name: big"), "frontmatter 保留")
    }

    /// 有目录树的文档：目录随批下发（数据边界外）；无目录时不出现目录段。
    func testExtractionMessagesAttachesDocOutline() {
        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1",
                                                      text: "KV cache 量化细节正文。",
                                                      source: "推理手册.md", heading: "KV 一章")
        let messages = WikiBuilder.extractionMessages(
            batch: [chunk],
            existing: [:],
            docOutlines: ["推理手册.md": "第一章 概述\n第二章 推理\n  2.1 KV cache"])
        let user = messages.last?.content ?? ""
        XCTAssertTrue(user.contains("本书目录"), "有目录的文档应下发目录树")
        XCTAssertTrue(user.contains("2.1 KV cache"))
        XCTAssertTrue(user.contains("词条正文仍以切片为准"), "应声明目录只作结构参考")

        let bare = WikiBuilder.extractionMessages(batch: [chunk], existing: [:])
        XCTAssertFalse(bare.last?.content.contains("本书目录") ?? true,
                       "无目录时不应出现目录段")
        // 超长目录截断到预算。
        let long = WikiBuilder.extractionMessages(
            batch: [chunk], existing: [:],
            docOutlines: ["推理手册.md": String(repeating: "章\n", count: 2_000)])
        XCTAssertLessThan((long.last?.content ?? "").count,
                          WikiBuilder.docOutlineCharLimit + 4_000)
    }

    /// 每批日志应含输出长度与耗时，慢构建可直接看到瓶颈。
    func testBuildLogsPerBatchDurationAndOutputSize() async {
        let dir = NSTemporaryDirectory() + "wiki-budget-\(UUID().uuidString.prefix(8))"
        try? FileManager.default.createDirectory(atPath: (dir as NSString)
            .appendingPathComponent("pages"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }

        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1",
                                                      text: "本地检索使用 BM25 加权，标题权重最高。",
                                                      source: "doc.md", heading: "检索")
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            "---\nname: bm25\ntitle: BM25\ndescription: 词频检索\n---\n"
                + String(repeating: "事实句内容，", count: 8)
        }
        var logs: [String] = []
        let stats = await builder.build(sourceChunks: [chunk],
                                        log: { logs.append($0) })
        XCTAssertEqual(stats.batches, 1)
        let batchLog = logs.first { $0.contains("批次 1/1") } ?? ""
        XCTAssertTrue(batchLog.contains("耗时"), "批次日志应包含耗时")
        XCTAssertTrue(batchLog.contains("字符"), "批次日志应包含输出长度")
    }
}

// MARK: - Dreaming 数据源指纹与契约

final class WikiDreamingContractTests: XCTestCase {

    private func record(_ name: String, hash: String) -> DocumentRecord {
        DocumentRecord(docID: name, docName: name, digest: "", chapters: "",
                       mdPath: "/\(name)", contentHash: hash)
    }

    /// 指纹：空库固定值；顺序无关；新增文档与内容重同步都会改变指纹。
    func testSourceFingerprintStabilityAndChange() {
        XCTAssertEqual(RAGEngine.sourceFingerprint(from: []), "empty")
        let a = [record("a.md", hash: "h1"), record("b.md", hash: "h2")]
        let reordered = [record("b.md", hash: "h2"), record("a.md", hash: "h1")]
        XCTAssertEqual(RAGEngine.sourceFingerprint(from: a),
                       RAGEngine.sourceFingerprint(from: reordered), "顺序无关")
        var contentChanged = a
        contentChanged[0] = record("a.md", hash: "h1-v2")
        XCTAssertNotEqual(RAGEngine.sourceFingerprint(from: a),
                          RAGEngine.sourceFingerprint(from: contentChanged),
                          "重同步内容变化应改变指纹")
        XCTAssertNotEqual(RAGEngine.sourceFingerprint(from: a),
                          RAGEngine.sourceFingerprint(from: a + [record("c.md", hash: "h3")]),
                          "新增文档应改变指纹")
    }

    /// 目录树来源契约：extra 非空 = 调用方全分区聚合，直接使用；否则读本分区。
    func testResolveDocOutlinesContract() {
        XCTAssertEqual(RAGEngine.resolveDocOutlines(own: ["a": "x"], extra: [:]),
                       ["a": "x"], "extra 为空回退本分区")
        XCTAssertEqual(RAGEngine.resolveDocOutlines(own: ["a": "x"], extra: ["a": "y", "b": "z"]),
                       ["a": "y", "b": "z"], "extra 非空视为完整集合")
    }

    /// wiki 断点指纹必须跟踪实际切片集合：多分区构建时切片来自所有分区，
    /// 文档行指纹只覆盖本分区——其它分区更新时指纹不变，断点会错误跳过
    /// 已完成前缀，新内容永远蒸馏不进来。回归：切片文本/来源/增删任一变化
    /// 都要改变指纹。
    func testWikiCorpusFingerprintTracksChunkSet() {
        func chunk(_ id: String, _ source: String, _ text: String) -> KnowledgeGraphStore.ChunkListItem {
            .init(id: id, text: text, source: source, heading: "")
        }
        let a = [chunk("a.md#1", "a.md", "内容一"), chunk("b.md#1", "b.md", "内容二")]
        XCTAssertEqual(RAGEngine.wikiCorpusFingerprint(from: a),
                       RAGEngine.wikiCorpusFingerprint(from: a), "同集合指纹确定")
        // 其它分区内容更新（本分区文档行指纹不变的场景）。
        let contentChanged = a.map { $0.id == "a.md#1"
            ? chunk("a.md#1", "a.md", "内容一改写") : $0 }
        XCTAssertNotEqual(RAGEngine.wikiCorpusFingerprint(from: a),
                          RAGEngine.wikiCorpusFingerprint(from: contentChanged),
                          "切片内容变化应改变指纹")
        XCTAssertNotEqual(RAGEngine.wikiCorpusFingerprint(from: a),
                          RAGEngine.wikiCorpusFingerprint(from: a + [chunk("c.md#1", "c.md", "内容三")]),
                          "新增切片应改变指纹")
        XCTAssertNotEqual(RAGEngine.wikiCorpusFingerprint(from: a),
                          RAGEngine.wikiCorpusFingerprint(
                            from: [chunk("a.md#1", "zoneB/a.md", "内容一"),
                                   chunk("b.md#1", "b.md", "内容二")]),
                          "来源变化应改变指纹")
    }
}

// MARK: - _index.md 分域分组（organizer 的域分组收缩实现）

final class WikiIndexGroupingTests: XCTestCase {

    private func page(_ slug: String, tags: String, description: String) -> WikiBuilder.ExistingPage {
        let markdown = """
        ---
        name: \(slug)
        title: \(slug)标题
        description: \(description)
        \(tags.isEmpty ? "" : "tags: [\(tags)]")
        ---
        \(slug) 的实质正文内容，包含若干事实句用于解析与展示。
        """
        return WikiBuilder.ExistingPage(markdown: markdown, description: description)
    }

    /// 首个 tag 为域：组内组间排序确定；无 tag 页归「其他」且排最后；
    /// 行格式保持 `[[slug]] — description`。
    func testIndexGroupsByFirstTag() throws {
        let pages = [
            "alpha": page("alpha", tags: "推理优化, 内存", description: "甲"),
            "beta": page("beta", tags: "内存", description: "乙"),
            "gamma": page("gamma", tags: "", description: "丙"),
        ]
        let dir = NSTemporaryDirectory() + "wiki-index-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        WikiBuilder.writeIndex(pages: pages, wikiDirectory: dir)

        let index = try String(contentsOfFile: (dir as NSString)
            .appendingPathComponent("_index.md"), encoding: .utf8)
        let memory = index.range(of: "## 内存")
        let inference = index.range(of: "## 推理优化")
        let other = index.range(of: "## 其他")
        XCTAssertNotNil(memory); XCTAssertNotNil(inference); XCTAssertNotNil(other)
        // 组间排序：「其他」固定最后；其余按 UTF8 字典序（内 < 推）。
        XCTAssertLessThan(memory!.lowerBound, inference!.lowerBound)
        XCTAssertLessThan(inference!.lowerBound, other!.lowerBound)
        // 组员归属：成员行必须落在自己组标题与其后标题之间。
        let alphaLine = index.range(of: "[[alpha]] — 甲")!
        let betaLine = index.range(of: "[[beta]] — 乙")!
        let gammaLine = index.range(of: "[[gamma]] — 丙")!
        XCTAssertTrue(alphaLine.lowerBound > inference!.lowerBound)
        XCTAssertTrue(alphaLine.lowerBound < other!.lowerBound)
        XCTAssertTrue(betaLine.lowerBound > memory!.lowerBound)
        XCTAssertTrue(betaLine.lowerBound < inference!.lowerBound)
        XCTAssertTrue(gammaLine.lowerBound > other!.lowerBound)
    }

    /// SKILL.md（organizer 规范的确定性收缩）：有关键使用须知（CONFLICT 语义、
    /// 滞后复核、escalations 盲区、先读 _index.md）；无词条时不写。
    func testWriteSkill() throws {
        let dir = NSTemporaryDirectory() + "wiki-skill-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let pages = ["alpha": page("alpha", tags: "推理优化", description: "甲")]
        WikiBuilder.writeSkill(pages: pages, wikiDirectory: dir)
        let content = try String(contentsOfFile: (dir as NSString)
            .appendingPathComponent("SKILL.md"), encoding: .utf8)
        XCTAssertTrue(content.contains("CONFLICT:"))
        XCTAssertTrue(content.contains("滞后"), "必须写明 wiki 可能滞后于知识库")
        XCTAssertTrue(content.contains("复核"), "关键事实需复核")
        XCTAssertTrue(content.contains("escalations.md"))
        XCTAssertTrue(content.contains("_index.md"))
        XCTAssertTrue(content.contains("name: wiki-skill"))
        XCTAssertLessThanOrEqual(content.components(separatedBy: "\n").count, 40,
                                 "organizer 规范：正文 ≤40 行")
        // 无词条：不写。
        let emptyDir = NSTemporaryDirectory() + "wiki-skill-\(UUID().uuidString.prefix(8))"
        WikiBuilder.writeSkill(pages: [:], wikiDirectory: emptyDir)
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: (emptyDir as NSString).appendingPathComponent("SKILL.md")))
    }
}

// MARK: - 构建后质检（analyzer Verify 收缩实现）

final class WikiVerifierTests: XCTestCase {

    private func makePage(_ slug: String, sources: [String], bodyChars: Int)
        -> WikiBuilder.ExistingPage {
        let markdown = """
        ---
        name: \(slug)
        title: \(slug)
        description: \(slug) 描述
        ---
        \(String(repeating: "事实句内容，", count: max(1, bodyChars / 5)))
        """
        return WikiBuilder.ExistingPage(markdown: markdown, description: "\(slug) 描述",
                                        sources: Set(sources))
    }

    /// 输出解析：容忍 JSON 前后杂文本；空 issues 判通过；无法解析返回 nil。
    func testParseIssues() {
        XCTAssertEqual(WikiVerifier.parseIssues("{\"issues\":[]}"), [])
        let wrapped = "说明文字 {\"issues\":[{\"type\":\"contradicted\",\"fact\":\"页称 X\",\"detail\":\"切片称 Y\"}]}"
        XCTAssertEqual(WikiVerifier.parseIssues(wrapped),
                       ["contradicted: 页称 X —— 切片称 Y"])
        XCTAssertNil(WikiVerifier.parseIssues("完全不是 JSON 的输出"))
        // 缺 fact/detail 的空条目被剔除。
        XCTAssertEqual(WikiVerifier.parseIssues(
            "{\"issues\":[{\"type\":\"x\"},{\"type\":\"y\",\"fact\":\"f\"}]}"),
            ["y: f"])
    }

    /// 分层抽样（小库全量）：8 页 → 最大 5 + 最小 5 去重后全抽；无来源页排除。
    func testVerifySamplesAllWhenSmall() async {
        var pages: [String: WikiBuilder.ExistingPage] = [:]
        for i in 0..<8 {
            pages["p\(i)"] = makePage("p\(i)", sources: ["书.md"], bodyChars: 60 + i * 40)
        }
        pages["no-source"] = makePage("no-source", sources: [], bodyChars: 5_000)
        let llm = WikiVerifier { _, _ in "{\"issues\":[]}" }
        let (summary, _) = await llm.verify(
            pages: pages,
            chunks: [KnowledgeGraphStore.ChunkListItem(id: "c1", text: "KV cache 量化正文。",
                                                       source: "书.md", heading: "")],
            randomSeed: 42)
        XCTAssertEqual(summary.sampledPages, 8)
        XCTAssertEqual(summary.verifiedPages, 8)
        XCTAssertEqual(summary.passPages, 8)
        XCTAssertFalse(summary.pages.contains { $0.slug == "no-source" }, "无来源页不参与")
    }

    /// 30 页 → 最大 5 + 最小 5 + 随机 10 = 20；两端必中；固定种子可复现；无重复。
    func testVerifyStratifiedSampling() async {
        var pages: [String: WikiBuilder.ExistingPage] = [:]
        for i in 0..<30 {
            pages["p\(i)"] = makePage("p\(i)", sources: ["书.md"], bodyChars: 60 + i * 40)
        }
        let llm = WikiVerifier { _, _ in "{\"issues\":[]}" }
        let chunks = [KnowledgeGraphStore.ChunkListItem(id: "c1", text: "正文。",
                                                        source: "书.md", heading: "")]
        let summary = await llm.verify(pages: pages, chunks: chunks, randomSeed: 42).0
        XCTAssertEqual(summary.sampledPages, 20)
        let slugs = summary.pages.map { $0.slug }
        XCTAssertEqual(Set(slugs).count, 20, "抽样不重复")
        for i in 25...29 { XCTAssertTrue(slugs.contains("p\(i)"), "最大页 p\(i) 必抽") }
        for i in 0...4 { XCTAssertTrue(slugs.contains("p\(i)"), "最小页 p\(i) 必抽") }
        let middleCount = slugs.filter { slug in
            (5...24).contains(Int(slug.dropFirst()) ?? -1)
        }.count
        XCTAssertEqual(middleCount, 10, "随机层恰好 10 页")
        let again = await llm.verify(pages: pages, chunks: chunks, randomSeed: 42).0
        XCTAssertEqual(Set(again.pages.map { $0.slug }), Set(slugs), "固定种子可复现")
    }

    /// 疑点页与无法解析页分别计入 issuePages / failedPages。
    func testVerifyRecordsIssuesAndFailures() async {
        let pages = ["bad": makePage("bad", sources: ["书.md"], bodyChars: 100)]
        var calls = 0
        let llm = WikiVerifier { _, _ in
            calls += 1
            return calls == 1
                ? "{\"issues\":[{\"type\":\"unverifiable\",\"fact\":\"页断言 42\",\"detail\":\"切片无此数值\"}]}"
                : "不是 JSON"
        }
        let (summary, _) = await llm.verify(pages: pages,
                                            chunks: [KnowledgeGraphStore.ChunkListItem(
                                                id: "c1", text: "正文。", source: "书.md",
                                                heading: "")])
        XCTAssertEqual(summary.issuePages, 1)
        XCTAssertEqual(summary.pages.first?.verdict, "issues")
        XCTAssertEqual(summary.pages.first?.issues.first, "unverifiable: 页断言 42 —— 切片无此数值")
        // 无法解析：unverified。
        let (failed, _) = await llm.verify(pages: ["bad2": makePage("bad2", sources: ["书.md"], bodyChars: 100)],
                                           chunks: [KnowledgeGraphStore.ChunkListItem(
                                               id: "c1", text: "正文。", source: "书.md", heading: "")])
        XCTAssertEqual(failed.failedPages, 1)
        XCTAssertEqual(failed.pages.first?.verdict, "unverified")
    }

    /// 页面来源在切片集中不存在 → 无法回验，不算失败调用。
    func testVerifySkipsPagesWithoutMatchingSlices() async {
        var llmCalls = 0
        let llm = WikiVerifier { _, _ in llmCalls += 1; return "{\"issues\":[]}" }
        let (summary, _) = await llm.verify(
            pages: ["lost": makePage("lost", sources: ["不存在的书.md"], bodyChars: 200)],
            chunks: [])
        XCTAssertEqual(summary.sampledPages, 1)
        XCTAssertEqual(summary.failedPages, 1)
        XCTAssertEqual(llmCalls, 0, "无切片不应发起 LLM 调用")
    }

    /// 修复 pass：疑点页 → 逐句修改指令（correct 生效替换 / fact 不存在跳过），
    /// 修复输出为「原 frontmatter + 机械替换后的正文」。
    func testVerifyRepairsIssuePages() async {
        var calls = 0
        let llm = WikiVerifier { _, _ in
            calls += 1
            return calls == 1
                ? "{\"issues\":[{\"type\":\"contradicted\",\"fact\":\"量化后需要 4GB 显存。\",\"detail\":\"切片称 8GB\"}]}"
                : "{\"edits\":[{\"fact\":\"量化后需要 4GB 显存。\",\"action\":\"correct\",\"replacement\":\"量化后需要 8GB 显存。\"},{\"fact\":\"正文里不存在的句子\",\"action\":\"correct\",\"replacement\":\"无效\"}]}"
        }
        let markdown = """
        ---
        name: kv-cache
        title: KV 缓存
        description: 缓存量化
        ---
        量化后需要 4GB 显存。
        """
        let pages = ["kv-cache": WikiBuilder.ExistingPage(markdown: markdown,
                                                          description: "缓存量化",
                                                          sources: Set(["书.md"]))]
        let chunks = [KnowledgeGraphStore.ChunkListItem(id: "c1", text: "量化后需要 8GB 显存。",
                                                        source: "书.md", heading: "")]
        let (summary, repairs) = await llm.verify(pages: pages, chunks: chunks,
                                                  repair: true)
        XCTAssertEqual(summary.issuePages, 1)
        XCTAssertEqual(repairs.count, 1)
        XCTAssertEqual(repairs[0].slug, "kv-cache")
        XCTAssertTrue(repairs[0].markdown.contains("需要 8GB 显存"), "生效的替换已应用")
        XCTAssertFalse(repairs[0].markdown.contains("4GB 显存"), "原句被替换")
        XCTAssertTrue(repairs[0].markdown.hasPrefix("---\nname: kv-cache"), "frontmatter 原样保留")
        XCTAssertEqual(repairs[0].sources, Set(["书.md"]))
        // repair: false（默认）不产生修复输出。
        calls = 0
        let (_, noRepairs) = await llm.verify(pages: pages, chunks: chunks)
        XCTAssertTrue(noRepairs.isEmpty)
    }

    /// 修复写回：丢事实拒写、正常写回（sources 并集 + 文件与字典同步）、
    /// 未知 slug 拒绝。
    func testWriteRepairedPage() throws {
        let dir = NSTemporaryDirectory() + "wiki-repair-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        var pages = ["kv-cache": makePage("kv-cache", sources: ["书.md"], bodyChars: 200)]
        try pages["kv-cache"]!.markdown.write(
            toFile: (pagesDir as NSString).appendingPathComponent("kv-cache.md"),
            atomically: true, encoding: .utf8)
        let fixed = """
        =====PAGE: kv-cache.md=====
        ---
        name: kv-cache
        title: KV 缓存
        description: 缓存量化
        ---
        \(String(repeating: "事实句内容，", count: 50))
        修正后的事实：量化后需要 8GB 显存。
        """
        XCTAssertTrue(WikiBuilder.writeRepairedPage(slug: "kv-cache", markdown: fixed,
                                                    sources: ["其他.md"],
                                                    pages: &pages, pagesDirectory: pagesDir))
        let onDisk = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("kv-cache.md"), encoding: .utf8)
        XCTAssertTrue(onDisk.contains("需要 8GB 显存"))
        XCTAssertTrue(onDisk.contains("sources: [\"书.md\", \"其他.md\"]"), "sources 取并集")
        XCTAssertEqual(pages["kv-cache"]!.sources, Set(["书.md", "其他.md"]))
        // 丢事实（新正文远短于旧文）拒写。
        let shrunken = "=====PAGE: kv-cache.md=====\n---\nname: kv-cache\n---\n太短"
        XCTAssertFalse(WikiBuilder.writeRepairedPage(slug: "kv-cache", markdown: shrunken,
                                                     sources: [], pages: &pages,
                                                     pagesDirectory: pagesDir))
        // 未知 slug 拒绝。
        XCTAssertFalse(WikiBuilder.writeRepairedPage(slug: "ghost", markdown: fixed,
                                                     sources: [], pages: &pages,
                                                     pagesDirectory: pagesDir))
    }

    /// Dreaming 抽检模式：.random(n) 纯随机抽样；固定种子可复现。
    func testRandomSamplingMode() async {
        var pages: [String: WikiBuilder.ExistingPage] = [:]
        for i in 0..<30 {
            pages["p\(i)"] = makePage("p\(i)", sources: ["书.md"], bodyChars: 60)
        }
        let llm = WikiVerifier { _, _ in "{\"issues\":[]}" }
        let chunks = [KnowledgeGraphStore.ChunkListItem(id: "c1", text: "正文。",
                                                        source: "书.md", heading: "")]
        let (first, _) = await llm.verify(pages: pages, chunks: chunks,
                                          randomSeed: 7, mode: .random(10))
        XCTAssertEqual(first.sampledPages, 10)
        let (second, _) = await llm.verify(pages: pages, chunks: chunks,
                                           randomSeed: 7, mode: .random(10))
        XCTAssertEqual(Set(first.pages.map { $0.slug }), Set(second.pages.map { $0.slug }),
                       "固定种子可复现")
    }

    /// 证据挑拣：与页正文词面相关的切片优先入选——预算装不下全部切片时，
    /// 首段背景切片不该挤掉含事实的相关切片。
    func testSourceSectionsRanksSlicesByRelevance() {
        let slices = [
            "本书是关于城市历史的通识读物，作者走访多地考察街道与社区。",
            "加尔各答切特拉贫民窟的居民用 Go Code 获得了正式地址。",
            "纽约市议会在 2018 年联合命名了 164 条街道。",
        ]
        let sections = WikiVerifier.sourceSections(
            sources: ["书.md"],
            slicesBySource: ["书.md": slices],
            pageBody: "加尔各答切特拉贫民窟 Go Code 正式地址",
            charBudget: 30)
        let joined = sections.joined()
        XCTAssertTrue(joined.contains("Go Code"), "相关切片入选")
        XCTAssertFalse(joined.contains("通识读物"), "无关背景切片被挤出预算")
    }

    /// 修复指令解析与机械应用：correct 全量替换、annotate 加待复核、
    /// fact 不存在跳过、非法指令剔除、keep 不动。
    func testParseAndApplyClaimEdits() {
        let output = """
        {"edits":[
          {"fact":"旧句 A","action":"correct","replacement":"新句 A"},
          {"fact":"旧句 A","action":"annotate"},
          {"fact":"旧句 B","action":"correct"},
          {"fact":"","action":"annotate"},
          {"fact":"旧句 C","action":"correct","replacement":""},
          {"fact":"旧句 D","action":"annotate"},
          {"fact":"旧句 E","action":"keep"},
          {"fact":"旧句 F","action":"frobnicate"}
        ]}
        """
        let edits = WikiVerifier.parseClaimEdits(output)
        // 重复 fact 去重、correct 缺 replacement 剔除、keep/frobnicate 保留不生效项；
        // 生效指令 3 条：A(correct)、A 之后的 D(annotate)、E(keep 不应用)。
        // 解析结果：A(correct)、D(annotate)、E(keep)。
        XCTAssertEqual(edits?.count, 3)
        XCTAssertEqual(edits?[0].action, "correct")
        XCTAssertEqual(edits?[0].replacement, "新句 A")
        XCTAssertEqual(edits?[1].action, "annotate")
        XCTAssertEqual(edits?[2].action, "keep")
        let body = "开头。旧句 A 中段。旧句 B 结尾。旧句 D 旧句 E。"
        let (edited, applied) = WikiVerifier.applyClaimEdits(body: body, edits: edits ?? [])
        XCTAssertEqual(applied, 2, "keep 不计入生效数")
        XCTAssertTrue(edited.contains("新句 A"))
        XCTAssertTrue(edited.contains("旧句 D（待复核）"))
        XCTAssertTrue(edited.contains("旧句 B"), "未标记内容原样保留")
        // fact 不在正文里 → 整条跳过。
        let (untouched, zero) = WikiVerifier.applyClaimEdits(
            body: body, edits: [WikiVerifier.ClaimEdit(fact: "不存在的句子", action: "correct",
                                                       replacement: "x")])
        XCTAssertEqual(untouched, body)
        XCTAssertEqual(zero, 0)
    }

    /// 疑点解析：同一事实只保留一条（去重）；超过单页上限截断。
    func testParseIssuesDedupsAndCaps() {
        let items = (0..<8).map { i in
            "{\"type\":\"unverifiable\",\"fact\":\"事实 \(i)\",\"detail\":\"d\(i)\"}"
        }.joined(separator: ",")
        let duplicated = "{\"issues\":[\(items),\(items)]}"
        let parsed = WikiVerifier.parseIssues(duplicated)
        XCTAssertEqual(parsed?.count, WikiVerifier.maxIssuesPerPage, "超出单页上限截断")
        XCTAssertTrue(parsed?.allSatisfy { !$0.isEmpty } ?? false)
        // 同一事实重复报只留一条。
        let two = WikiVerifier.parseIssues(
            "{\"issues\":[{\"type\":\"outdated\",\"fact\":\"同一事实\",\"detail\":\"a\"},"
                + "{\"type\":\"unverifiable\",\"fact\":\"同一事实\",\"detail\":\"b\"}]}")
        XCTAssertEqual(two?.count, 1)
        XCTAssertEqual(two?.first, "outdated: 同一事实 —— a", "保留首次出现")
    }

    /// 同意误报过滤：detail 大面积复述 fact 的 contradicted/outdated 被丢弃
    /// （4B 模型把「找到了一致证据」误标成矛盾）；真正给出不同值的疑点保留。
    func testParseIssuesFiltersAgreementMislabel() {
        let output = """
        {"issues":[
          {"type":"contradicted","fact":"团队把地图印在塑料布上","detail":"来源切片：最初，这个团队把地图印在塑料布上，上面印着编码"},
          {"type":"contradicted","fact":"页称需要 4GB 显存","detail":"切片称需要 8GB 显存"},
          {"type":"outdated","fact":"截至 2015 年已有 2300 所房屋","detail":"截至 2015 年已有 2300 所房屋分配编码"}
        ]}
        """
        let issues = WikiVerifier.parseIssues(output)
        XCTAssertEqual(issues?.count, 1)
        XCTAssertEqual(issues?.first, "contradicted: 页称需要 4GB 显存 —— 切片称需要 8GB 显存")
    }

    /// 修复兜底：LLM 修复输出无法解析时，机械为正文里逐字命中的
    /// unverifiable 事实加（待复核）；无法解析也计入修复产出。
    func testVerifyRepairFallsBackToMechanicalAnnotation() async {
        var calls = 0
        let llm = WikiVerifier { _, _ in
            calls += 1
            return calls == 1
                ? "{\"issues\":[{\"type\":\"unverifiable\",\"fact\":\"页面断言 42 个单位。\",\"detail\":\"切片无此数值\"}]}"
                : "完全不是 JSON 的修复输出"
        }
        let markdown = """
        ---
        name: kv-cache
        title: KV 缓存
        description: 缓存量化
        ---
        页面断言 42 个单位。
        """
        let pages = ["kv-cache": WikiBuilder.ExistingPage(markdown: markdown,
                                                          description: "缓存量化",
                                                          sources: Set(["书.md"]))]
        let chunks = [KnowledgeGraphStore.ChunkListItem(id: "c1", text: "正文。",
                                                        source: "书.md", heading: "")]
        let (summary, repairs) = await llm.verify(pages: pages, chunks: chunks, repair: true)
        XCTAssertEqual(summary.issuePages, 1)
        XCTAssertEqual(repairs.count, 1, "无法解析时退化为机械标注")
        XCTAssertTrue(repairs[0].markdown.contains("页面断言 42 个单位。（待复核）"))
        XCTAssertNil(summary.repairFailures, "兜底成功不算修复失败")
    }
}

// MARK: - 构建报告落盘

final class WikiBuildReportTests: XCTestCase {

    /// save → 解码往返一致；报告文件写在 wiki 目录根。
    func testReportRoundTrip() throws {
        let dir = NSTemporaryDirectory() + "wiki-report-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let report = WikiBuildReport(
            finishedAt: "2026-12-11T22:00:00Z", fingerprint: "chunks|3|ab12",
            indexPages: 14, batches: 4, failedBatches: 1, pagesWritten: 12,
            mergesApplied: 2, skippedShells: 3, loopTrimmedBatches: 1,
            truncatedBatches: 1, duplicateEmissions: 4,
            usedMainModelFallback: true,
            verify: WikiVerifySummary(
                sampledPages: 6, verifiedPages: 6, passPages: 5, issuePages: 1,
                failedPages: 0,
                pages: [WikiVerifyPageReport(slug: "p1", verdict: "issues",
                                             issues: ["contradicted: 页称 X —— 切片称 Y"])]))
        WikiBuildReport.save(report, wikiDirectory: dir)
        let path = (dir as NSString).appendingPathComponent("build-report.json")
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let decoded = try JSONDecoder().decode(WikiBuildReport.self, from: data)
        XCTAssertEqual(decoded, report)
    }
}

// MARK: - 缺口标记与解决（wiki-resolver 收缩实现）

final class WikiGapResolverTests: XCTestCase {

    private func makePage(_ slug: String, title: String, description: String,
                          sources: [String] = []) -> WikiBuilder.ExistingPage {
        let markdown = """
        ---
        name: \(slug)
        title: \(title)
        description: \(description)
        ---
        \(slug) 的实质正文内容，包含若干事实句。
        """
        return WikiBuilder.ExistingPage(markdown: markdown, description: description,
                                        sources: Set(sources))
    }

    /// 缺口段剥离：有标记时页面文本与问题分开；无标记原样返回；
    /// `-` 前缀剥离、短残行过滤、单批上限 5 条。
    func testSplitGaps() {
        let output = """
        =====PAGE: a.md=====
        正文
        =====GAPS=====
        - 公司 X 的注册资本是多少？
        * 谁持有优先股？
        - 太短
        - 问题三：董事会成员有谁？
        - 问题四：什么时候上市？
        - 问题五：审计机构是谁？
        - 问题六：不该被收录，超出上限
        """
        let (pagesText, questions) = WikiBuilder.splitGaps(output)
        XCTAssertTrue(pagesText.contains("=====PAGE: a.md====="))
        XCTAssertFalse(pagesText.contains("GAPS"))
        XCTAssertEqual(questions.count, 5, "单批硬上限 5 条")
        XCTAssertEqual(questions.first, "公司 X 的注册资本是多少？")
        XCTAssertFalse(questions.contains("太短"), "短残行被过滤")
        let noMarker = WikiBuilder.splitGaps("=====PAGE: a.md=====\n正文")
        XCTAssertEqual(noMarker.questions, [])
        XCTAssertEqual(noMarker.pagesText, "=====PAGE: a.md=====\n正文")
    }

    /// 抽取 SOP 必须携带缺口标记段（否则模型不会输出 GAPS，resolver 永远空转）。
    func testSystemPromptCarriesGapsSection() {
        let prompt = WikiBuilder.extractionSystemPrompt()
        XCTAssertTrue(prompt.contains(WikiBuilder.gapsMarker))
        XCTAssertTrue(prompt.contains("缺口标记"))
        XCTAssertTrue(prompt.contains("最多 5 条"))
    }

    /// 取证排序：CJK 单字成词、拉丁 ≥2 字符成词；按出现次数降序；零分不出现在候选里。
    func testRankEvidence() {
        let chunks = [
            KnowledgeGraphStore.ChunkListItem(id: "c1", text: "KV cache 量化后需要 8GB 显存。",
                                              source: "gpu.md", heading: ""),
            KnowledgeGraphStore.ChunkListItem(id: "c2", text: "硬盘转速与接口协议。",
                                              source: "disk.md", heading: ""),
            KnowledgeGraphStore.ChunkListItem(id: "c3", text: "KV cache 需要 8GB 显存，另有 4GB 备用显存。",
                                              source: "gpu2.md", heading: ""),
        ]
        let ranked = WikiResolver.rankEvidence(question: "KV cache 需要多少显存？", chunks: chunks)
        XCTAssertEqual(ranked.map { $0.source }, ["gpu2.md", "gpu.md"], "c3 命中更多关键词")
        XCTAssertFalse(ranked.contains { $0.source == "disk.md" })
        XCTAssertTrue(WikiResolver.rankEvidence(question: "？？", chunks: chunks).isEmpty,
                      "无有效关键词不给候选")
    }

    /// 页面匹配：命中 slug/标题才落页（≥2 分），仅描述命中（1 分）不匹配。
    func testMatchPage() {
        let pages = [
            "kv-cache": makePage("kv-cache", title: "KV 缓存", description: "缓存量化与显存"),
            "gpu": makePage("gpu", title: "显卡", description: "显存带宽"),
        ]
        XCTAssertEqual(WikiResolver.matchPage(question: "KV cache 量化占多少显存？", pages: pages),
                       "kv-cache", "slug 命中 kv/cache")
        XCTAssertNil(WikiResolver.matchPage(question: "月球半径是多少？", pages: pages))
        // 仅描述命中（1 分）不落页。
        let onlyDesc = ["gpu": makePage("gpu", title: "显卡", description: "显存带宽")]
        XCTAssertNil(WikiResolver.matchPage(question: "显存", pages: onlyDesc))
    }

    /// 答案解析：UNRESOLVABLE → nil；引号剥离；空白 → nil。
    func testParseAnswer() {
        XCTAssertNil(WikiResolver.parseAnswer("UNRESOLVABLE"))
        XCTAssertNil(WikiResolver.parseAnswer("  "))
        XCTAssertEqual(WikiResolver.parseAnswer("\"需要 8GB 显存（来源：gpu.md）\""),
                       "需要 8GB 显存（来源：gpu.md）")
        let long = String(repeating: "长", count: 400)
        XCTAssertEqual(WikiResolver.parseAnswer(long)?.count, 300, "答案封顶 300 字符")
    }

    /// 解决流程：有候选切片且可作答 → answered + 落页匹配；无候选切片直接判
    /// 不可解（不发起 LLM 调用）。
    func testResolveFlow() async {
        var calls = 0
        let llm = WikiResolver { _, _ in
            calls += 1
            return "需要 8GB 显存（来源：gpu.md）。"
        }
        let chunks = [KnowledgeGraphStore.ChunkListItem(
            id: "c1", text: "KV cache 量化后需要 8GB 显存。", source: "gpu.md", heading: "")]
        let pages = ["kv-cache": makePage("kv-cache", title: "KV 缓存",
                                          description: "缓存量化", sources: ["gpu.md"])]
        let outcomes = await llm.resolve(
            gaps: [WikiGap(question: "KV cache 量化后需要多少显存？",
                           sources: ["gpu.md"]),
                   WikiGap(question: "月球背面有什么？", sources: ["gpu.md"])],
            chunks: chunks, pages: pages)
        XCTAssertEqual(calls, 1, "无候选切片的缺口不应发起调用")
        XCTAssertEqual(outcomes.count, 2)
        XCTAssertEqual(outcomes[0].verdict, "answered")
        XCTAssertEqual(outcomes[0].targetPage, "kv-cache")
        XCTAssertEqual(outcomes[0].evidenceSource, "gpu.md")
        XCTAssertEqual(outcomes[1].verdict, "unresolvable")
    }

    /// 联网查证：本地无候选切片 → 检索网页 → 依据摘要作答，结论带网页来源；
    /// 本地切片能答时绝不联网。
    func testResolveWebFallback() async {
        let capture = WebCapture()
        let hits = [WikiResolver.WebHit(title: "KV cache 显存占用",
                                        url: "https://example.com/kv",
                                        snippet: "量化后约 8GB。")]
        let resolver = WikiResolver(webSearch: { query in
            capture.queries.append(query)
            return hits
        }, generate: { _, _ in "量化后约 8GB（来源：https://example.com/kv）。" })
        let pages = ["kv-cache": makePage("kv-cache", title: "KV 缓存",
                                          description: "缓存量化", sources: ["gpu.md"])]
        let outcomes = await resolver.resolve(
            gaps: [WikiGap(question: "KV cache 量化后占多少显存？", sources: ["gpu.md"])],
            chunks: [], pages: pages)
        XCTAssertEqual(capture.queries.count, 1, "本地答不了才联网")
        XCTAssertEqual(outcomes.count, 1)
        XCTAssertEqual(outcomes[0].verdict, "answered")
        XCTAssertEqual(outcomes[0].webSources, ["https://example.com/kv"])
        XCTAssertTrue(outcomes[0].isWebSourced)
        XCTAssertEqual(outcomes[0].targetPage, "kv-cache")

        // 本地切片能答：不触发联网。
        let local = WikiResolver(webSearch: { _ in
            capture.webCalls += 1
            return []
        }, generate: { _, _ in "需要 8GB 显存。" })
        let localOutcomes = await local.resolve(
            gaps: [WikiGap(question: "KV cache 量化后需要多少显存？", sources: ["gpu.md"])],
            chunks: [KnowledgeGraphStore.ChunkListItem(
                id: "c1", text: "KV cache 量化后需要 8GB 显存。", source: "gpu.md", heading: "")],
            pages: pages)
        XCTAssertEqual(capture.webCalls, 0, "本地切片能答就不联网")
        XCTAssertEqual(localOutcomes[0].verdict, "answered")
        XCTAssertFalse(localOutcomes[0].isWebSourced)
    }

    /// 联网查证：检索无结果 / 仍判 UNRESOLVABLE 时保持不可解（不写假事实）。
    func testResolveWebFallbackWithoutEvidence() async {
        let empty = WikiResolver(webSearch: { _ in [] },
                                 generate: { _, _ in "不应被调用" })
        let noHit = await empty.resolve(
            gaps: [WikiGap(question: "月球背面有什么？", sources: ["gpu.md"])],
            chunks: [], pages: [:])
        XCTAssertEqual(noHit[0].verdict, "unresolvable")

        let unresolvable = WikiResolver(webSearch: { _ in
            [WikiResolver.WebHit(title: "t", url: "https://a.com/x", snippet: "无关内容")]
        }, generate: { _, _ in "UNRESOLVABLE" })
        let stillOpen = await unresolvable.resolve(
            gaps: [WikiGap(question: "月球背面有什么？", sources: ["gpu.md"])],
            chunks: [], pages: [:])
        XCTAssertEqual(stillOpen[0].verdict, "unresolvable")
        XCTAssertFalse(stillOpen[0].isWebSourced)
    }

    /// web_scan 抓取的正文摘录进入查证证据（检索摘要过短时的主要依据）。
    func testResolveWebUsesPageText() async {
        var sent = ""
        let resolver = WikiResolver(webSearch: { _ in
            [WikiResolver.WebHit(title: "KV cache 量化",
                                 url: "https://a.com/x",
                                 snippet: "短摘要",
                                 pageText: "正文摘录：量化后占用 8GB 显存。")]
        }, generate: { messages, _ in
            sent = messages.last?.content ?? ""
            return "约 8GB（来源：https://a.com/x）。"
        })
        let outcomes = await resolver.resolve(
            gaps: [WikiGap(question: "量化占用多少显存？", sources: [])],
            chunks: [], pages: [:])
        XCTAssertTrue(sent.contains("网页正文摘录"), "正文摘录应下发")
        XCTAssertTrue(sent.contains("量化后占用 8GB 显存"))
        XCTAssertTrue(sent.contains("URL：https://a.com/x"))
        XCTAssertEqual(outcomes[0].verdict, "answered")
        XCTAssertEqual(outcomes[0].webSources, ["https://a.com/x"])
    }

    /// 查询清洗与主机白名单（纯函数）。
    func testWebQueryAndHostFilter() {
        XCTAssertEqual(WikiResolver.webQuery(from: "  甲\n\n乙  丙  "), "甲 乙 丙")
        XCTAssertEqual(WikiResolver.webQuery(from: String(repeating: "长", count: 300)).count,
                       WikiResolver.webQueryCharLimit)
        let hits = [WikiResolver.WebHit(title: "sec", url: "https://www.sec.gov/x", snippet: ""),
                    WikiResolver.WebHit(title: "blog", url: "https://blog.example.com/y", snippet: ""),
                    WikiResolver.WebHit(title: "bad", url: "not-a-url", snippet: "")]
        XCTAssertEqual(WikiResolver.filterWebHits(hits, allowedHosts: []).count, 3,
                       "空白名单不限制")
        XCTAssertEqual(WikiResolver.filterWebHits(hits, allowedHosts: ["sec.gov"]).map(\.title),
                       ["sec"], "子域名命中后缀")
        XCTAssertEqual(WikiResolver.filterWebHits(hits, allowedHosts: ["example.com"]).map(\.title),
                       ["blog"])
        XCTAssertTrue(WikiResolver.filterWebHits(hits, allowedHosts: ["nowhere.org"]).isEmpty)
        // 系统提示必须要求标注 URL、禁止编造。
        let prompt = WikiResolver.webSystemPrompt()
        XCTAssertTrue(prompt.contains("来源 URL"))
        XCTAssertTrue(prompt.contains("UNRESOLVABLE"))
        XCTAssertTrue(prompt.contains("不使用你自己的记忆"))
    }

    /// 网络结论写入词条页时标注「网络来源 + 未经本地文档核实」。
    func testAppendWebGapAnswerMarksSource() throws {
        let dir = NSTemporaryDirectory() + "wiki-webgap-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        var pages = ["kv-cache": makePage("kv-cache", title: "KV 缓存",
                                          description: "缓存量化", sources: ["gpu.md"])]
        let outcome = WikiResolver.GapOutcome(
            question: "量化后占多少显存？", sources: ["gpu.md"], verdict: "answered",
            answer: "约 8GB。", evidenceSource: "https://example.com/kv",
            targetPage: "kv-cache", webSources: ["https://example.com/kv"])
        WikiBuilder.appendGapAnswers(outcomes: [outcome], pages: &pages,
                                     pagesDirectory: pagesDir)
        let content = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("kv-cache.md"), encoding: .utf8)
        XCTAssertTrue(content.contains("网络来源：https://example.com/kv"))
        XCTAssertTrue(content.contains("未经本地文档核实"))
        // escalations 里同样标注。
        var all = pages
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: [],
                                     outcomes: [outcome], pages: &all)
        let escalations = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("escalations.md"), encoding: .utf8)
        XCTAssertTrue(escalations.contains("网络来源：https://example.com/kv"))
        XCTAssertTrue(escalations.contains("采纳前请复核"))
    }

    /// 已回答缺口机械追加「缺口补全」段（文件与内存字典同步）；无匹配页不写。
    func testAppendGapAnswers() throws {
        let dir = NSTemporaryDirectory() + "wiki-gaps-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        var pages = ["kv-cache": makePage("kv-cache", title: "KV 缓存", description: "缓存量化")]
        let pagePath = (pagesDir as NSString).appendingPathComponent("kv-cache.md")
        try pages["kv-cache"]!.markdown.write(toFile: pagePath, atomically: true,
                                              encoding: .utf8)
        let outcomes = [
            WikiResolver.GapOutcome(question: "KV cache 量化后需要多少显存？",
                                    sources: ["gpu.md"], verdict: "answered",
                                    answer: "需要 8GB 显存。", evidenceSource: "gpu.md",
                                    targetPage: "kv-cache"),
            WikiResolver.GapOutcome(question: "月球背面有什么？", sources: [],
                                    verdict: "unresolvable", answer: nil,
                                    evidenceSource: nil, targetPage: nil),
        ]
        WikiBuilder.appendGapAnswers(outcomes: outcomes, pages: &pages,
                                     pagesDirectory: pagesDir)
        let content = try String(contentsOfFile: pagePath, encoding: .utf8)
        XCTAssertTrue(content.contains("## 缺口补全（resolver）"))
        XCTAssertTrue(content.contains("需要 8GB 显存。（来源：gpu.md）"))
        XCTAssertTrue(pages["kv-cache"]!.markdown.contains("缺口补全"))
        // 目录里不存在的页不写。
        let ghost = [WikiResolver.GapOutcome(question: "Q", sources: [], verdict: "answered",
                                             answer: "A", evidenceSource: "s.md",
                                             targetPage: "ghost")]
        WikiBuilder.appendGapAnswers(outcomes: ghost, pages: &pages, pagesDirectory: pagesDir)
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: (pagesDir as NSString).appendingPathComponent("ghost.md")))
    }

    /// 疑点聚合页：质检矛盾排最前；未决缺口带来源；已补全带落页双链；
    /// 全空时写占位文案；页面登记进 pages 字典供索引。
    func testWriteEscalations() throws {
        let dir = NSTemporaryDirectory() + "wiki-esc-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        var pages: [String: WikiBuilder.ExistingPage] = [:]
        let verifyPages = [
            WikiVerifyPageReport(slug: "unver-page", verdict: "issues",
                                 issues: ["unverifiable: 页断言 42 —— 切片无此数值"]),
            WikiVerifyPageReport(slug: "contra-page", verdict: "issues",
                                 issues: ["contradicted: 页称 X —— 切片称 Y"]),
        ]
        let outcomes = [
            WikiResolver.GapOutcome(question: "董事会成员有谁？", sources: ["治理.md"],
                                    verdict: "unresolvable", answer: nil,
                                    evidenceSource: nil, targetPage: nil),
            WikiResolver.GapOutcome(question: "显存占用？", sources: ["gpu.md"],
                                    verdict: "answered", answer: "8GB。",
                                    evidenceSource: "gpu.md", targetPage: "kv-cache"),
        ]
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: verifyPages,
                                     outcomes: outcomes, pages: &pages)
        let content = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("escalations.md"), encoding: .utf8)
        let contra = content.range(of: "contradicted: 页称 X")!
        let unver = content.range(of: "unverifiable: 页断言 42")!
        // 带标题前缀匹配，避免命中页面 frontmatter 描述里的同词。
        let unresolved = content.range(of: "## 未决缺口")!
        let resolved = content.range(of: "## 已补全缺口")!
        XCTAssertLessThan(contra.lowerBound, unver.lowerBound, "矛盾排在无依据之前")
        XCTAssertLessThan(unver.lowerBound, unresolved.lowerBound)
        XCTAssertLessThan(unresolved.lowerBound, resolved.lowerBound)
        XCTAssertTrue(content.contains("相关来源：治理.md"))
        XCTAssertTrue(content.contains("已并入 [[kv-cache]]"))
        XCTAssertNotNil(pages[WikiBuilder.escalationsSlug], "聚合页登记进词条字典")
        // 全空 → 占位文案。
        var empty: [String: WikiBuilder.ExistingPage] = [:]
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: [],
                                     outcomes: [], pages: &empty)
        let placeholder = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("escalations.md"), encoding: .utf8)
        XCTAssertTrue(placeholder.contains("未发现疑点"))
    }

    /// _index.md 顶部「从哪开始」：escalations 红旗入口 + 按被引用次数选出的
    /// 枢纽词条（参考实现 organizer 的阅读起点要求）。
    func testIndexStartsWithHubMap() throws {
        func linked(_ slug: String, links: [String]) -> WikiBuilder.ExistingPage {
            let body = links.map { "参见 [[\($0)]]。" }.joined(separator: "\n")
            let markdown = """
            ---
            name: \(slug)
            title: \(slug)标题
            description: \(slug)描述
            tags: [主题]
            ---
            \(body)
            """
            return WikiBuilder.ExistingPage(markdown: markdown, description: "\(slug)描述")
        }
        let pages = [
            "hub": linked("hub", links: []),
            "a": linked("a", links: ["hub"]),
            "b": linked("b", links: ["hub"]),
            "c": linked("c", links: ["a"]),
            WikiBuilder.escalationsSlug: linked(WikiBuilder.escalationsSlug, links: []),
        ]
        let dir = NSTemporaryDirectory() + "wiki-index-hub-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        WikiBuilder.writeIndex(pages: pages, wikiDirectory: dir)
        let index = try String(contentsOfFile: (dir as NSString)
            .appendingPathComponent("_index.md"), encoding: .utf8)
        let start = index.range(of: "## 从哪开始")!
        let firstDomain = index.range(of: "## 主题")!
        XCTAssertLessThan(start.lowerBound, firstDomain.lowerBound, "导航图在分组之前")
        XCTAssertTrue(index.contains("[[escalations]] — 内容冲突与知识盲区清单"))
        // hub 被 a、b 引用（2 次），应排在枢纽首位；a 被 c 引用，列其后。
        let hubRange = index.range(of: "枢纽词条")!
        let hubLineEnd = index.range(of: "\n", range: hubRange.upperBound..<index.endIndex)!
        let hubLine = String(index[hubRange.lowerBound..<hubLineEnd.lowerBound])
        XCTAssertTrue(hubLine.contains("[[hub]]"))
        XCTAssertLessThan(hubLine.range(of: "[[hub]]")!.lowerBound,
                          hubLine.range(of: "[[a]]")!.lowerBound, "按被引用次数降序")
        XCTAssertFalse(hubLine.contains("[[c]]"), "零引用词条不进枢纽列表")
    }

    /// escalations.md 汇总词条内的 CONFLICT 行（内容层红旗），且不把自身计入。
    func testEscalationsAggregatesConflicts() throws {
        let dir = NSTemporaryDirectory() + "wiki-esc-cf-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let body = """
        ---
        name: price
        title: 价格
        description: 交易价格
        ---
        - 成交价为 46.50 美元。
        - CONFLICT: 年报说 46.50 美元；董事会纪要说 47.00 美元。
        """
        var pages: [String: WikiBuilder.ExistingPage] = [
            "price": WikiBuilder.ExistingPage(markdown: body, description: "交易价格"),
        ]
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: [],
                                     outcomes: [], pages: &pages)
        let content = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("escalations.md"), encoding: .utf8)
        XCTAssertTrue(content.contains("## 内容冲突（词条内 CONFLICT 标记）"))
        XCTAssertTrue(content.contains("[price.md] - CONFLICT: 年报说 46.50 美元"))
        // 二次写入：escalations 自身含 CONFLICT 字样也不应被自我汇总。
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: [],
                                     outcomes: [], pages: &pages)
        let second = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("escalations.md"), encoding: .utf8)
        XCTAssertFalse(second.contains("[escalations.md]"), "红旗索引不自我收录")
    }

    /// 批次失败 → 红旗页顶部声明构建不完整，防止把「wiki 未提及」当成
    /// 「来源没有该内容」。
    func testEscalationsMarksIncompleteBuild() throws {
        let dir = NSTemporaryDirectory() + "wiki-esc-inc-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        var pages: [String: WikiBuilder.ExistingPage] = [:]
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: [],
                                     outcomes: [], failedBatches: 2, pages: &pages)
        let content = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("escalations.md"), encoding: .utf8)
        XCTAssertTrue(content.contains("## 构建完整性（本次构建不完整）"))
        XCTAssertTrue(content.contains("有 2 个批次未成功抽取"))
        XCTAssertTrue(content.contains("不要因 wiki 未提及就断言来源没有"))
        // 无失败批：不出现该段。
        var full: [String: WikiBuilder.ExistingPage] = [:]
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: [],
                                     outcomes: [], pages: &full)
        let fullContent = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("escalations.md"), encoding: .utf8)
        XCTAssertFalse(fullContent.contains("构建完整性"))
    }

    /// 文档路径含中文顿号：sources 必须原样往返（真机验证发现被拆成多段，
    /// 导致溯源污染与「同书相关」判断失效）。
    func testSourcesWithEnumerationCommaRoundTrip() {
        let path1 = "/docs/地址的故事：地址簿里隐藏的身份、种族、财富与权力密码.pdf"
        let path2 = "/docs/另一本,带逗号的书.pdf"
        let page = WikiBuilder.ParsedPage(slug: "x",
                                          markdown: "---\nname: x\ntitle: X\ndescription: 描述\n---\n"
                                              + "这是一条足够长的正文事实句，用于通过空壳判定。",
                                          description: "描述")
        let markdown = WikiBuilder.assembleMarkdown(slug: "x", page: page,
                                                    sources: [path1, path2])
        XCTAssertTrue(markdown.contains("\"\(path1)\""), "路径必须整体加引号：\(markdown)")
        let (frontmatter, _) = WikiPageParser.splitFrontmatter(markdown)
        XCTAssertEqual(Set(WikiBuilder.parseSources(fromFrontmatter: frontmatter)),
                       Set([path1, path2]), "引号内顿号/逗号不得被切分")
        // 旧格式（无引号）仍按列表分隔符切分，保持向后兼容。
        XCTAssertEqual(WikiBuilder.splitQuotedList("[a.pdf, b.pdf]"), ["a.pdf", "b.pdf"])
        XCTAssertEqual(WikiBuilder.parseSources(fromFrontmatter: ["sources: [a.md, b.md]"]),
                       ["a.md", "b.md"])
    }

    /// 影条页（escalations）只收「两侧并列」的 CONFLICT 行：模型偶发写出
    /// 残缺的元评论（如「CONFLICT: 已有词条 xxx 描述中未包含」），不进红旗清单。
    func testEscalationsSkipsMalformedConflicts() throws {
        let dir = NSTemporaryDirectory() + "wiki-esc-mf-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let body = """
        ---
        name: a
        title: A
        description: 甲
        ---
        - 真实冲突：CONFLICT: 年报说 46.50 美元；董事会纪要说 47.00 美元。
        - CONFLICT: 已有词条 `a` 描述中未包含
        """
        var pages: [String: WikiBuilder.ExistingPage] = [
            "a": WikiBuilder.ExistingPage(markdown: body, description: "甲"),
        ]
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: [],
                                     outcomes: [], pages: &pages)
        let content = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("escalations.md"), encoding: .utf8)
        XCTAssertTrue(content.contains("年报说 46.50 美元"))
        XCTAssertFalse(content.contains("描述中未包含"), "残缺行不进红旗清单")
    }

    /// 复写度量：照抄（覆盖高新增低）命中、真增量（新增多）不命中、
    /// 无关内容不命中。
    func testCopyMetricsAndNearDuplicate() {
        let old = "加尔各答的贫民窟缺乏街道地址，居民难以获得公共服务。组织用 GoCode 标记房屋。"
        // 照抄：原文轻微改写（删几个字）。
        let copy = "加尔各答的贫民窟缺乏街道地址，居民难以获得公共服务。组织用 GoCode 标记房。"
        XCTAssertTrue(WikiBuilder.isNearDuplicate(oldBody: old, newBody: copy))
        // 真增量：追加大量新事实。
        let enriched = old + "谷歌后来与该组织合作，采用经纬度编码系统，学生志愿者进行人口普查。"
        XCTAssertFalse(WikiBuilder.isNearDuplicate(oldBody: old, newBody: enriched))
        // 完全不同的内容。
        XCTAssertFalse(WikiBuilder.isNearDuplicate(oldBody: old, newBody: "约翰·斯诺绘制霍乱地图。"))
        let metrics = WikiBuilder.copyMetrics(oldBody: old, newBody: copy)
        XCTAssertGreaterThan(metrics.coverage, 0.85)
        XCTAssertLessThan(metrics.novelty, 0.15)
    }

    /// 跨 slug 近复写：真机里 address-history / address-system 换了名字但
    /// 内容 95% 重叠，旧护栏只比同 slug 漏过。验证新判定能抓到这类变体页。
    func testNearDuplicateSlugAcrossDifferentSlugs() {
        let base = """
        西弗吉尼亚州麦克道尔县部分居民无街道地址，依赖乡村路线号码或口头指引，
        导致急救人员难以定位。政府与威瑞森公司和解协议中，1500 万美元用于将
        居民位置映射到地图上。街道名称与种族、财富关联，伦敦黑小子巷反映奴隶
        贸易历史。印度加尔各答贫民窟居民通过组织获得街道地址，以获取信贷、
        投票权及市场接入。万国邮政联盟认为地址是帮助摆脱贫困的廉价工具。
        """
        // 换 slug、改少量措辞（仅数处词替换，bigram novelty ≈ 0.05，与真机
        // 观测一致）。护栏刻意不抓重度改写（避免误伤真正的新页），所以这里的
        // 变体必须保持 95% 照搬。
        let variant = """
        西弗吉尼亚州麦克道尔县部分居民无街道地址，依赖乡村路线号码或口头指引，
        导致急救人员难以定位。政府与威瑞森公司和解协议中，1500 万美元用于把
        居民位置标上地图。街道名称与种族、财富关联，伦敦黑小子巷反映奴隶
        贸易历史。印度加尔各答贫民窟居民通过组织获得街道地址，以获取信贷、
        投票权和市场接入。万国邮政联盟认为地址是帮助摆脱贫困的廉价工具。
        """
        let pages = ["address-history": WikiBuilder.ExistingPage(
            markdown: "---\nname: address-history\n---\n" + base,
            description: "", sources: [], sourceChunks: [])]
        XCTAssertEqual(WikiBuilder.nearDuplicateSlug(newBody: variant, in: pages),
                       "address-history")
        // 真正的新主题不该被误判。
        XCTAssertNil(WikiBuilder.nearDuplicateSlug(
            newBody: "约翰·斯诺用房屋编号追踪伦敦霍乱传播路径，绘制了著名的分布图。",
            in: pages))
    }

    /// 相关词条注入必须词面真相关：单一来源文档下，与本批切片无关的
    /// 已有页不下发原文（防小模型照抄注入内容复写）。
    /// 清单排序按词面相关度：真相关词条排最前（命名一致性与去重最相关），
    /// 无关词条靠后；任何词条都不注入整页正文。
    func testRelatedListingOrderRequiresTermOverlap() {
        let batch = [KnowledgeGraphStore.ChunkListItem(
            id: "c1", text: "约翰·斯诺在布罗德街绘制霍乱死亡病例地图，确定水泵是源头。",
            source: "book.md", heading: "")]
        let existing = [
            "snow": makePage("snow", title: "约翰·斯诺与霍乱", description: "流行病学调查",
                             sources: ["book.md"]),
            "kalcutta": makePage("kalcutta", title: "加尔各答贫民窟地址系统",
                                 description: "贫民窟缺乏街道地址", sources: ["book.md"]),
        ]
        let messages = WikiBuilder.extractionMessages(batch: batch, existing: existing)
        let user = messages.last?.content ?? ""
        let snowLine = user.range(of: "- snow — ")!
        let kalcuttaLine = user.range(of: "- kalcutta — ")!
        XCTAssertLessThan(snowLine.lowerBound, kalcuttaLine.lowerBound,
                          "词面相关的词条排在清单最前（追加目标）")
        XCTAssertFalse(user.contains("流行病学调查的实质正文"),
                       "任何词条都不注入整页正文")
    }
}

// MARK: - 批次级断点续跑

final class WikiResumeTests: XCTestCase {

    private func chunk(_ id: String, source: String, text: String) -> KnowledgeGraphStore.ChunkListItem {
        KnowledgeGraphStore.ChunkListItem(id: id, text: text, source: source, heading: "")
    }

    private func pageOutput(_ name: String) -> String {
        "=====PAGE: \(name)=====\n---\nname: \(name)\ntitle: \(name)\ndescription: 词条\n---\n正文"
    }

    /// 中断后续跑：同指纹跳过已完成前缀（不再重复调用），跳过的批次词条保留。
    func testResumeSkipsCompletedPrefixAfterCancel() async throws {
        let dir = NSTemporaryDirectory() + "wiki-resume-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }

        // 三个不同来源 → makeBatches 切成 3 批。
        let chunks = [
            chunk("c1", source: "a.md", text: "阿尔法正文"),
            chunk("c2", source: "b.md", text: "贝塔正文"),
            chunk("c3", source: "c.md", text: "伽马正文"),
        ]
        let outputs = ["alpha", "beta", "gamma"]
        var calls = 0
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            let name = outputs[min(calls, outputs.count - 1)]
            calls += 1
            return Self.pageOutputText(name)
        }

        // 取消在第 3 次检查（第 3 批边界）生效：第 1、2 批完整落盘。
        var checks = 0
        let firstStats = await builder.build(
            sourceChunks: chunks,
            resumeFingerprint: "fp-1",
            roundsPerBatch: 1,
            shouldCancel: { checks += 1; return checks >= 3 },
            log: nil)
        XCTAssertEqual(firstStats.batches, 2)
        let checkpoint = WikiBuilder.loadCheckpoint(wikiDirectory: dir)
        XCTAssertEqual(checkpoint?.completedBatches, 2)
        XCTAssertEqual(checkpoint?.fingerprint, "fp-1")

        // 续跑：同指纹 → 跳过前 2 批，只补跑第 3 批（LLM 累计 3 次调用）。
        let resumeStats = await builder.build(sourceChunks: chunks,
                                              resumeFingerprint: "fp-1",
                                              roundsPerBatch: 1,
                                              log: nil)
        XCTAssertEqual(calls, 3, "续跑只应补跑未完成的批次（第 3 批）")
        XCTAssertEqual(resumeStats.batches, 1)
        let pages = WikiBuilder.loadExistingPages(
            in: (dir as NSString).appendingPathComponent("pages"))
        XCTAssertEqual(Set(pages.keys), ["alpha", "beta", "gamma"],
                       "三批词条最终都应落盘")
        let resumedCheckpoint = WikiBuilder.loadCheckpoint(wikiDirectory: dir)
        XCTAssertEqual(resumedCheckpoint?.completedBatches, 3)
    }

    /// 指纹变化（同步新增文档）→ 检查点失效，全量重跑。
    func testFingerprintChangeInvalidatesCheckpoint() async throws {
        let dir = NSTemporaryDirectory() + "wiki-resume-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        WikiBuilder.saveCheckpoint(fingerprint: "fp-old", batchCount: 3,
                                   completedBatches: 2, wikiDirectory: dir)
        var calls = 0
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            calls += 1
            return Self.pageOutputText("alpha")
        }
        let chunks = [
            chunk("c1", source: "a.md", text: "阿尔法正文"),
            chunk("c2", source: "b.md", text: "贝塔正文"),
            chunk("c3", source: "c.md", text: "伽马正文"),
        ]
        let stats = await builder.build(sourceChunks: chunks,
                                        resumeFingerprint: "fp-new",
                                        roundsPerBatch: 1,
                                        log: nil)
        XCTAssertEqual(stats.batches, 3, "指纹不一致应全量重跑")
        XCTAssertEqual(calls, 3)
        let checkpoint = WikiBuilder.loadCheckpoint(wikiDirectory: dir)
        XCTAssertEqual(checkpoint?.fingerprint, "fp-new", "检查点应随新一轮构建刷新")
        XCTAssertEqual(checkpoint?.completedBatches, 3)
    }

    /// 检查点显示全部批次已完成 → 直接返回，不重复调用。
    func testAllCompletedCheckpointShortCircuits() async throws {
        let dir = NSTemporaryDirectory() + "wiki-resume-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        WikiBuilder.saveCheckpoint(fingerprint: "fp-1", batchCount: 2,
                                   completedBatches: 2, wikiDirectory: dir)
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            XCTFail("全部批次已完成时不应再调用 LLM")
            return ""
        }
        let chunks = [chunk("c1", source: "a.md", text: "阿尔法正文"),
                      chunk("c2", source: "b.md", text: "贝塔正文")]
        let stats = await builder.build(sourceChunks: chunks,
                                        resumeFingerprint: "fp-1",
                                        log: nil)
        XCTAssertEqual(stats.batches, 0)
        XCTAssertEqual(stats.pagesWritten, 0)
    }

    private static func pageOutputText(_ name: String) -> String {
        // 正文需超过空壳判定阈值（40 字符），否则会被质量护栏拒写；
        // 正文按词条名区分，避免被跨 slug 近复写护栏（novelty < 0.15）拒写。
        "=====PAGE: \(name)=====\n---\nname: \(name)\ntitle: \(name)\ndescription: 词条\n---\n"
            + String(repeating: "\(name)的独有事实句，", count: 8)
    }
}

// MARK: - 质量护栏（复读循环 / 空壳 / 截断 / 覆写保护 / 来源溯源）

final class WikiQualityGuardTests: XCTestCase {

    private func makeTempWikiDir(_ pages: [String: String]) -> String {
        let dir = NSTemporaryDirectory() + "wiki-guard-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try? FileManager.default.createDirectory(atPath: pagesDir,
                                                 withIntermediateDirectories: true)
        for (slug, markdown) in pages {
            try? markdown.write(
                toFile: (pagesDir as NSString).appendingPathComponent("\(slug).md"),
                atomically: true, encoding: .utf8)
        }
        return dir
    }

    private func page(_ name: String, description: String, body: String) -> String {
        "---\nname: \(name)\ntitle: \(name)\ndescription: \(description)\n---\n\(body)\n"
    }

    // MARK: 复读循环

    /// 尾部同一周期（≥4 行 ≥200 字符）连续重复 ≥3 次 → 保留首个完整周期。
    func testLoopTailKeepCountTrimsRepetition() {
        // 每行 ≥40 字符，保证 5 行周期 ≥200 字符（判定的字符量下限）。
        let block = (1...5).map {
            String(repeating: "事实内容填充", count: 6) + "第 \($0) 行。"
        }
        var lines = ["开头行一", "开头行二"]
        lines.append(contentsOf: block + block + block + block)  // 4 轮循环
        let keep = WikiBuilder.loopTailKeepCount(lines)
        XCTAssertEqual(keep, 2 + block.count, "应只保留首个完整周期")
        let trimmed = WikiBuilder.trimLoopTail(lines.joined(separator: "\n"))
        let trimmedLines = trimmed.components(separatedBy: "\n")
        XCTAssertEqual(trimmedLines.count, 2 + block.count, "迭代截尾后无循环残留")
        XCTAssertTrue(trimmed.contains("开头行一"), "循环前的正常内容保留")
    }

    /// 正常页的短行交替（表格行）不误判为循环。
    func testShortAlternatingLinesNotFlaggedAsLoop() {
        let tableRows = (0..<12).map { "| 行 \($0) | 值 |" }
        let lines = ["标题", "引言"] + tableRows
        XCTAssertNil(WikiBuilder.loopTailKeepCount(lines),
                     "短行交替不构成 ≥200 字符周期，不应判循环")
    }

    /// 无重复的正常文本返回 nil。
    func testNormalTextHasNoLoopTail() {
        let lines = (1..<40).map { "第 \($0) 段不同的正常事实内容。" }
        XCTAssertNil(WikiBuilder.loopTailKeepCount(lines))
    }

    /// 短周期复读（小标题 + 一句事实，周期 3 行约 65 字符）：实测
    /// street-address.md 尾部被这样重复 75 次，旧阈值（≥4 行且 ≥200 字符）
    /// 完全不触发，必须在新的短周期档位被识别并截尾。
    func testShortCycleLoopDetected() {
        let cycle = ["### 序言补充：历史案例",
                     "作者曾阅读《可能也喜欢》中的《交通》，其中提到 1933 年 3 月 20 日，在吕贝克。",
                     ""]
        var lines = ["## 正常正文", "第一条正常事实句内容。"]
        for _ in 0..<20 { lines.append(contentsOf: cycle) }
        XCTAssertNotNil(WikiBuilder.loopTailKeepCount(lines), "短周期复读应被识别")
        let trimmed = WikiBuilder.trimLoopTail(lines.joined(separator: "\n"))
        let trimmedLines = trimmed.components(separatedBy: "\n")
        XCTAssertLessThanOrEqual(trimmedLines.count, 6, "只保留首个周期：\(trimmedLines.count) 行")
        XCTAssertEqual(trimmed.components(separatedBy: "### 序言补充").count - 1, 1,
                       "复读块只留 1 份")
        XCTAssertTrue(trimmed.contains("第一条正常事实句内容。"), "循环前的正常内容保留")
    }

    /// 落盘前逐页截尾：页面不在批输出末尾时，批次级截尾管不到，必须由写盘
    /// 路径兜住（street-address.md 就是这样带着 75 段复读落盘的）。
    func testBuildTrimsLoopInsidePage() async throws {
        let dir = NSTemporaryDirectory() + "wiki-pageloop-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1", text: "切片正文。",
                                                      source: "doc.md", heading: "")
        let cycle = "\n### 序言补充：历史案例\n作者曾阅读《可能也喜欢》中的《交通》，"
            + "其中提到 1933 年 3 月 20 日，在吕贝克。\n"
        let output = "=====PAGE: street-address.md=====\n---\nname: street-address\n"
            + "title: 街道地址\ndescription: 地址\n---\n"
            + String(repeating: "街道地址是城市管理的基石事实句，", count: 6)
            + String(repeating: cycle, count: 12)
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in output }
        let stats = await builder.build(sourceChunks: [chunk], roundsPerBatch: 1)
        XCTAssertEqual(stats.pagesWritten, 1)
        let content = try String(contentsOfFile: (dir as NSString)
            .appendingPathComponent("pages/street-address.md"), encoding: .utf8)
        let occurrences = content.components(separatedBy: "### 序言补充：历史案例").count - 1
        XCTAssertLessThanOrEqual(occurrences, 1, "复读块应被截到 1 次，实际 \(occurrences) 次")
    }

    /// 系列变体页并入 base：`x-extended` 与 `x` 各 20KB 的实测形态。
    func testPurgeMergesSeriesVariantsIntoBase() throws {
        let dir = NSTemporaryDirectory() + "wiki-variant-\(UUID().uuidString.prefix(8))"
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        func page(_ name: String, body: String) -> String {
            "---\nname: \(name)\ntitle: \(name)\ndescription: 描述\n"
                + "sources: [\"book-a.md\"]\n---\n\(body)\n"
        }
        try page("malcolm-purcell",
                 body: String(repeating: "第一页独有的事实陈述内容需要足够长，以便通过空壳页判定阈值。", count: 2))
            .write(toFile: (pagesDir as NSString).appendingPathComponent("malcolm-purcell.md"),
                   atomically: true, encoding: .utf8)
        try page("malcolm-purcell-extended",
                 body: String(repeating: "第二页的补充事实陈述内容也足够长，同样要通过空壳页判定阈值。", count: 2))
            .write(toFile: (pagesDir as NSString)
                .appendingPathComponent("malcolm-purcell-extended.md"),
                   atomically: true, encoding: .utf8)
        var pages = WikiBuilder.loadExistingPages(in: pagesDir)
        XCTAssertEqual(pages.count, 2)
        let result = WikiBuilder.purgeDegeneratePages(in: pagesDir, pages: &pages)
        XCTAssertEqual(result.variantsMerged, 1)
        XCTAssertEqual(Set(pages.keys), ["malcolm-purcell"], "变体应并回 base 页")
        let merged = try String(contentsOfFile: (pagesDir as NSString)
            .appendingPathComponent("malcolm-purcell.md"), encoding: .utf8)
        XCTAssertTrue(merged.contains("第一页独有"), "base 事实保留")
        XCTAssertTrue(merged.contains("第二页的补充"), "变体事实并入")
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: (pagesDir as NSString).appendingPathComponent("malcolm-purcell-extended.md")))
    }

    // MARK: 空壳判定

    func testShellBodyDetection() {
        XCTAssertTrue(WikiBuilder.isShellBody(""), "空正文是壳")
        XCTAssertTrue(WikiBuilder.isShellBody("（无描述）"), "占位符正文是壳")
        XCTAssertTrue(WikiBuilder.isShellBody("短"), "过短正文是壳")
        XCTAssertFalse(WikiBuilder.isShellBody(String(repeating: "事实内容，", count: 10)),
                       "有实质正文不是壳")
    }

    // MARK: 覆写保护

    func testOverwriteGuardSkipsShrinkingMerge() {
        let old = String(repeating: "旧事实内容，", count: 20)   // ≈120 字符
        let shorter = String(repeating: "新事实，", count: 8)     // ≈32 字符
        XCTAssertTrue(WikiBuilder.shouldSkipOverwrite(oldBody: old, newBody: shorter),
                      "新正文比旧正文短 40% 以上应拒写")
        XCTAssertFalse(WikiBuilder.shouldSkipOverwrite(oldBody: old, newBody: old + "补充，"),
                       "增长的正经合并应放行")
        XCTAssertFalse(WikiBuilder.shouldSkipOverwrite(oldBody: "", newBody: "新页"),
                       "无旧内容时放行")
    }

    // MARK: 重复行清理（归并追加正文）

    func testDedupeRepeatedLinesKeepsFirstAndHeadings() {
        let text = """
        ## 合并自 [[a]]
        事实甲
        事实乙
        ## 合并自 [[b]]
        事实甲
        事实丙
        """
        let out = WikiBuilder.dedupeRepeatedLines(text)
        XCTAssertTrue(out.contains("## 合并自 [[a]]"))
        XCTAssertTrue(out.contains("## 合并自 [[b]]"), "标题是结构标记，不去重")
        let factLines = out.components(separatedBy: "\n").filter { $0.hasPrefix("事实") }
        XCTAssertEqual(factLines, ["事实甲", "事实乙", "事实丙"], "重复事实行保留首现")
    }

    // MARK: 开局清理历史垃圾页

    /// 空壳页删除、循环页截尾回写、正常页不动。
    func testPurgeDegeneratePagesRemovesShellsAndTrimsLoops() throws {
        let shell = page("shell", description: "（无描述）", body: "")
        // 每行 ≥40 字符保证 5 行周期 ≥200 字符。
        let loopBlock = (1...5).map {
            String(repeating: "循环内容填充", count: 6) + "第 \($0) 行。"
        }
        let loopBody = String(repeating: loopBlock.joined(separator: "\n") + "\n", count: 4)
        let loopPage = page("loopy", description: "循环页", body: loopBody)
        let good = page("good", description: "正常页",
                        body: "这一页记录了真实的正文事实内容：词条包含足够长的正文，"
                            + "不会被质量护栏误判为空壳占位页，属于正常词条页面。")
        let dir = makeTempWikiDir(["shell": shell, "loopy": loopPage, "good": good])
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let pagesDir = (dir as NSString).appendingPathComponent("pages")

        var pages = WikiBuilder.loadExistingPages(in: pagesDir)
        let purged = WikiBuilder.purgeDegeneratePages(in: pagesDir, pages: &pages)

        XCTAssertEqual(purged.shellsRemoved, 1)
        XCTAssertEqual(purged.loopsTrimmed, 1)
        XCTAssertNil(pages["shell"], "空壳页应从字典移除")
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: (pagesDir as NSString).appendingPathComponent("shell.md")),
            "空壳页文件应删除")
        let trimmedLoopy = try String(contentsOf: URL(fileURLWithPath:
            (pagesDir as NSString).appendingPathComponent("loopy.md")), encoding: .utf8)
        XCTAssertLessThan(trimmedLoopy.count, loopPage.count, "循环页应截尾")
        XCTAssertEqual(trimmedLoopy.components(separatedBy: "\n")
            .filter { $0.contains("第 1 行") }.count, 1,
            "截尾后循环块只保留一轮")
        XCTAssertEqual(pages["good"]?.description, "正常页", "正常页保留")
    }

    // MARK: build 全流程护栏

    /// 空壳页拒写 + 正常页落盘；截断输出丢弃尾页。
    func testBuildRejectsShellsAndDropsTruncatedTailPage() async throws {
        let dir = makeTempWikiDir([:])
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1", text: "切片正文。",
                                                      source: "doc.md", heading: "")
        let goodPage = """
        =====PAGE: good=====
        ---
        name: good
        title: 正常词条
        description: 有正文
        ---
        \(String(repeating: "真实事实内容，", count: 10))
        """
        let shellPage = """
        =====PAGE: shell-entry=====
        ---
        name: shell-entry
        title: 空壳
        description: （无描述）
        ---
        """
        // 尾页顶到止损线：构建应丢弃该页（视为被截断）。正文用单条超长行，
        // 避免「同一行重复」被复读循环检测先截掉、凑不到止损线。
        let truncatedPage = """
        =====PAGE: truncated-tail=====
        ---
        name: truncated-tail
        title: 被截断
        ---
        \(String(repeating: "单行长内容填充", count: 1300))
        """
        let output = goodPage + "\n" + shellPage + "\n" + truncatedPage
        XCTAssertGreaterThanOrEqual(output.count, WikiBuilder.maxOutputChars,
                                    "测试输出必须顶到止损线")
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in output }
        let stats = await builder.build(sourceChunks: [chunk], roundsPerBatch: 1)
        XCTAssertEqual(stats.skippedShells, 1, "空壳页应被拒写")
        XCTAssertEqual(stats.truncatedBatches, 1, "顶线输出应丢弃尾页")
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: (pagesDir as NSString).appendingPathComponent("good.md")))
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: (pagesDir as NSString).appendingPathComponent("shell-entry.md")),
            "空壳不应落盘")
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: (pagesDir as NSString).appendingPathComponent("truncated-tail.md")),
            "被截断尾页不应落盘")
    }

    /// 多轮补抽：模型每轮只肯写 1 页时，应在同一批上继续补抽，直到某轮无新页。
    /// （真机诊断：4B 模型单轮只产出 1 页就写缺口段收尾，覆盖塌缩。）
    func testBuildContinuesRoundsUntilNoNewPage() async throws {
        let dir = NSTemporaryDirectory() + "wiki-rounds-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1", text: "切片正文。",
                                                      source: "doc.md", heading: "")
        // 第 1/2/3 轮各写一页（模拟「一轮一页」），第 4 轮重复第 3 轮 →
        // 复写被拒、本轮无新增 → 停止补抽。正文按名字区分，避免被跨 slug
        // 近复写护栏误拒（护栏 novelty < 0.15 且 coverage ≥ 0.5）。
        let scripted = ["alpha", "beta", "gamma", "gamma"]
        var calls = 0
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            let name = scripted[min(calls, scripted.count - 1)]
            calls += 1
            return "=====PAGE: \(name)=====\n---\nname: \(name)\ntitle: \(name)\n"
                + "description: 词条\n---\n"
                + String(repeating: "\(name)的独有事实句，", count: 8)
        }
        let stats = await builder.build(sourceChunks: [chunk], roundsPerBatch: 4)
        XCTAssertEqual(calls, 4, "第 4 轮无新增后应停止补抽")
        XCTAssertEqual(stats.pagesWritten, 3, "三轮各补一个新主题页")
        XCTAssertEqual(stats.batches, 1, "同一批多轮只记 1 个批次")
        let pages = WikiBuilder.loadExistingPages(
            in: (dir as NSString).appendingPathComponent("pages"))
        XCTAssertEqual(Set(pages.keys), ["alpha", "beta", "gamma"])
    }

    /// 格式恢复重试：首轮输出无分隔符无法解析时附加格式约束重试一次，
    /// 重试产出合法词条页 → 批次不记失败。
    func testBuildRetriesUnparseableRoundWithFormatNudge() async throws {
        let dir = NSTemporaryDirectory() + "wiki-format-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1", text: "切片正文。",
                                                      source: "doc.md", heading: "")
        var calls = 0
        let builder = WikiBuilder(wikiDirectory: dir) { messages, _ in
            calls += 1
            if calls == 1 {
                return "这是一段前言文字，没有词条页分隔符，也没有 frontmatter。"
            }
            XCTAssertTrue(messages.last?.content.contains("=====PAGE:") ?? false,
                          "重试轮附加格式约束")
            return "=====PAGE: alpha=====\n---\nname: alpha\ntitle: alpha\n"
                + "description: 词条\n---\n" + String(repeating: "事实句内容，", count: 8)
        }
        let stats = await builder.build(sourceChunks: [chunk], roundsPerBatch: 2)
        XCTAssertEqual(calls, 2, "首轮解析失败后重试一次")
        XCTAssertEqual(stats.failedBatches, 0, "重试成功不算失败批次")
        XCTAssertEqual(stats.pagesWritten, 1)
    }

    /// 格式重试仍无法解析 → 记一次失败批次（不重复计数）。
    func testBuildCountsFailedBatchWhenFormatRetryAlsoFails() async throws {
        let dir = NSTemporaryDirectory() + "wiki-format2-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1", text: "切片正文。",
                                                      source: "doc.md", heading: "")
        var calls = 0
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            calls += 1
            return "依然是无法解析的普通文字。"
        }
        let stats = await builder.build(sourceChunks: [chunk], roundsPerBatch: 2)
        XCTAssertEqual(calls, 2, "首轮失败后格式重试一次")
        XCTAssertEqual(stats.failedBatches, 1, "重试仍失败记一次失败批次")
        XCTAssertEqual(stats.pagesWritten, 0)
    }

    /// 同主题收敛：同一主题被写成不同 slug 时收敛到一个页（真机实测一本书
    /// 产出三个标题变体页）。收敛后由覆写护栏决定保留哪一版（变长才覆写）。
    func testBuildCollapsesSameTopicTitleVariants() async throws {
        let dir = NSTemporaryDirectory() + "wiki-topic-\(UUID().uuidString.prefix(8))"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1", text: "切片正文。",
                                                      source: "doc.md", heading: "")
        // 第一个变体（短 slug、带书名号前缀），第二个变体标题前缀更长。
        let first = """
        =====PAGE: 地址簿里隐藏的身份种族财富与权力密码.md=====
        ---
        name: 地址簿里隐藏的身份种族财富与权力密码
        title: 地址簿里隐藏的身份、种族、财富与权力密码
        description: 同一本书
        ---
        \(String(repeating: "书里的事实句，", count: 30))
        """
        let second = """
        =====PAGE: 地址的故事地址簿里隐藏的身份种族财富与权力密码.md=====
        ---
        name: 地址的故事地址簿里隐藏的身份种族财富与权力密码
        title: 地址的故事：地址簿里隐藏的身份、种族、财富与权力密码
        description: 同一本书（换了写法）
        ---
        \(String(repeating: "书里的新事实句，", count: 5))
        """
        var calls = 0
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in
            calls += 1
            return calls == 1 ? first : second
        }
        let stats = await builder.build(sourceChunks: [chunk], roundsPerBatch: 2)
        let pages = WikiBuilder.loadExistingPages(
            in: (dir as NSString).appendingPathComponent("pages"))
        XCTAssertEqual(pages.count, 1, "同主题变体应收敛为一页：\(pages.keys)")
        // 第二个变体正文明显更短 → 覆写保护拒写，保留第一版。
        XCTAssertEqual(stats.pagesWritten, 1)
    }

    /// 覆写保护：已有长正文页遇到明显变短的"合并"输出，保留旧页。
    func testBuildKeepsExistingPageWhenMergeShrinksBody() async throws {
        let longBody = String(repeating: "既有事实内容，", count: 20)
        let dir = makeTempWikiDir(["keeper": page("keeper", description: "已有", body: longBody)])
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let chunk = KnowledgeGraphStore.ChunkListItem(id: "c1", text: "切片正文。",
                                                      source: "doc.md", heading: "")
        let output = """
        ---
        name: keeper
        title: 已有
        description: 已有
        ---
        \(String(repeating: "少量新事实内容，", count: 6))
        """
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in output }
        let stats = await builder.build(sourceChunks: [chunk])
        let pagesDir = (dir as NSString).appendingPathComponent("pages")
        let onDisk = try String(contentsOf: URL(fileURLWithPath:
            (pagesDir as NSString).appendingPathComponent("keeper.md")), encoding: .utf8)
        XCTAssertTrue(onDisk.contains("既有事实内容"), "旧页正文应保留")
        XCTAssertFalse(onDisk.contains("少量新事实"), "变短合并应被拒写")
        XCTAssertEqual(stats.pagesWritten, 0)
    }

    /// 来源溯源：写入时把批次来源写进 frontmatter sources；相关批次**只给
    /// slug+描述清单**（不下发整页原文，防小模型照抄复写），相关词条排最前。
    func testSourcesProvenanceAndRelatedFirstListing() async throws {
        let dir = makeTempWikiDir([:])
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let chunkA = KnowledgeGraphStore.ChunkListItem(id: "c1", text: "第一本书的切片。",
                                                       source: "book-a.md", heading: "")
        let output = """
        ---
        name: topic
        title: 主题
        description: 跨批主题
        ---
        \(String(repeating: "主题事实内容，", count: 10))
        """
        let builder = WikiBuilder(wikiDirectory: dir) { _, _ in output }
        _ = await builder.build(sourceChunks: [chunkA])

        let pages = WikiBuilder.loadExistingPages(
            in: (dir as NSString).appendingPathComponent("pages"))
        XCTAssertEqual(pages["topic"]!.sources, ["book-a.md"], "来源应写入溯源")
        let onDisk = try String(contentsOf: URL(fileURLWithPath:
            (dir as NSString).appendingPathComponent("pages/topic.md")), encoding: .utf8)
        // sources 统一以带引号的 flow list 落盘（路径可能含顿号/逗号）。
        let (diskFrontmatter, _) = WikiPageParser.splitFrontmatter(onDisk)
        XCTAssertEqual(WikiBuilder.parseSources(fromFrontmatter: diskFrontmatter),
                       ["book-a.md"], "sources 应落盘且可原样解析")
        XCTAssertTrue(onDisk.contains("sources: [\"book-a.md\"]"), "sources 应落盘")

        // 同书且词面相关的批次：清单里相关词条排最前，但**不下发整页原文**。
        // （整页原文注入实测诱导小模型照抄：批次 3-5 覆盖 97-100%、新增 0%，
        //  覆盖塌缩到 13 页；APPEND 追加通道实测更差（3 页）。合并只由归并阶段做。）
        let chunkB = KnowledgeGraphStore.ChunkListItem(id: "c2", text: "同一本书介绍主题的新切片。",
                                                       source: "book-a.md", heading: "")
        let relatedMessages = WikiBuilder.extractionMessages(
            batch: [chunkB], existing: ["topic": pages["topic"]!])
        let relatedUser = relatedMessages.last?.content ?? ""
        XCTAssertFalse(relatedUser.contains("可合并词条原文"), "不再下发整页原文")
        XCTAssertFalse(relatedUser.contains("主题事实内容"), "正文不得注入批次")
        XCTAssertTrue(relatedUser.contains("- topic — 跨批主题"), "清单里相关词条排最前")
        XCTAssertFalse(relatedUser.contains("APPEND"), "任务段不再指向追加通道")

        let otherChunk = KnowledgeGraphStore.ChunkListItem(id: "c3", text: "另一本书。",
                                                           source: "book-z.md", heading: "")
        let unrelated = WikiBuilder.extractionMessages(
            batch: [otherChunk], existing: ["topic": pages["topic"]!])
        XCTAssertFalse(unrelated.last?.content.contains("主题事实内容") ?? true,
                       "任何批次都不再注入整页原文")
    }

    // MARK: 批次预算自适应

    func testWikiBatchCharBudgetAdaptsToContextWindow() {
        XCTAssertEqual(RAGEngine.wikiBatchCharBudget(contextWindowTokens: 32_768), 6_000,
                       "32k 主模型窗口下就是默认 6k 上限")
        XCTAssertEqual(RAGEngine.wikiBatchCharBudget(contextWindowTokens: 8_192), 4_000,
                       "8k 辅助模型窗口退到保底值")
        XCTAssertEqual(RAGEngine.wikiBatchCharBudget(contextWindowTokens: 400_000),
                       WikiBuilder.batchCharBudget, "超大窗口不超过默认上限")
        XCTAssertEqual(RAGEngine.wikiBatchCharBudget(contextWindowTokens: 0),
                       WikiBuilder.batchCharBudget, "未知窗口用默认值")
    }

    // MARK: 切片级溯源（source_chunks）

    func testSourceChunkRefJSONRoundTrip() {
        let ref = WikiChunkRef(chunkID: "hash123_42", source: "/数据/书,册\"引号.pdf",
                               heading: "第 3 章：\"档案\"")
        let encoded = ref.frontmatterValue
        XCTAssertFalse(encoded.contains("\""), "Base64 不含引号，避免 frontmatter 转义坑")
        XCTAssertFalse(encoded.contains(","), "Base64 不含逗号，避免 flow list 被拆")
        let decoded = WikiChunkRef(frontmatterValue: encoded)
        XCTAssertEqual(decoded, ref)
        XCTAssertNil(WikiChunkRef(frontmatterValue: "not-base64!"))
    }

    func testParseSourceChunksFromFlowAndBlockList() {
        let a = WikiChunkRef(chunkID: "h_1", source: "a.pdf", heading: "一")
        let b = WikiChunkRef(chunkID: "h_2", source: "b.pdf", heading: "二")
        let markdown = """
        ---
        name: topic
        source_chunks: ["\(a.frontmatterValue)"]
          - "\(b.frontmatterValue)"
        ---
        正文
        """
        let record = WikiPageParser.parse(markdown: markdown, filePath: "/tmp/topic.md")
        XCTAssertEqual(record.sourceChunks.count, 2)
        XCTAssertEqual(Set(record.sourceChunks.map { $0.chunkID }), ["h_1", "h_2"])
        XCTAssertTrue(record.sourceChunks.contains {
            $0.chunkID == "h_1" && $0.source == "a.pdf" && $0.heading == "一"
        })
    }

    func testAssembleMarkdownDoesNotWriteSourceChunks() {
        let page = WikiBuilder.ParsedPage(
            slug: "topic", markdown: "---\nname: topic\ntitle: 主题\n---\n正文",
            description: "主题")
        let a = WikiChunkRef(chunkID: "h_1", source: "a.pdf", heading: "一")
        let assembled = WikiBuilder.assembleMarkdown(slug: "topic", page: page,
                                                     sources: ["a.pdf"],
                                                     sourceChunks: [a])
        let (frontmatter, body) = WikiPageParser.splitFrontmatter(assembled)
        XCTAssertFalse(frontmatter.contains { $0.hasPrefix("source_chunks:") },
                       "切片溯源不再写进 md frontmatter（太乱），改存 wiki.db")
        XCTAssertTrue(frontmatter.contains { $0.hasPrefix("sources:") },
                      "来源文件级溯源仍保留")
        XCTAssertTrue(body.contains("正文"))
    }

    /// 旧页 md 里残留的 source_chunks 行（含块列表续行）写盘时要清掉。
    func testAssembleMarkdownStripsLegacySourceChunks() {
        let legacy = """
        ---
        name: topic
        title: 主题
        source_chunks: ["eyJpZCI6ImhfMSJ9"]
          - "eyJpZCI6ImhfMiJ9"
        sources: ["a.pdf"]
        ---
        正文
        """
        let page = WikiBuilder.ParsedPage(slug: "topic", markdown: legacy,
                                          description: "主题")
        let assembled = WikiBuilder.assembleMarkdown(slug: "topic", page: page,
                                                     sources: ["a.pdf"])
        let (frontmatter, _) = WikiPageParser.splitFrontmatter(assembled)
        XCTAssertFalse(frontmatter.contains { $0.hasPrefix("source_chunks:") })
        XCTAssertFalse(frontmatter.contains { $0.trimmingCharacters(in: .whitespaces).hasPrefix("- \"eyJ") },
                       "块列表续行也要清掉，不能留孤儿项")
    }

    /// 切片溯源写入 wiki.db 映射表并可回读（ Codable JSON，支持中文/引号/逗号）。
    func testWikiStoreSourceChunksMapping() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("wiki-sc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try WikiStore(path: dir.appendingPathComponent("wiki.db").path)
        defer { store.close() }
        let pathA = dir.appendingPathComponent("pages/a.md").path
        let pathB = dir.appendingPathComponent("pages/b.md").path
        let refs = [
            WikiChunkRef(chunkID: "h_1", source: "/数据/书,册\"引号.pdf", heading: "第 3 章"),
            WikiChunkRef(chunkID: "h_2", source: "b.pdf", heading: "二"),
        ]
        let recordA = WikiPageRecord(filePath: pathA, title: "A", sourceChunks: refs)
        let recordB = WikiPageRecord(filePath: pathB, title: "B")
        try store.rebuildAll(records: [recordA, recordB])
        XCTAssertEqual(store.sourceChunks(for: pathA), refs)
        XCTAssertTrue(store.sourceChunks(for: pathB).isEmpty)
        let batch = store.sourceChunks(forFilePaths: [pathA, pathB])
        XCTAssertEqual(batch[pathA], refs)
        XCTAssertNil(batch[pathB], "无切片的词条不写映射行，调用方按 ?? [] 处理")
        // 删除/清空时映射同步清理
        try store.remove(filePath: pathA)
        XCTAssertTrue(store.sourceChunks(for: pathA).isEmpty)
    }
}

/// 联网查证测试的可变捕获盒：@Sendable 闭包里记录查询与调用次数。
private final class WebCapture: @unchecked Sendable {
    var queries: [String] = []
    var webCalls = 0
}
