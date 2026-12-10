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
        var existing: [String: (markdown: String, description: String)] = [:]
        for i in 0..<200 {
            existing["s-\(String(format: "%03d", i))"] = (page("s-\(i)", description: "d"), "d")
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
            batch: [], existing: ["a": (page("a", description: long), long)])
        let user = messages.last?.content ?? ""
        XCTAssertTrue(user.contains(String(repeating: "长", count: 60)))
        XCTAssertFalse(user.contains(String(repeating: "长", count: 61)))
    }

    /// 字符预算到顶即停：每条长描述时下发的条数有限，总字符不超预算。
    func testListingStopsAtCharBudget() {
        var existing: [String: (markdown: String, description: String)] = [:]
        for i in 0..<300 {
            existing["s-\(String(format: "%03d", i))"] =
                (page("s-\(i)", description: String(repeating: "述", count: 60)),
                 String(repeating: "述", count: 60))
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
        XCTAssertTrue(prompt.contains("≤ 10000 字符"))
        XCTAssertTrue(prompt.contains("预算将尽"))
        // 批次预算 20k（主模型 32k 上下文），输出止损线与预算同量级。
        XCTAssertEqual(WikiBuilder.batchCharBudget, 20_000)
        XCTAssertEqual(WikiBuilder.maxOutputChars, 12_000)
        XCTAssertLessThan(WikiBuilder.maxOutputChars, 20_000)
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
            "---\nname: bm25\ntitle: BM25\ndescription: 词频检索\n---\n正文"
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
            shouldCancel: { checks += 1; return checks >= 3 },
            log: nil)
        XCTAssertEqual(firstStats.batches, 2)
        let checkpoint = WikiBuilder.loadCheckpoint(wikiDirectory: dir)
        XCTAssertEqual(checkpoint?.completedBatches, 2)
        XCTAssertEqual(checkpoint?.fingerprint, "fp-1")

        // 续跑：同指纹 → 跳过前 2 批，只补跑第 3 批（LLM 累计 3 次调用）。
        let resumeStats = await builder.build(sourceChunks: chunks,
                                              resumeFingerprint: "fp-1",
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
        "=====PAGE: \(name)=====\n---\nname: \(name)\ntitle: \(name)\ndescription: 词条\n---\n正文"
    }
}
