import XCTest
@testable import BaseAgentCore

/// 测试用脚本 LLM：固定输出一个 wiki 词条页。
private final class TwoStageScriptedLLM: LLMService, @unchecked Sendable {
    let identifier = "two-stage-scripted"
    func chatStream(messages: [ChatMessage], tools: [JSONValue],
                    temperature: Double) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        AsyncThrowingStream { c in
            c.yield(LLMStreamEvent(kind: .content, content: """
            =====PAGE: draft-topic=====
            ---
            name: draft-topic
            title: 初稿词条
            description: 由文档摘要快速生成
            tags: [初稿]
            ---
            这是由目录结构与摘要蒸馏出的初稿正文，包含足够的事实内容用于检索与阅读。
            第一章介绍了主题的背景与关键概念，全书围绕这些概念给出核心结论与论证，
            本节记录其中的主要事实、数值与相互依赖关系，供后续检索与细化阶段参考。
            """))
            c.yield(LLMStreamEvent(kind: .done))
            c.finish()
        }
    }
}

/// 捕获收到的 user 消息文本，用于断言热点 pass 的切片筛选。
private final class HotCaptureLLM: LLMService, @unchecked Sendable {
    let identifier = "hot-capture"
    private let lock = NSLock()
    private(set) var captured: [String] = []
    func chatStream(messages: [ChatMessage], tools: [JSONValue],
                    temperature: Double) -> AsyncThrowingStream<LLMStreamEvent, Error> {
        let text = messages.map { $0.content }.joined(separator: "\n")
        lock.lock(); captured.append(text); lock.unlock()
        return AsyncThrowingStream { c in
            c.yield(LLMStreamEvent(kind: .content, content: """
            =====PAGE: hot-topic=====
            ---
            name: hot-topic
            title: 热点词条
            description: 热点文档细化
            tags: [热点]
            ---
            热点文档的关键事实与数值在这里被详细提取，形成足够长的正文内容以支持检索与阅读。
            """))
            c.yield(LLMStreamEvent(kind: .done))
            c.finish()
        }
    }
}

/// 两阶段 wiki 构建：第一阶段基于文档摘要生成初稿，第二阶段全切片细化。
final class WikiTwoStageTests: XCTestCase {

    private func makeEngine() throws -> (RAGEngine, URL) {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("wiki-2stage-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var config = AgentConfig()
        config.workspace = root.path
        config.knowledgeBase = root.path
        config.ragMode = "wiki"
        let engine = RAGEngine(config: config, knowledgeBase: config.knowledgeBase,
                               embedding: nil, reranker: nil)
        return (engine, root)
    }

    /// 第一阶段输入按内容分 3 组（目录+全书摘要 / 前言+简介 / 章节摘要），
    /// 每组一文件一片、字数不限；source=mdPath 与 refined 阶段对齐；无摘要的文件跳过。
    func testDraftChunksFromDocumentSummaries() throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }

        let chaptersJSON = """
        [{"title":"序言：地址的意义","level":1,"page":1},{"title":"第一章 起源","level":1,"page":2},{"title":"第二节 发展","level":2,"page":5}]
        """
        let mdA = root.appendingPathComponent("book-A.md").path
        let idA = VectorStore.hashSource(mdA)
        let intro = "内容简介：本书讲述地址如何承载身份与权力，给出核心结论。"
        let preface = "序言：地址的意义\n"
            + String(repeating: "序言里给出了全书最关键的事实与论证。", count: 8)
        let markdown = [intro, "作者简介：某某", "目录", preface,
                        "第一章 起源\n起源正文。", "第二节 发展\n发展正文。"].joined(separator: "\n\n")
        try markdown.write(toFile: mdA, atomically: true, encoding: .utf8)
        try store.upsertDocument(docName: "book-A.pdf", digest: "骨架",
                                 chapters: chaptersJSON, mdPath: mdA, contentHash: "h1")
        try store.upsertChapterSummary(ChapterSummaryRecord(
            docID: idA, sectionIndex: 0, heading: "序言：地址的意义",
            title: "地址的意义", level: 1, summary: "讲述序言的关键事实。"))
        try store.upsertChapterSummary(ChapterSummaryRecord(
            docID: idA, sectionIndex: 1, heading: "第一章 起源",
            title: "起源", level: 1, summary: "讲述起源的关键事实。"))
        try store.upsertBookSummary(BookSummaryRecord(
            docID: idA, summary: "全书围绕起源与发展展开，给出核心结论。"))
        // 文件 B：只有文档无摘要 —— 应被跳过
        let mdB = root.appendingPathComponent("book-B.md").path
        try store.upsertDocument(docName: "book-B.pdf", digest: "骨架B",
                                 mdPath: mdB, contentHash: "h2")

        let drafts = engine.wikiDraftChunks()
        XCTAssertFalse(drafts.isEmpty, "只有含摘要的文件产出初稿切片")
        XCTAssertTrue(drafts.allSatisfy { $0.source == mdA },
                      "draft source 用 mdPath 绝对路径，与 refined chunks.source 对齐")
        XCTAssertTrue(drafts.allSatisfy { $0.id.hasPrefix("draft|") })
        let text = drafts.map { $0.text }.joined(separator: "\n")
        XCTAssertTrue(text.contains("【章节目录结构】"), text)
        XCTAssertTrue(text.contains("第一章 起源"), "完整目录树（非 digest）应进入初稿")
        XCTAssertTrue(text.contains("【章节摘要】"), text)
        XCTAssertTrue(text.contains("讲述起源的关键事实"), text)
        XCTAssertTrue(text.contains("【全书摘要】"), text)
        XCTAssertTrue(text.contains("核心结论"), text)
        XCTAssertTrue(text.contains("【前言】"), "前言原文应作为初稿原材料")
        XCTAssertTrue(text.contains("序言里给出了全书最关键的事实"), "前言正文应进入初稿")
        XCTAssertTrue(text.contains("【简介】"), "内容简介应作为初稿原材料")
        XCTAssertTrue(text.contains("本书讲述地址如何承载身份与权力"), "简介正文应进入初稿")
        // 按内容恰好 3 组：目录/全书摘要、前言/简介、章节摘要。
        let batches = RAGEngine.wikiDraftBatches(from: drafts)
        XCTAssertEqual(batches.count, 3)
        XCTAssertTrue(batches[0].first?.text.contains("【章节目录结构】") ?? false)
        XCTAssertTrue(batches[0].first?.text.contains("【全书摘要】") ?? false)
        XCTAssertTrue(batches[1].first?.text.contains("【前言】") ?? false)
        XCTAssertTrue(batches[1].first?.text.contains("【简介】") ?? false)
        XCTAssertTrue(batches[2].first?.text.contains("【章节摘要】") ?? false)
    }

    /// 内容分组不打碎长材料：超长全书摘要整片留在第一批，字数不限。
    func testDraftChunksKeepLongMaterialWhole() throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        let md = root.appendingPathComponent("long.md").path
        let id = VectorStore.hashSource(md)
        try "".write(toFile: md, atomically: true, encoding: .utf8)
        try store.upsertDocument(docName: "long.pdf", digest: "骨架", mdPath: md, contentHash: "h")
        let longSummary = String(repeating: "这是一段需要进入初稿的长篇全书摘要。", count: 600)
        try store.upsertBookSummary(BookSummaryRecord(docID: id, summary: longSummary))

        let drafts = engine.wikiDraftChunks()
        XCTAssertEqual(drafts.count, 1, "只有全书摘要 → 只产出第一批一片")
        XCTAssertGreaterThan(drafts.first?.text.count ?? 0, WikiBuilder.batchCharBudget,
                             "初稿按内容分批，超长材料不按字数切碎")
        XCTAssertTrue(drafts.first?.text.contains("这是一段需要进入初稿的长篇全书摘要") ?? false)
        XCTAssertEqual(RAGEngine.wikiDraftBatches(from: drafts).count, 1)
    }

    /// 多文档聚合：同类内容汇总进同一批，不按字数或 source 拆散。
    func testDraftBatchesAggregateMultipleDocsByGroup() throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        for i in 1...3 {
            let md = root.appendingPathComponent("book-\(i).md").path
            let id = VectorStore.hashSource(md)
            try store.upsertDocument(docName: "book-\(i).pdf", digest: "骨架\(i)", mdPath: md, contentHash: "h\(i)")
            try store.upsertBookSummary(BookSummaryRecord(docID: id, summary: "第 \(i) 本核心结论。"))
        }
        let drafts = engine.wikiDraftChunks()
        XCTAssertEqual(drafts.count, 3)
        let batches = RAGEngine.wikiDraftBatches(from: drafts)
        XCTAssertEqual(batches.count, 1)
        XCTAssertEqual(batches[0].count, 3, "三本的全书摘要聚合进同一批")
    }

    /// OCR 黏行回归：标题与正文同在一行（且远超 60 字）时，前言须完整抓取，
    /// 后续章节黏行标题须正确终止前言，不能把整章正文吞进来（《集装箱》实测坑）。
    func testDraftPrefaceWithGluedHeadings() throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        let md = root.appendingPathComponent("glued.md").path
        let id = VectorStore.hashSource(md)
        let intro = "内容简介：这是一本讲地址与权力的书，给出核心结论与关键事实。"
        // 标题与首段正文黏成一行，长度远超 60。
        let gluedPreface = "序言：地址的意义" + String(repeating: "序言正文含关键事实与论证。", count: 500)
        let gluedChapter = "第 1 章、起源这是第一章正文，不应被当前言吞入。"
        let markdown = [intro, "作者简介：某某", "目录", gluedPreface, gluedChapter]
            .joined(separator: "\n\n")
        try markdown.write(toFile: md, atomically: true, encoding: .utf8)
        try store.upsertDocument(
            docName: "glued.pdf", digest: "骨架",
            chapters: """
            [{"title":"序言：地址的意义","level":1},{"title":"第 1 章、起源","level":1}]
            """, mdPath: md, contentHash: "h")
        try store.upsertBookSummary(BookSummaryRecord(docID: id, summary: "全书给出核心结论。"))

        let drafts = engine.wikiDraftChunks()
        let preface = drafts.filter { $0.text.contains("【前言】") }
            .map { $0.text }.joined(separator: "\n")
        XCTAssertTrue(preface.contains("序言正文含关键事实与论证"), "黏行标题后的序言正文须完整")
        XCTAssertFalse(preface.contains("不应被当前言吞入"), "下一章黏行标题须终止前言")
        XCTAssertGreaterThan(preface.count, 5_000, "长序言不应被截断到几百字")
        // 初稿按内容分批：长序言整片留在第二批，不受字数预算限制。
        let batches = RAGEngine.wikiDraftBatches(from: drafts)
        XCTAssertEqual(batches.count, 2) // 全书摘要 + 前言/简介（空文档无章节摘要）
        XCTAssertTrue(batches[1].contains { $0.text.contains("【前言】") })
    }

    /// 端到端：draft 阶段跑通提取管线、产出初稿页、并记 draft 阶段与指纹。
    func testDraftBuildProducesPagesAndRecordsStage() async throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        let md = root.appendingPathComponent("book.md").path
        let id = VectorStore.hashSource(md)
        try store.upsertDocument(docName: "book.pdf", digest: "骨架",
                                 chapters: "[{\"title\":\"第一章\",\"level\":1,\"page\":1}]",
                                 mdPath: md, contentHash: "h")
        try store.upsertBookSummary(BookSummaryRecord(
            docID: id, summary: "一本讲述第一章内容的书。"))

        let stats = await engine.buildKnowledgeWiki(
            auxLLM: TwoStageScriptedLLM(), stage: .draft, sourceFingerprint: "fp-draft")
        XCTAssertEqual(stats.failedBatches, 0)
        XCTAssertGreaterThanOrEqual(stats.pagesWritten, 1)
        XCTAssertGreaterThan(engine.wikiPageCount(), 0)
        XCTAssertEqual(engine.wikiBuildStage()?.stage, .draft)
        XCTAssertEqual(engine.wikiBuildStage()?.fingerprint, "fp-draft")
    }

    /// 手动两阶段：同一引擎先 draft 再 refined（两阶段串行复用的契约），
    /// 最终阶段须为 refined，且初稿词条被细化阶段保留（增量合并语义）。
    func testDraftThenRefinedSequential() async throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        let md = root.appendingPathComponent("book.md").path
        let id = VectorStore.hashSource(md)
        try store.upsertDocument(docName: "book.pdf", digest: "骨架",
                                 chapters: "[{\"title\":\"第一章\",\"level\":1,\"page\":1}]",
                                 mdPath: md, contentHash: "h")
        try store.upsertBookSummary(BookSummaryRecord(
            docID: id, summary: "一本讲述第一章内容的书，给出核心结论。"))
        // 也放真实切片供第二阶段细化
        try store.add(chunks: [Chunk(
            text: "第一章的详细正文，包含具体数值 42 与因果机制。",
            source: "book.pdf", chunkIndex: 0, heading: "第一章")],
            vectors: [[1, 0]])

        let llm = TwoStageScriptedLLM()
        let draftStats = await engine.buildKnowledgeWiki(
            auxLLM: llm, stage: .draft, sourceFingerprint: "fp-manual")
        XCTAssertGreaterThanOrEqual(draftStats.pagesWritten, 1)
        XCTAssertEqual(engine.wikiBuildStage()?.stage, .draft)

        let refinedStats = await engine.buildKnowledgeWiki(
            auxLLM: llm, stage: .refined, sourceFingerprint: "fp-manual")
        XCTAssertEqual(refinedStats.failedBatches, 0)
        // 脚本 LLM 两阶段输出同一页，细化输出会被复写护栏拒写（符合预期），
        // 所以不强制 refined.pagesWritten≥1；但阶段须推进、初稿页须保留。
        XCTAssertEqual(engine.wikiBuildStage()?.stage, .refined)
        XCTAssertEqual(engine.wikiBuildStage()?.fingerprint, "fp-manual")
        XCTAssertGreaterThanOrEqual(engine.wikiPageCount(), 1,
                                    "细化不丢初稿页（增量合并语义）")
    }

    /// wikiSearch 命中即记热点：原文 FTS 轨与词条来源切片轨命中的文档 source
    /// 都应进入待提取热点（双轨都算）。
    func testWikiSearchRecordsHotSources() async throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        // 原文切片轨：写入带完整 source 的切片
        try store.add(chunks: [
            Chunk(text: "量子退火原理与组合优化应用。", source: "/docs/quantum.pdf",
                  chunkIndex: 0, heading: "退火"),
        ], vectors: [[1, 0]])
        // 手动放一个 wiki 词条页 + 索引 + 其来源切片映射（模拟已构建）
        let wikiDir = engine.wikiDirectory
        let pagesDir = (wikiDir as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir, withIntermediateDirectories: true)
        let pagePath = (pagesDir as NSString).appendingPathComponent("quantum.md")
        try """
        ---
        name: quantum
        title: 量子退火
        description: 量子退火词条
        tags: [量子]
        ---
        量子退火是一种利用量子隧穿求解优化问题的算法。
        """.write(toFile: pagePath, atomically: true, encoding: .utf8)
        let wikiStore = try engine.ensureWikiStore()
        let ref = WikiChunkRef(chunkID: "hash_0", source: "/docs/quantum.pdf", heading: "退火")
        var record = WikiPageParser.parse(markdown: try String(contentsOfFile: pagePath),
                                          filePath: pagePath)
        record.sourceChunks = [ref]
        try wikiStore.rebuildAll(records: [record])

        let outcome = try await engine.wikiSearch(query: "量子退火", topK: 3)
        XCTAssertFalse(outcome.citations.isEmpty)
        let hot = engine.pendingWikiHotSources()
        XCTAssertTrue(hot.contains("/docs/quantum.pdf"),
                      "命中文档的 source 应被记为热点：\(hot)")
    }

    /// 多库来源切片回读：wiki_source_chunks 里 chunkID 带 `zoneID|` 前缀，
    /// 本库 chunks 表是裸 id；剥离前缀后应能按裸 id 回读到切片正文。
    func testPrefixedChunkIDResolvesByBareID() throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        let bare = Chunk(text: "多库来源切片正文用于气泡回读验证。",
                         source: "/docs/multi.pdf", chunkIndex: 0)
        try store.add(chunks: [bare], vectors: [[1, 0]])
        let prefixed = "ZONE-B|\(bare.id)"
        // 模拟 wikiSearch 的候选构造：原 id + 剥前缀
        let last = prefixed.split(separator: "|", maxSplits: 1).last.map(String.init) ?? prefixed
        XCTAssertEqual(last, bare.id)
        let hits = try store.chunks(withIDs: [prefixed, last], limit: 8)
        XCTAssertEqual(hits.count, 1, "裸 id 应能回读到切片")
        XCTAssertEqual(hits.first?.text, bare.text)
    }

    /// 热点 pass 不得用空质检数据覆盖既有的 escalations.md（疑点/缺口清单）。
    func testHotPassPreservesEscalations() async throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        try store.add(chunks: [
            Chunk(text: "热点文档正文包含足以细化提取的事实内容在此。",
                  source: "/docs/hot.pdf", chunkIndex: 0),
        ], vectors: [[1, 0]])
        let pagesDir = (engine.wikiDirectory as NSString).appendingPathComponent("pages")
        try FileManager.default.createDirectory(atPath: pagesDir, withIntermediateDirectories: true)
        // 预置一个带疑点的 escalations.md
        let escPath = (pagesDir as NSString).appendingPathComponent("escalations.md")
        let sentinel = "CONFLICT: 全量构建遗留的重要疑点不能被热点 pass 抹掉"
        let body = sentinel + "\n" + String(repeating: "这是全量构建质检留下的疑点明细内容，需要长期保留不被局部热点提取覆盖。", count: 3)
        try "---\nname: escalations\ntitle: 疑点清单\n---\n\(body)\n".write(
            toFile: escPath, atomically: true, encoding: .utf8)

        _ = await engine.buildKnowledgeWiki(
            auxLLM: HotCaptureLLM(), stage: .refined,
            hotSources: ["/docs/hot.pdf"], checkpointKey: "hot")
        let after = try String(contentsOfFile: escPath, encoding: .utf8)
        XCTAssertTrue(after.contains(sentinel),
                      "热点 pass 必须保留既有疑点清单：\(after)")
    }

    /// 多分区：wiki 词条轨热源带二次 zone 前缀（zone/zone//路径），热点 pass
    /// 仍能匹配到 chunk.source（zone//路径），避免「仅 wiki 轨命中」的文档漏处理。
    func testHotPassMatchesDoubleZonePrefix() async throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        try store.add(chunks: [
            Chunk(text: "双前缀热点文档的正文包含关键事实与数值需要细化。",
                  source: "社会//docs/hot.pdf", chunkIndex: 0),
            Chunk(text: "另一文档正文本次不应被处理。",
                  source: "社会//docs/cold.pdf", chunkIndex: 0),
        ], vectors: [[1, 0], [0, 1]])
        let llm = HotCaptureLLM()
        let stats = await engine.buildKnowledgeWiki(
            auxLLM: llm, stage: .refined,
            hotSources: ["社会/社会//docs/hot.pdf"], checkpointKey: "hot")
        XCTAssertEqual(stats.batches, 1)
        let allText = llm.captured.joined(separator: "\n")
        XCTAssertTrue(allText.contains("双前缀热点文档"))
        XCTAssertFalse(allText.contains("另一文档正文"))
    }

    /// 热点记账：命中累加、按热度排序、标记提取后不再待提取，再命中又变待提取。
    func testHotSourceRecordAndMark() throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try engine.ensureWikiStore()
        XCTAssertTrue(store.pendingHotSources().isEmpty)
        // A 命中 3 次，B 命中 1 次
        store.recordHotHits(["/docs/a.pdf", "/docs/b.pdf"])
        store.recordHotHits(["/docs/a.pdf", "/docs/a.pdf"])
        let pending = store.pendingHotSources()
        XCTAssertEqual(pending.first, "/docs/a.pdf", "热度高的排前")
        XCTAssertEqual(Set(pending), ["/docs/a.pdf", "/docs/b.pdf"])
        // 标记已提取
        store.markHotExtracted(pending)
        XCTAssertTrue(store.pendingHotSources().isEmpty)
        // 再次命中 A → 重新变待提取
        store.recordHotHits(["/docs/a.pdf"])
        XCTAssertEqual(store.pendingHotSources(), ["/docs/a.pdf"])
        // 引擎级 API 同样可用
        XCTAssertEqual(engine.pendingWikiHotSources(), ["/docs/a.pdf"])
        engine.markWikiHotExtracted(["/docs/a.pdf"])
        XCTAssertTrue(engine.pendingWikiHotSources().isEmpty)
    }

    /// 热点 pass 只细化命中文档：未命中的 source 切片被过滤掉。
    func testHotPassFiltersToHotSources() async throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try VectorStore(dbPath: engine.indexDBPath,
                                    dimension: 2, enableSQLiteVec: false)
        defer { store.close() }
        // 两个文档各一个切片
        try store.add(chunks: [
            Chunk(text: "热点文档正文，包含需要细化提取的关键事实与数值。",
                  source: "/docs/hot.pdf", chunkIndex: 0),
            Chunk(text: "冷门文档正文，本次不应被热点 pass 处理。",
                  source: "/docs/cold.pdf", chunkIndex: 0),
        ], vectors: [[1, 0], [0, 1]])

        // 用固定输出脚本 LLM；统计它收到的切片里是否只含热点文档。
        let llm = HotCaptureLLM()
        let stats = await engine.buildKnowledgeWiki(
            auxLLM: llm, stage: .refined,
            hotSources: ["/docs/hot.pdf"], checkpointKey: "hot")
        XCTAssertEqual(stats.failedBatches, 0)
        // 只有一个批次（热点文档），且输入里没有 cold
        XCTAssertEqual(stats.batches, 1, "只处理 1 个热点 source")
        let allText = llm.captured.joined(separator: "\n")
        XCTAssertTrue(allText.contains("热点文档正文"))
        XCTAssertFalse(allText.contains("冷门文档正文"), "冷门切片不应进入热点 pass")
        // 热点 pass 不写 stage（局部增量不覆盖全局阶段）
        XCTAssertNil(engine.wikiBuildStage())
    }

    /// 阶段状态写入/读取（draft→refined），指纹随阶段更新。
    func testBuildStagePersistence() throws {
        let (engine, root) = try makeEngine()
        defer { engine.close(); try? FileManager.default.removeItem(at: root) }
        let store = try engine.ensureWikiStore()
        XCTAssertNil(store.buildStage())
        try store.setBuildStage(.draft, fingerprint: "fp-1")
        XCTAssertEqual(store.buildStage()?.stage, .draft)
        XCTAssertEqual(store.buildStage()?.fingerprint, "fp-1")
        try store.setBuildStage(.refined, fingerprint: "fp-1")
        XCTAssertEqual(store.buildStage()?.stage, .refined)
        XCTAssertEqual(engine.wikiBuildStage()?.stage, .refined)
    }
}
