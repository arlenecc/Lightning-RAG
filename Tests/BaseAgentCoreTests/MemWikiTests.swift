import XCTest
@testable import BaseAgentCore

/// 记忆 Wiki（memwiki）全流程：清洗/FTS5 加权/BM25 检索/原文回读/生命周期/抽取与工具。
final class MemWikiTests: XCTestCase {
    private func tempWorkspace(_ tag: String) -> String {
        NSTemporaryDirectory() + "memwiki-\(tag)-\(UUID().uuidString)"
    }

    private func makeStore(_ workspace: String) throws -> MemWikiStore {
        try MemWikiStore(workspace: workspace)
    }

    /// 清洗、frontmatter、双链与 FTS5 字段加权：title 10 / tags 5 / links 3 / body 1。
    func testIndexParseAndWeightedBM25() async throws {
        let workspace = tempWorkspace("weight")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let dir = (workspace as NSString).appendingPathComponent(MemWikiStore.directoryName)
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)

        // 同一关键词「紫微星」分别只出现在 title / tags / links / body，验证权重单调。
        let cases = [
            ("title-page", """
            ---
            title: 紫微星
            tags: [天文]
            ---
            普通正文内容。
            """),
            ("tags-page", """
            ---
            title: 星象笔记
            tags: [紫微星, 别名A]
            ---
            普通正文内容。
            """),
            ("links-page", """
            ---
            title: 星系关系
            tags: [天文]
            ---
            参见 [[紫微星]] 与 [[北斗]]。
            """),
            ("body-page", """
            ---
            title: 普通笔记
            tags: [天文]
            ---
            正文提到了紫微星的一些细节。
            """),
        ]
        for (name, md) in cases {
            try md.write(toFile: (dir as NSString).appendingPathComponent("\(name).md"),
                         atomically: true, encoding: .utf8)
        }
        XCTAssertEqual(try store.sync(), 4)
        XCTAssertEqual(store.pageCount(), 4)

        let hits = try store.search(query: "紫微星", limit: 10)
        XCTAssertEqual(hits.count, 4)
        let scoreOf = { (name: String) -> Double in
            hits.first { $0.filePath.hasSuffix("\(name).md") }?.relevance ?? -1
        }
        XCTAssertGreaterThan(scoreOf("title-page"), scoreOf("tags-page"))
        XCTAssertGreaterThan(scoreOf("tags-page"), scoreOf("links-page"))
        XCTAssertGreaterThan(scoreOf("links-page"), scoreOf("body-page"))
        XCTAssertEqual(MemWikiStore.fieldWeights, [10.0, 5.0, 3.0, 1.0])

        // 清洗后双链与标题/标签均被正确解析。
        let record = WikiPageParser.parse(markdown: cases[2].1,
                                          filePath: (dir as NSString).appendingPathComponent("links-page.md"))
        XCTAssertEqual(record.title, "星系关系")
        XCTAssertTrue(record.tags.contains("天文"))
        XCTAssertTrue(record.links.contains("紫微星"))
        XCTAssertFalse(record.body.contains("[["))
    }

    /// 命中后回读 markdown 原文；增量同步与删除清理。
    func testReadOriginalAndIncrementalSync() throws {
        let workspace = tempWorkspace("read")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let path = try store.write(title: "用户偏好", body: "用户偏好深色主题\n关联 [[界面风格]]",
                                   tags: ["偏好", "主题"], type: .preference)
        XCTAssertTrue(path.hasSuffix("/memwiki/用户偏好.md"))
        let hits = try store.search(query: "深色主题", limit: 5)
        XCTAssertEqual(hits.first?.filePath, path)
        XCTAssertTrue(store.readOriginal(filePath: path)?.contains("用户偏好深色主题") ?? false)
        // 指纹未变 → 增量同步无新增。
        XCTAssertEqual(try store.sync(), 0)
        try FileManager.default.removeItem(atPath: path)
        XCTAssertEqual(try store.sync(), 0)
        XCTAssertEqual(store.pageCount(), 0)
    }

    /// 生命周期：过期遗忘（检索不再采用）、长期未用归档（可主动搜不自动注入）、反复使用提权。
    func testLifecycleForgottenArchivedAndPromotion() throws {
        let workspace = tempWorkspace("lifecycle")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let now = Date()
        let expired = MemWikiMeta(type: .taskStatus, knownAt: now.addingTimeInterval(-10 * 86_400),
                                  effectiveAt: now.addingTimeInterval(-10 * 86_400),
                                  ttlDays: 0.5, importance: 0.8)
        let idle = MemWikiMeta(type: .episode, knownAt: now.addingTimeInterval(-100 * 86_400),
                               effectiveAt: now.addingTimeInterval(-100 * 86_400),
                               ttlDays: 365, importance: 0.6,
                               lastUsedAt: now.addingTimeInterval(-90 * 86_400))
        let fresh = MemWikiMeta(type: .procedure, knownAt: now, ttlDays: 365, importance: 0.5)
        let p1 = try store.write(title: "过期任务", body: "阶段性临时进度", meta: expired)
        let p2 = try store.write(title: "旧情节", body: "一次性的项目复盘", meta: idle)
        let p3 = try store.write(title: "有效流程", body: "可复用的检索流程", meta: fresh)

        let result = store.maintain(now: now)
        XCTAssertEqual(result.forgotten, 1)
        XCTAssertEqual(result.archived, 1)

        // 遗忘的不被检索采用；归档的可主动搜到但不自动注入。
        let active = try store.search(query: "过期任务", limit: 5, includeArchived: false)
        XCTAssertFalse(active.contains { $0.filePath == p1 })
        let all = try store.search(query: "过期任务", limit: 5, includeArchived: true)
        XCTAssertFalse(all.contains { $0.filePath == p1 }, "遗忘的记忆任何检索都不采用")
        XCTAssertEqual(try store.search(query: "旧情节", limit: 5,
                                        includeArchived: false).first?.filePath, nil)
        XCTAssertEqual(try store.search(query: "旧情节", limit: 5,
                                        includeArchived: true).first?.filePath, p2)

        // 反复使用 → 提权。
        let before = store.allPages().first { $0.filePath == p3 }?.meta.importance ?? 0
        store.recordUse(filePaths: Array(repeating: p3, count: 5))
        let after = store.allPages().first { $0.filePath == p3 }?.meta.importance ?? 0
        XCTAssertGreaterThan(after, before)
    }

    /// 融合打分：相关性 + 新近度 + 重要性 + 历史使用率。
    func testFusedScoreCombinesSignals() {
        let now = Date()
        let base = MemWikiMeta(knownAt: now, importance: 0.5, useCount: 0)
        let boosted = MemWikiMeta(knownAt: now, importance: 0.9, useCount: 10)
        let old = MemWikiMeta(knownAt: now.addingTimeInterval(-100 * 86_400),
                              effectiveAt: now.addingTimeInterval(-100 * 86_400),
                              importance: 0.5)
        XCTAssertGreaterThan(MemWikiStore.fusedScore(relevance: 4, meta: boosted, now: now),
                             MemWikiStore.fusedScore(relevance: 4, meta: base, now: now))
        XCTAssertGreaterThan(MemWikiStore.fusedScore(relevance: 4, meta: base, now: now),
                             MemWikiStore.fusedScore(relevance: 4, meta: old, now: now))
    }

    /// 抽取器：安全排除、允许空输出、JSON 解析。
    func testExtractionGuardsAndParsing() {
        XCTAssertTrue(MemWikiLifecycle.shouldExclude("api_key=sk-abcdef123456"))
        XCTAssertTrue(MemWikiLifecycle.shouldExclude("密码: mysecret"))
        XCTAssertTrue(MemWikiLifecycle.shouldExclude("<tool_data name=\"web_scan\">正文"))
        XCTAssertFalse(MemWikiLifecycle.shouldExclude("用户偏好使用深色主题"))

        let items = MemWikiLifecycle.parseItems("""
        ```json
        [{"title":"用户偏好","body":"偏好深色主题","type":"preference","tags":["主题"],"ttl_days":3650}]
        ```
        """)
        XCTAssertEqual(items.count, 1)
        XCTAssertEqual(items.first?.type, .preference)
        XCTAssertEqual(items.first?.ttlDays, 3650)
        XCTAssertTrue(MemWikiLifecycle.parseItems("[]").isEmpty)
    }

    /// 4h 自动抽取链路：对话历史 → 抽取 → memwiki 入库，允许空输出且避免重复。
    func testFourHourExtractionIntoMemWiki() async throws {
        XCTAssertEqual(FactExtractionWorker.interval, 4 * 3_600)
        let workspace = tempWorkspace("4h")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let transcript = """
        USER: 我是一个 iOS 工程师，偏好深色主题，之后写 Swift 代码请用中文注释。
        AGENT: 好的，已记录你的偏好。
        """
        let json = """
        [{"title":"用户画像","body":"用户是 iOS 工程师，偏好深色主题 [[界面风格]]",
          "type":"profile","tags":["画像","职业"],"ttl_days":3650,"importance":0.9}]
        """
        let collect: ([ChatMessage], Double) async -> String = { _, _ in json }
        let written = await MemWikiLifecycle.extract(transcript: transcript,
                                                     store: store, collect: collect)
        XCTAssertEqual(written, 1)
        let hits = try store.search(query: "iOS 工程师", limit: 5)
        XCTAssertEqual(hits.first?.meta.type, .profile)
        XCTAssertTrue(store.readOriginal(filePath: hits.first?.filePath ?? "")?
            .contains("[[界面风格]]") ?? false)

        // 再次抽取同一内容：对比已有记忆后不重复写入。
        let again = await MemWikiLifecycle.extract(transcript: transcript,
                                                   store: store, collect: collect)
        XCTAssertEqual(again, 0)

        // 抽取器允许输出空数组（不硬凑记忆）。
        let empty = await MemWikiLifecycle.extract(transcript: transcript,
                                                   store: store, collect: { _, _ in "[]" })
        XCTAssertEqual(empty, 0)
    }

    /// Dreaming：CONFLICT 标注不得破坏 YAML frontmatter，且容忍 ```json 围栏。
    func testDreamingPreservesFrontmatterAndToleratesFence() async throws {
        let workspace = tempWorkspace("dream")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let p1 = try store.write(title: "主题偏好", body: "用户偏好深色主题 [[界面风格]]",
                                 tags: ["偏好", "主题"], type: .preference)
        _ = try store.write(title: "主题冲突", body: "用户偏好浅色主题 [[界面风格]]",
                            tags: ["偏好", "主题"], type: .preference)
        let collect: ([ChatMessage], Double) async -> String = { _, _ in
            "```json\n{\"conflict\": true, \"duplicate\": false, \"reason\": \"主题相反\"}\n```"
        }
        let result = await MemWikiLifecycle.dream(store: store, collect: collect)
        XCTAssertEqual(result.reviewed, 2)
        let marked = store.readOriginal(filePath: p1) ?? ""
        let record = WikiPageParser.parse(markdown: marked, filePath: p1)
        XCTAssertTrue(marked.contains("CONFLICT:"), "应标注冲突")
        XCTAssertEqual(record.title, "主题偏好", "frontmatter 必须完好")
        XCTAssertTrue(record.tags.contains("偏好"))
        XCTAssertTrue(record.links.contains("界面风格"))
        XCTAssertTrue(marked.hasPrefix("---"), "frontmatter 必须在文件首行")
    }

    /// Dreaming 改写文件触发 sync 后，运行时状态（归档/提权/使用次数）不得被重置。
    func testSyncPreservesRuntimeLifecycleState() async throws {
        let workspace = tempWorkspace("runtime")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let now = Date()
        let idleMeta = MemWikiMeta(type: .preference,
                                   knownAt: now.addingTimeInterval(-100 * 86_400),
                                   effectiveAt: now.addingTimeInterval(-100 * 86_400),
                                   ttlDays: 365, importance: 0.5,
                                   lastUsedAt: now.addingTimeInterval(-90 * 86_400))
        let p1 = try store.write(title: "主题偏好", body: "用户偏好深色主题 [[界面风格]]",
                                 tags: ["偏好", "主题"], type: .preference, meta: idleMeta)
        _ = try store.write(title: "主题冲突", body: "用户偏好浅色主题 [[界面风格]]",
                            tags: ["偏好", "主题"], type: .preference)
        // 人为制造归档 / 提权 / 使用次数。
        let maint = store.maintain(now: now)
        XCTAssertEqual(maint.archived, 1)
        for _ in 0..<4 { store.recordUse(filePaths: [p1]) }

        let before = store.allPages().first { $0.filePath == p1 }?.meta
        XCTAssertEqual(before?.status, .archived)
        XCTAssertEqual(before?.useCount, 4)

        // Dreaming 标注 CONFLICT → 写文件 → sync。
        let collect: ([ChatMessage], Double) async -> String = { _, _ in
            "{\"conflict\": true, \"duplicate\": false, \"reason\": \"主题相反\"}"
        }
        _ = await MemWikiLifecycle.dream(store: store, collect: collect)
        let after = store.allPages().first { $0.filePath == p1 }?.meta
        XCTAssertEqual(after?.status, .archived, "sync 不得重置归档状态")
        XCTAssertEqual(after?.useCount, 4, "sync 不得清零使用次数")
        XCTAssertEqual(after?.importance, before?.importance, "sync 不得重置提权分数")
    }

    /// Dreaming 默认开启（独立于默认关闭的 memoryTidyEnabled），配置可往返。
    func testDreamingEnabledByDefault() throws {
        let config = AgentConfig()
        XCTAssertTrue(config.memoryWikiDreamingEnabled)
        XCTAssertFalse(config.memoryTidyEnabled)
        XCTAssertEqual(config.export()["memory_wiki_dreaming_enabled"] as? Bool, true)
        let path = NSTemporaryDirectory() + "memwiki-config-\(UUID().uuidString).json"
        defer { try? FileManager.default.removeItem(atPath: path) }
        try """
        {"memory_wiki_dreaming_enabled": false}
        """.write(toFile: path, atomically: true, encoding: .utf8)
        let loaded = AgentConfig.load(path)
        XCTAssertFalse(loaded.memoryWikiDreamingEnabled)
    }

    /// Dreaming：duplicate 不写元评论污染正文；conflict 补相关双链且无自指。
    func testDreamingDoesNotPolluteOnDuplicateAndLinksOnConflict() async throws {
        let workspace = tempWorkspace("dreamlinks")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let p1 = try store.write(title: "主题偏好", body: "用户偏好深色主题",
                                 tags: ["偏好"], type: .preference)
        _ = try store.write(title: "主题冲突", body: "用户偏好浅色主题",
                            tags: ["偏好"], type: .preference)
        // duplicate=true 时不得把模型元评论写进正文。
        let dup: ([ChatMessage], Double) async -> String = { _, _ in
            "{\"conflict\": false, \"duplicate\": true, \"reason\": \"与提供的相关记忆第一条完全一致\"}"
        }
        _ = await MemWikiLifecycle.dream(store: store, collect: dup)
        let afterDup = store.readOriginal(filePath: p1) ?? ""
        XCTAssertFalse(afterDup.contains("DUPLICATE:"))
        XCTAssertFalse(afterDup.contains("相关记忆第一条"))

        // conflict=true 时补入相关记忆双链，且不含自指 [[主题偏好]]。
        let conflict: ([ChatMessage], Double) async -> String = { _, _ in
            "{\"conflict\": true, \"duplicate\": false, \"reason\": \"主题相反\"}"
        }
        _ = await MemWikiLifecycle.dream(store: store, collect: conflict)
        let marked = store.readOriginal(filePath: p1) ?? ""
        XCTAssertTrue(marked.contains("CONFLICT:"))
        XCTAssertTrue(marked.contains("[[主题冲突]]"), "应补入相关记忆双链")
        XCTAssertFalse(marked.contains("[[主题偏好]]"), "不得补自指双链")
        XCTAssertEqual(WikiPageParser.parse(markdown: marked, filePath: p1).title, "主题偏好")
    }

    /// 输入清洗与硬校验：系统提示/工具清单不进记忆，profile 不得误标助手能力。
    func testSanitizeTranscriptAndSystemPromptRejection() async {
        let raw = """
        @@SESSION-BEGIN
        @@SYSTEM
        You are base-agent, 工具列表与能力概览...
        @@TURN-PROMPT
        [System] 知识库分区说明
        @@USER
        我是一名 iOS 工程师，平时偏好深色主题，之后写 Swift 代码请用中文注释。
        @@TOOL
        {"output": "工具原始输出"}
        @@ASSISTANT-RESPONSE
        好的，已记录。
        @@SESSION-END
        """
        let cleaned = MemWikiLifecycle.sanitizeTranscript(raw)
        XCTAssertTrue(cleaned.contains("我是一名 iOS 工程师"))
        XCTAssertFalse(cleaned.contains("base-agent"))
        XCTAssertFalse(cleaned.contains("工具原始输出"))
        XCTAssertFalse(cleaned.contains("[System]"))

        XCTAssertTrue(MemWikiLifecycle.shouldExclude("工具列表与能力概览"))
        XCTAssertTrue(MemWikiLifecycle.shouldExclude("作为基座智能体，具备代码执行、文件操作能力"))
        XCTAssertFalse(MemWikiLifecycle.isPlausibleProfile(title: "工具列表与能力概览",
                                                           body: "具备代码执行、文件操作等功能"))
        XCTAssertTrue(MemWikiLifecycle.isPlausibleProfile(title: "用户职业",
                                                          body: "用户是 iOS 工程师，偏好深色主题"))
    }

    /// 校验规则：不误杀流程性 JSON 配方，拦截寒暄与敏感信息。
    func testExtractionValidationPrecision() {
        let recipe = "调用配方：先 op=\"search\"，再传 {\"query\": \"xxx\"} 获取结果并汇总。"
        XCTAssertFalse(MemWikiLifecycle.shouldExclude(recipe))
        XCTAssertTrue(MemWikiLifecycle.isTrivialChatter("好的。"))
        XCTAssertFalse(MemWikiLifecycle.isTrivialChatter("用户偏好深色主题并拒绝弹窗广告"))
        XCTAssertNotNil(MemWikiLifecycle.parseJSONObject(
            "```json\n{\"conflict\": false}\n```"))
    }

    /// `_index.md` 导航索引：确定性重建、不被当成词条入库、外部编辑后同步刷新。
    func testIndexFileGenerationAndExclusion() throws {
        let workspace = tempWorkspace("index")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let indexPath = (store.directory as NSString).appendingPathComponent("_index.md")
        _ = try store.write(title: "用户技术偏好", body: "用户是 iOS 工程师，偏好深色主题",
                            tags: ["画像"], type: .profile)
        XCTAssertTrue(FileManager.default.fileExists(atPath: indexPath))
        let index = try String(contentsOfFile: indexPath, encoding: .utf8)
        XCTAssertTrue(index.contains("[用户技术偏好](用户技术偏好.md)"))
        XCTAssertTrue(index.contains("共 1 条"))
        XCTAssertTrue(index.contains("## 使用说明"))
        XCTAssertTrue(index.contains("- 新增："))
        XCTAssertEqual(store.pageCount(), 1, "_index.md 不得被当记忆词条入库")

        // 外部软件新增词条 → sync 后索引刷新。
        let external = (store.directory as NSString).appendingPathComponent("外部新增.md")
        try """
        ---
        title: 外部新增
        tags: [外部]
        type: constraint
        ---
        禁止在正式答复中输出工具原始 JSON。
        """.write(toFile: external, atomically: true, encoding: .utf8)
        XCTAssertEqual(try store.sync(), 1)
        let updated = try String(contentsOfFile: indexPath, encoding: .utf8)
        XCTAssertTrue(updated.contains("[外部新增](外部新增.md)"))
        XCTAssertTrue(updated.contains("共 2 条"))
        XCTAssertEqual(store.pageCount(), 2)

        // 外部删除词条 → 索引与 FTS 同步清理。
        try FileManager.default.removeItem(atPath: external)
        XCTAssertEqual(try store.sync(), 0)
        let afterDelete = try String(contentsOfFile: indexPath, encoding: .utf8)
        XCTAssertFalse(afterDelete.contains("外部新增.md"))
        XCTAssertEqual(store.pageCount(), 1)
    }

    /// 端到端质量：含系统提示/工具清单的真实 transcript 只抽取用户独有信息，
    /// 无用户独有信息时输出 [] 不硬凑；写入通道同样拒绝系统提示内容。
    func testEndToEndMemoryQualityGuards() async throws {
        let workspace = tempWorkspace("quality")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }

        let transcript = """
        @@SYSTEM
        You are base-agent. 工具列表与能力概览：code_run, shell_run, file_tools, rag_tools。
        @@TURN-PROMPT
        [System] 知识库分区说明：社会、历史、自然科学。操作确认机制与典型使用场景。
        @@USER
        我是一名 iOS 工程师，偏好深色主题，之后写 Swift 代码请用中文注释，不要使用Objective-C。
        @@TOOL
        {"output": "工具原始输出"}
        @@ASSISTANT-RESPONSE
        好的，已记录。
        """
        // 抽取器即使拿到未剥离的 transcript，也只应产出用户独有信息。
        let collected: ([ChatMessage]) -> String = { messages in
            let prompt = messages.last?.content ?? ""
            XCTAssertFalse(prompt.contains("工具列表与能力概览"), "系统提示不得进入抽取提示")
            XCTAssertTrue(prompt.contains("我是一名 iOS 工程师"))
            return """
            [{"title":"工具列表与能力概览","body":"作为基座智能体具备代码执行、文件操作、知识检索等能力","type":"profile","tags":["工具"],"importance":1.0},
             {"title":"用户技术偏好","body":"用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释且不用 Objective-C。2026-12-24 知道并生效，长期有效。","type":"profile","tags":["画像","偏好"],"importance":0.9}]
            """
        }
        let written = await MemWikiLifecycle.extract(transcript: transcript,
                                                     store: store,
                                                     collect: { messages, _ in collected(messages) })
        XCTAssertEqual(written, 1, "系统提示类记忆应被拒收，只写入用户独有记忆")
        let all = store.allPages()
        XCTAssertEqual(all.count, 1)
        let realTitle = all.first.map { page in
            WikiPageParser.parse(markdown: store.readOriginal(filePath: page.filePath) ?? "",
                                 filePath: page.filePath).title
        }
        XCTAssertEqual(realTitle, "用户技术偏好")
        XCTAssertEqual(all.first?.2.type, .profile)

        // 空输出（只执行任务、无用户独有信息）不硬凑。
        let empty = await MemWikiLifecycle.extract(transcript: transcript,
                                                   store: store, collect: { _, _ in "[]" })
        XCTAssertEqual(empty, 0)

        // 写入通道：拒绝系统提示内容，非法 profile 降级。
        let write = MemWikiWriteTool(store: store)
        let rejected = try await write.run([
            "title": .string("工具分类详解"),
            "body": .string("工具分为代码执行、文件操作、网络连接与搜索等类别。"),
            "type": .string("profile"),
        ])
        XCTAssertFalse(rejected.success)
        let downgraded = try await write.run([
            "title": .string("系统操作说明"),
            "body": .string("项目 X 的构建命令见 README，每次发版前需要跑全量测试并核对版本号。"),
            "type": .string("profile"),
        ])
        XCTAssertTrue(downgraded.success, downgraded.error)
        let pages = store.allPages()
        let downgradedPage = pages.first { page in
            let text = store.readOriginal(filePath: page.filePath) ?? ""
            return WikiPageParser.parse(markdown: text, filePath: page.filePath).title == "系统操作说明"
        }
        XCTAssertEqual(downgradedPage?.2.type, .episode, "非用户画像内容不得常驻注入")
    }

    /// long_memory 工具：search 命中后返回 markdown 原文，read/list/write 可用。
    func testLongMemoryWikiTools() async throws {
        let workspace = tempWorkspace("tools")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        var config = AgentConfig()
        config.workspace = workspace
        let store = try makeStore(workspace)
        defer { store.close() }
        let written = try store.write(title: "用户职业", body: "用户是 iOS 工程师\n相关 [[技术栈]]",
                                      tags: ["画像", "职业"], type: .profile)

        let search = MemWikiSearchTool(store: store)
        let hit = try await search.run(["query": .string("iOS 工程师")])
        XCTAssertTrue(hit.success, hit.error)
        XCTAssertTrue(hit.output.contains("用户是 iOS 工程师"), "应返回 markdown 原文")

        let read = MemWikiReadTool(store: store)
        let got = try await read.run(["path": .string(written)])
        XCTAssertTrue(got.success)
        XCTAssertTrue(got.output.contains("[[技术栈]]"))

        let list = MemWikiListTool(store: store)
        let listed = try await list.run([:])
        XCTAssertTrue(listed.output.contains("用户职业"))

        let write = MemWikiWriteTool(store: store)
        let created = try await write.run([
            "title": .string("工具配方"),
            "body": .string("先用 [[rag_tools]] 查大纲确认文档名，再按章节检索具体切片。"),
            "type": .string("procedure"),
        ])
        XCTAssertTrue(created.success, created.error)
    }

    /// `_index.md` 绝不污染记忆：排除入库、检索不命中、词条标题不能覆盖它。
    func testIndexFileNeverPollutesMemory() throws {
        let workspace = tempWorkspace("nopollute")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let indexPath = (store.directory as NSString).appendingPathComponent("_index.md")
        try """
        ---
        title: 记忆 Wiki 索引
        ---
        # 记忆 Wiki 索引
        索引导航专用关键词苍穹检索词，仅供外部软件查看与修改记忆。
        """.write(toFile: indexPath, atomically: true, encoding: .utf8)
        XCTAssertEqual(try store.sync(), 0)
        XCTAssertEqual(store.pageCount(), 0)
        XCTAssertTrue(try store.search(query: "苍穹检索词").isEmpty)
        XCTAssertFalse(store.hasTitleKey(MemWikiLifecycle.normalizedTitleKey("记忆 Wiki 索引")))

        // 标题 slugify 不允许 `_` 开头，绝不能覆盖 _index.md。
        XCTAssertNotEqual(MemWikiStore.slugify("_index"), "_index")
        XCTAssertFalse(MemWikiStore.slugify("_index").hasPrefix("_"))
        _ = try store.write(title: "_index", body: "用户明确的发布检查清单与要求。")
        XCTAssertTrue((try FileManager.default.contentsOfDirectory(atPath: store.directory))
            .contains("_index.md"))
        // 索引由 sync 确定性重建，但绝不会被标题为 _index 的词条覆盖或写入记忆正文。
        let rebuiltIndex = try String(contentsOfFile: indexPath, encoding: .utf8)
        XCTAssertTrue(rebuiltIndex.contains("# 记忆 Wiki 索引"))
        XCTAssertTrue(rebuiltIndex.contains("## 使用说明"))
        XCTAssertFalse(rebuiltIndex.contains("用户明确的发布检查清单与要求。"))
        XCTAssertFalse(try store.search(query: "苍穹检索词").contains {
            $0.filePath == indexPath
        })
        XCTAssertEqual(store.pageCount(), 1)
    }

    /// 标题归一化、正文近重复、覆写保护与重复行清理（对齐 WikiBuilder 护栏）。
    func testWikiQualityGuardPrimitives() {
        XCTAssertEqual(MemWikiLifecycle.normalizedTitleKey("用户技术偏好！"),
                       MemWikiLifecycle.normalizedTitleKey("用户技术偏好"))
        XCTAssertTrue(MemWikiLifecycle.hasMetaCommentary("DUPLICATE: 与提供的相关记忆第一条一致"))
        XCTAssertTrue(MemWikiLifecycle.hasMetaCommentary("与已有记忆一致，无需新增"))
        XCTAssertFalse(MemWikiLifecycle.hasMetaCommentary("用户要求发布前运行全量测试"))
        XCTAssertTrue(MemWikiLifecycle.isNearDuplicate(
            oldBody: "用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释。",
            newBody: "用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释"))
        XCTAssertFalse(MemWikiLifecycle.isNearDuplicate(
            oldBody: "用户偏好深色主题并长期使用深色终端配色",
            newBody: "用户要求发版前运行全量测试并核对版本号"))
        XCTAssertTrue(MemWikiLifecycle.shouldSkipOverwrite(
            oldBody: String(repeating: "用户要求发布前核对版本号并跑全量测试。", count: 10),
            newBody: "一句话"))
        XCTAssertEqual(MemWikiLifecycle.cleanBody("""
        第一行重复内容测试
        第一行重复内容测试


        第二行不同内容测试
        """), "第一行重复内容测试\n\n第二行不同内容测试")
    }

    /// 抽取：标题变体、换标题复写同一事实、对已有记忆的元评论均拒收，只写真正增量。
    func testExtractionDedupesTitleVariantsAndRejectsMetaCommentary() async throws {
        let workspace = tempWorkspace("dedupe")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        _ = try store.write(title: "用户技术偏好",
                            body: "用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释。",
                            tags: ["画像"], type: .profile)
        let transcript = """
        USER: 我是 iOS 工程师，偏好深色主题，发版前一定要跑全量测试。
        AGENT: 好的。
        """
        let json = """
        [{"title":"用户技术偏好！","body":"用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释。","type":"profile"},
         {"title":"主题偏好总结","body":"用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释。","type":"preference"},
         {"title":"元评论","body":"DUPLICATE: 与提供的相关记忆第一条一致，用户偏好深色主题。","type":"preference"},
         {"title":"发布检查约束","body":"用户要求发版前必须运行全量测试并核对版本号，禁止跳过测试步骤。","type":"constraint"}]
        """
        let written = await MemWikiLifecycle.extract(transcript: transcript,
                                                     store: store,
                                                     collect: { _, _ in json })
        XCTAssertEqual(written, 1, "只应写入真正的新增约束")
        XCTAssertEqual(store.pageCount(), 2)
        let titles = store.allPages().map { page in
            WikiPageParser.parse(markdown: store.readOriginal(filePath: page.filePath) ?? "",
                                 filePath: page.filePath).title
        }
        XCTAssertTrue(titles.contains("发布检查约束"))
        XCTAssertFalse(titles.contains("元评论"))
        XCTAssertFalse(titles.contains("主题偏好总结"))
    }

    /// 写入工具：短正文覆写保护、归一化标题判重、正文近重复拒收。
    func testWriteToolOverwriteAndDuplicateProtection() async throws {
        let workspace = tempWorkspace("writeprotect")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let write = MemWikiWriteTool(store: store)
        let longBody = String(repeating: "用户要求发版前运行全量测试并核对版本号，不得跳过。", count: 6)
        let first = try await write.run([
            "title": .string("用户工作流"), "body": .string(longBody),
            "type": .string("procedure"),
        ])
        XCTAssertTrue(first.success, first.error)

        // 大幅缩短正文 → 拒绝覆写。
        let shorter = try await write.run([
            "title": .string("用户工作流"), "body": .string("用户要求发版前跑测试。"),
            "type": .string("procedure"),
        ])
        XCTAssertFalse(shorter.success)

        // 不同路径但标题归一化后相同 → 拒绝重复新建。
        let sameTitle = try await write.run([
            "title": .string("用户 工作流"),
            "body": .string(longBody + " 追加一条新的说明文字以区别于原词条的正文长度。"),
            "type": .string("procedure"),
        ])
        XCTAssertFalse(sameTitle.success)

        // 换标题复写同一正文 → 近重复拒收。
        let nearDup = try await write.run([
            "title": .string("发版流程说明"), "body": .string(longBody),
            "type": .string("procedure"),
        ])
        XCTAssertFalse(nearDup.success)
        XCTAssertEqual(store.pageCount(), 1)
    }

    /// Dreaming：清理退化页 + 确定性归并近重复词条并保留双链与 frontmatter。
    func testDreamingPurgesDegeneratePagesAndMergesDuplicates() async throws {
        let workspace = tempWorkspace("consolidate")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let body = "用户偏好深色主题，要求代码编辑器与终端界面均使用深色配色方案并长期保持一致。"
        let keep = try store.write(title: "界面主题偏好", body: body,
                                   tags: ["偏好"], type: .preference)
        _ = try store.write(title: "深色主题配置", body: body,
                            tags: ["主题"], type: .preference)
        _ = try store.write(title: "元评论垃圾", body: "DUPLICATE: 与提供的相关记忆第一条一致",
                            tags: ["垃圾"], type: .episode)
        _ = try store.write(title: "第三方引用", body: "详见 [[深色主题配置]] 的说明。",
                            tags: ["关联"], type: .entity)

        _ = await MemWikiLifecycle.dream(store: store, collect: { _, _ in "{\"merges\":[]}" })
        XCTAssertEqual(store.pageCount(), 2, "近重复合并 + 退化页清理后应只剩 2 条")
        XCTAssertTrue(FileManager.default.fileExists(atPath: keep))
        let merged = store.readOriginal(filePath: keep) ?? ""
        XCTAssertTrue(merged.contains("合并自"))
        XCTAssertTrue(WikiPageParser.parse(markdown: merged, filePath: keep).tags.contains("主题"))
        let third = store.allPages().first {
            WikiPageParser.parse(markdown: store.readOriginal(filePath: $0.filePath) ?? "",
                                 filePath: $0.filePath).title == "第三方引用"
        }
        let thirdText = third.map { store.readOriginal(filePath: $0.filePath) ?? "" } ?? ""
        XCTAssertTrue(thirdText.contains("[[界面主题偏好]]"), "全库双链应改写到保留页")
        XCTAssertFalse(thirdText.contains("[[深色主题配置]]"))
    }

    /// 旧库迁移：memory_meta 无 title_key 列时补列并回填，不破坏运行时状态。
    func testLegacyDatabaseMigrationBackfillsTitleKey() throws {
        let workspace = tempWorkspace("migration")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        let dbPath = (store.directory as NSString).appendingPathComponent("index.sqlite")
        store.close()
        let db = try SQLiteDatabase(path: dbPath)
        try db.execute("DROP INDEX IF EXISTS idx_memory_meta_title_key")
        try db.execute("ALTER TABLE memory_meta DROP COLUMN title_key")
        try db.execute("DELETE FROM memory_meta")
        try db.execute("DELETE FROM memory_sync")
        try db.execute("DELETE FROM memory")
        db.close()

        let legacyPage = (store.directory as NSString).appendingPathComponent("旧库词条.md")
        try """
        ---
        title: 旧库词条
        tags: [历史]
        type: preference
        ---
        用户偏好深色主题，旧库升级后应能按标题归一化键判重。
        """.write(toFile: legacyPage, atomically: true, encoding: .utf8)
        // 用旧 stat_sig 模拟已同步，验证迁移会清空指纹并回填 title_key。
        let legacy = try SQLiteDatabase(path: dbPath)
        try legacy.execute("""
        INSERT INTO memory_sync(file_path, content_hash, stat_sig) VALUES(?, ?, ?)
        """, [.text(legacyPage), .text("old"), .text("old")])
        legacy.close()

        let reopened = try makeStore(workspace)
        defer { reopened.close() }
        XCTAssertEqual(try reopened.sync(), 1)
        XCTAssertNotNil(reopened.path(forTitleKey: MemWikiLifecycle.normalizedTitleKey("旧库词条！")))
        XCTAssertTrue(reopened.hasTitleKey(MemWikiLifecycle.normalizedTitleKey("旧库词条")))
    }

    /// 明确不进记忆的每一类都有确定性拦截，同时不误杀合法的用户独有记忆。
    func testExclusionCoversEveryDisallowedCategory() {
        let disallowed = [
            // 工具原始输出 / 定时抓取结果 / 一次性网页清单
            "今日抓取 CNN 首页前 5 条热点新闻，包含标题与链接。数据稳定，有效期 365 天。\n"
                + "1. 基辅圣诞停火 | https://edition.cnn.com/2026/12/24/a\n"
                + "2. 芯片法案 | https://edition.cnn.com/2026/12/24/b",
            "抓取结果：https://example.com/a 与 https://example.com/b 的标题与链接。",
            "<tool_data name=\"web_scan\">页面正文</tool_data>",
            // 中间推理链 / 内核计划块
            "<thinking>我需要先分析用户意图，再决定工具调用</thinking>",
            "[当前任务] Goal: 抓取新闻\nNow: 1. 使用 web_scan 抓取首页",
            "### [WORKING MEMORY]\n<key_info>已有 2026-12-07 新闻摘要</key_info>",
            // 密钥 / 凭证 / 敏感个人信息
            "client_secret=abcdef123456",
            "用户身份证号 110101199001011234 与银行卡号 6222",
            // 没有教训的失败尝试
            "web_scan keeps failing (truncated results)，本次未获取到内容。",
            // 未经确认的推断（小模型臆断稳定度与 TTL）
            "今日抓取 CNN 首页前 5 条热点新闻。数据稳定，有效期 365 天。",
        ]
        for text in disallowed {
            XCTAssertTrue(MemWikiLifecycle.shouldExclude(text), "应拒收：\(text.prefix(60))")
        }
        XCTAssertTrue(MemWikiLifecycle.isTrivialChatter("好的，已记录，谢谢。"))
        XCTAssertTrue(MemWikiLifecycle.isTrivialChatter("收到。已完成！"))

        let allowed = [
            "用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释。",
            "工具调用配方：先用 rag_tools 查大纲确认文档名，再按章节检索具体切片。",
            "用户要求发版前必须运行全量测试并核对版本号，禁止跳过。",
            "web_scan 结果常被截断，以后改用 playwright 脚本抓取，避免重复踩坑。",
            "用户要求写 Swift 时参考 https://example.com/style-guide 的命名约定。",
        ]
        for text in allowed {
            XCTAssertFalse(MemWikiLifecycle.shouldExclude(text), "不应误杀：\(text.prefix(60))")
        }
        XCTAssertFalse(MemWikiLifecycle.isTrivialChatter("用户偏好深色主题并拒绝弹窗广告"))
    }

    /// 真实定时新闻抓取会话：sanitizeTranscript 与抽取链路均不产出记忆。
    func testScheduledNewsCrawlProducesNoMemory() async throws {
        let workspace = tempWorkspace("news")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let transcript = """
        @@SESSION-BEGIN 1225_081244_007 | 2026-12-25 08:12:44
        @@SYSTEM e6f9f9 -> 2026-12-25-system.txt
        @@USER
        抓取 https://www.cnn.com 的今日热点新闻，列出前 5 条的标题和链接，直接把结果输出到对话里。
        @@TURN-PROMPT turn=34
        [System] 非平凡任务先 update_plan 登记 2~7 步
        ### [WORKING MEMORY]
        <key_info>CNN网络环境：已确认可访问</key_info>
        @@TOOL web_scan
        {"content": "CNN 首页原始 HTML"}
        @@AGENT
        Based on the existing CNN news data, here are the first 5 CNN news headlines and links:

        1. Scenes from Kyiv as Christmas ceasefire takes hold. | https://edition.cnn.com/2026/12/24/europe/ceasefire-ukraine-russia-hope-intl
        2. Trump says he'll sign bill restricting export of advanced chips | https://edition.cnn.com/2026/12/24/politics/trump-chip-bill
        3. Nvidia corporate structure | https://edition.cnn.com/2026/12/24/business/nvidia-unorthodox-corporate-structure
        4. Megaspeed criminal charges | https://edition.cnn.com/2026/12/24/business/megaspeed-criminal-charges-singapore-intl
        5. Winter storm delays flights | https://edition.cnn.com/2026/12/24/winter-storm-wallops-northeast-intl
        @@SESSION-END 1225_081244_007 | 2026-12-25 08:12:44
        """
        let cleaned = MemWikiLifecycle.sanitizeTranscript(transcript)
        XCTAssertFalse(cleaned.contains("edition.cnn.com"), "抓取结果整段不得进入抽取提示")
        XCTAssertFalse(cleaned.contains("WORKING MEMORY"))
        XCTAssertFalse(cleaned.contains("CNN 首页原始 HTML"))
        XCTAssertTrue(cleaned.contains("@@USER"))

        let pollutedJSON = """
        [{"title":"CNN 2026-12-24 头条新闻汇总","body":"今日抓取 CNN 首页前 5 条热点新闻，包含标题与链接。数据稳定，有效期 365 天。\\n1. 基辅圣诞停火 | https://edition.cnn.com/2026/12/24/a\\n2. 芯片出口 | https://edition.cnn.com/2026/12/24/b","type":"episode","tags":["news","cnn"],"ttl_days":365,"importance":0.8}]
        """
        let written = await MemWikiLifecycle.extract(transcript: transcript,
                                                     store: store,
                                                     collect: { _, _ in pollutedJSON })
        XCTAssertEqual(written, 0)
        XCTAssertEqual(store.pageCount(), 0)

        let writeTool = MemWikiWriteTool(store: store)
        let rejected = try await writeTool.run([
            "title": .string("CNN 2026-12-24 头条新闻汇总"),
            "body": .string("今日抓取 CNN 首页前 5 条热点新闻，包含标题与链接。数据稳定，有效期 365 天。\n1. 基辅圣诞停火 | https://edition.cnn.com/2026/12/24/a\n2. 芯片出口 | https://edition.cnn.com/2026/12/24/b"),
            "type": .string("episode"),
        ])
        XCTAssertFalse(rejected.success)
        XCTAssertEqual(store.pageCount(), 0)
    }

    /// 自动注入：先过纯相关性阈值，再做结构化过滤，避免高重要度但无关的记忆混入。
    func testAutoInjectionRelevanceThresholdAndStructuredFilter() throws {
        let workspace = tempWorkspace("autoinject")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let high = MemWikiMeta(knownAt: Date(), importance: 0.9)
        _ = try store.write(title: "用户技术偏好",
                            body: "用户偏好深色主题，要求 Swift 代码用中文注释。",
                            tags: ["画像"], type: .preference, meta: high)
        _ = try store.write(title: "发布检查约束",
                            body: "发布前必须运行全量测试并核对版本号。",
                            tags: ["约束"], type: .constraint, meta: high)
        let target = try store.write(title: "量子计算进展",
                                     body: "量子计算在纠错码方面取得新进展。",
                                     tags: ["科技"], type: .entity, meta: high)
        let candidateTypes = Set(MemWikiType.allCases).subtracting([.profile])
        let hits = try store.search(query: "量子计算", limit: 12,
                                    includeArchived: false, types: candidateTypes)
        let selected = hits.filter { hit in
            hit.relevance >= MemWikiStore.defaultMinRelevance
                && hit.score >= MemWikiStore.defaultAutoInjectThreshold
                && hit.meta.status == .active
        }
        XCTAssertEqual(selected.map(\.filePath), [target],
                       "实际命中：\(hits.map { "\($0.title)=\($0.relevance)" })")

        // 只共享高频词「用户」的问句，即使记忆重要度 0.9 也不得注入。
        let weak = try store.search(query: "用户是谁", limit: 12,
                                    includeArchived: false, types: candidateTypes)
        let weakSelected = weak.filter { hit in
            hit.relevance >= MemWikiStore.defaultMinRelevance
                && hit.score >= MemWikiStore.defaultAutoInjectThreshold
        }
        XCTAssertTrue(weakSelected.isEmpty,
                      "弱相关不得注入：\(weak.map { "\($0.title)=\($0.relevance)" })")
    }

    /// TTL 上限、一次性临时数值、稳定性元数据与外部 ISO8601 日期兼容。
    func testTTLCapsEphemeralDataAndStabilityMetadata() async throws {
        XCTAssertEqual(MemWikiLifecycle.clampedTTLDays(type: .episode, raw: 365), 60)
        XCTAssertEqual(MemWikiLifecycle.clampedTTLDays(type: .taskStatus, raw: 30), 2)
        XCTAssertEqual(MemWikiLifecycle.clampedTTLDays(type: .preference, raw: 3650), 3650)
        XCTAssertTrue(MemWikiLifecycle.isEphemeralData("今日气温 23 度，航班延误 5500+。"))
        XCTAssertFalse(MemWikiLifecycle.isEphemeralData("用户要求温度超过 26 度时提醒。"))
        XCTAssertTrue(MemWikiLifecycle.isUnconfirmedInference(
            "用户要求抓取今日热点。数据稳定，有效期 365 天。"))

        let workspace = tempWorkspace("ttlcap")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let transcript = """
        USER: 我是一个 iOS 工程师，偏好深色主题，之后写 Swift 代码请用中文注释。
        AGENT: 好的。
        """
        let json = """
        [{"title":"代码注释偏好","body":"用户要求 Swift 代码使用中文注释。2026-12-25 知道并生效。","type":"episode","ttl_days":365,"importance":0.95}]
        """
        let written = await MemWikiLifecycle.extract(transcript: transcript,
                                                     store: store,
                                                     collect: { _, _ in json })
        XCTAssertEqual(written, 1)
        let page = store.allPages().first
        XCTAssertEqual(page?.2.ttlDays, 60, "episode 的 TTL 不得被小模型放大到 365 天")
        XCTAssertLessThanOrEqual(page?.2.importance ?? 1, 0.9)
        let markdown = page.map { store.readOriginal(filePath: $0.filePath) ?? "" } ?? ""
        XCTAssertTrue(markdown.contains("stability: volatile"))
        XCTAssertFalse(MemWikiType.episode.isStable)
        XCTAssertTrue(MemWikiType.preference.isStable)

        // 外部软件以 ISO8601 编辑 frontmatter 时双时间轴仍能正确解析。
        let external = (store.directory as NSString).appendingPathComponent("外部编辑.md")
        try """
        ---
        title: 外部编辑
        known_at: 2020-01-15T10:30:00Z
        effective_at: 2020-01-15
        ttl_days: 30
        ---
        用户要求发布前核对版本号。
        """.write(toFile: external, atomically: true, encoding: .utf8)
        XCTAssertEqual(try store.sync(), 1)
        let meta = store.allPages().first {
            $0.filePath == external
        }?.2
        XCTAssertEqual(meta?.knownAt.timeIntervalSince1970 ?? 0,
                       1_579_084_200, accuracy: 60)
    }

    /// 抽取前对比已有记忆：@@USER 骨架的用户原话必须被正确提取并注入提示词。
    func testExtractionReferenceQueryParsesUserBlocks() async throws {
        let raw = """
        @@USER
        我是 iOS 工程师，偏好深色主题，之后写 Swift 代码请用中文注释。
        @@AGENT
        好的，已记录。
        """
        XCTAssertEqual(MemWikiLifecycle.userReferenceQuery(from: raw),
                       "我是 iOS 工程师，偏好深色主题，之后写 Swift 代码请用中文注释。")
        XCTAssertEqual(MemWikiLifecycle.userReferenceQuery(from: "USER: 用户偏好深色主题\nAGENT: 好的"),
                       "用户偏好深色主题")

        let workspace = tempWorkspace("refquery")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        _ = try store.write(title: "用户技术偏好",
                            body: "用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释。",
                            tags: ["画像"], type: .profile)

        var promptSeen = ""
        let collect: ([ChatMessage], Double) async -> String = { messages, _ in
            promptSeen = messages.last?.content ?? ""
            return "[]"
        }
        let written = await MemWikiLifecycle.extract(transcript: raw,
                                                     store: store, collect: collect)
        XCTAssertEqual(written, 0)
        XCTAssertTrue(promptSeen.contains("用户技术偏好"),
                      "已有记忆应作为对比参考进入抽取提示词：\(promptSeen.suffix(300))")
    }

    /// 单批多条记忆的批量写入：一次 sync 后 FTS、title_key 与 _index.md 全部一致。
    func testBatchExtractionSyncsIndexConsistently() async throws {
        let workspace = tempWorkspace("batchsync")
        defer { try? FileManager.default.removeItem(atPath: workspace) }
        let store = try makeStore(workspace)
        defer { store.close() }
        let transcript = """
        USER: 我是 iOS 工程师，偏好深色主题，发版前必须全量测试，禁止用 Objective-C。
        AGENT: 好的，已记录。
        """
        let json = """
        [{"title":"用户技术画像","body":"用户是 iOS 工程师，偏好深色主题，要求 Swift 代码用中文注释。","type":"profile","ttl_days":3650},
         {"title":"发版测试约束","body":"用户要求每次发版前必须运行全量测试并核对版本号，禁止跳过。","type":"constraint","ttl_days":730},
         {"title":"语言选择约束","body":"用户明确要求新项目使用 Swift，禁止使用 Objective-C 编写新代码。","type":"constraint","ttl_days":730}]
        """
        let written = await MemWikiLifecycle.extract(transcript: transcript,
                                                     store: store,
                                                     collect: { _, _ in json })
        XCTAssertEqual(written, 3)
        XCTAssertEqual(store.pageCount(), 3)
        XCTAssertTrue(store.hasTitleKey(MemWikiLifecycle.normalizedTitleKey("发版测试约束")))
        let index = try String(contentsOfFile:
            (store.directory as NSString).appendingPathComponent("_index.md"), encoding: .utf8)
        XCTAssertTrue(index.contains("共 3 条"))
        XCTAssertTrue(index.contains("[用户技术画像](用户技术画像.md)"))
        XCTAssertEqual(try store.search(query: "发版前必须运行全量测试", limit: 5).count, 1)
    }
}
