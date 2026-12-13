import Foundation
import XCTest
@testable import BaseAgentCore

/// 真机验证 harness（WIKI_REAL_EXTRACT=1 才运行）：
/// 用本地 GGUF 模型对真实知识库切片跑完整 wiki 构建链——多轮补抽抽取 →
/// 归并 → 分层抽样质检 + 疑点修复 → escalations/_index/SKILL → FTS 索引 →
/// 构建报告，最后输出覆盖与质量统计（页数 / 复读残留 / 变体页 / 质检结论）。
final class WikiRealExtractionValidationTests: XCTestCase {

    /// 测试专用空嵌入 provider：listChunkRefs 只读切片表，不产生向量。
    private final class NullEmbedding: EmbeddingProvider {
        let identifier = "null"
        let dimension = 4
        let maxConcurrentRuns = 1
        func embedDocuments(_ texts: [String]) async throws -> [[Float]] {
            texts.map { _ in [Float](repeating: 0, count: 4) }
        }
        func embedQuery(_ text: String) async throws -> [Float] {
            [Float](repeating: 0, count: 4)
        }
        func preload() async throws {}
        func unload() async {}
    }

    func testRealExtractionQuality() async throws {
        guard ProcessInfo.processInfo.environment["WIKI_REAL_EXTRACT"] == "1" else {
            throw XCTSkip("设置 WIKI_REAL_EXTRACT=1 才运行真机验证")
        }
        let dbPath = ProcessInfo.processInfo.environment["WIKI_REAL_DB"]
            ?? "/Volumes/SSD/app-space/rag_data/test-d9db5851/index.sqlite"
        // 默认用生产主模型同款 MLX 4B（Metal 上远快于 2-bit GGUF）；
        // 设 WIKI_REAL_GGUF=1 可切回 GGUF 后端做对照。
        let useGGUF = ProcessInfo.processInfo.environment["WIKI_REAL_GGUF"] == "1"
        let modelPath = ProcessInfo.processInfo.environment["WIKI_REAL_MODEL"]
            ?? (useGGUF
                ? "/Volumes/SSD/gguf/Ternary-Bonsai-2-4B-Q2_0.gguf"
                : "/Users/arlenecc/codebase/agent-app/models/qwen3.5-4b-agentic-coder-v4-4bit-mlx")
        let batchBudget = 15_768

        // 1. 复制索引库三件套到临时目录（避免动到运行中的真实库）。
        let tmp = NSTemporaryDirectory() + "wiki-real-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: tmp, withIntermediateDirectories: true)
        for suffix in ["", "-shm", "-wal"] {
            let src = dbPath + suffix
            guard FileManager.default.fileExists(atPath: src) else { continue }
            try FileManager.default.copyItem(
                atPath: src,
                toPath: (tmp as NSString).appendingPathComponent("index.sqlite" + suffix))
        }
        let store = try KnowledgeGraphStore(
            dbPath: (tmp as NSString).appendingPathComponent("index.sqlite"),
            embedding: NullEmbedding(), enableSQLiteVec: false)
        let all = try store.listChunkRefs()
        print("[验证] 全库切片 \(all.count)，来源 \(Set(all.map { $0.source }).count) 个")
        let target = all.filter { $0.source.contains("地址的故事") }
        let sliceLimit = Int(ProcessInfo.processInfo.environment["WIKI_REAL_SLICES"] ?? "") ?? 83
        let selected = Array(target.prefix(sliceLimit))
        let corpusChars = selected.reduce(0) { $0 + $1.text.count }
        let expectedBatches = (corpusChars + batchBudget - 1) / batchBudget
        print("[验证] 目标文档「地址的故事」切片 \(target.count)，单批预算 \(batchBudget) 字符")
        print("[验证] 选取 \(selected.count) 切片 / \(corpusChars) 字符 ≈ \(expectedBatches) 批")

        // 2. 真机 LLM（与生产同款采样参数；温度与止损线复刻 collectWikiOutput）。
        let llm: any LLMService
        if useGGUF {
            llm = LlamaCppLLMService(modelPath: modelPath, contextWindow: 32768,
                                     maxTokens: 8192, topP: 0.95, minP: 0.05, topK: 20,
                                     repetitionPenalty: 1.0, enableThinking: false,
                                     gpuLayers: 99)
        } else {
            llm = MLXLLMService(directory: URL(fileURLWithPath: modelPath),
                                modelName: "wiki-real-mlx", maxTokens: 8192,
                                topP: 0.95, minP: 0.05, topK: 20,
                                repetitionPenalty: 1.0, enableThinking: false,
                                contextWindow: 32768)
        }
        let generate: ([ChatMessage], @escaping () -> Bool) async -> String = { messages, shouldCancel in
            let options = LLMRequestOptions(enableThinking: false)
            var output = ""
            do {
                for try await event in llm.chatStream(messages: messages, tools: [],
                                                      temperature: 0.35, options: options) {
                    if Task.isCancelled || shouldCancel() { break }
                    if event.kind == .content {
                        output += event.content
                        if output.count >= WikiBuilder.maxOutputChars { break }
                    }
                    if event.kind == .done { break }
                }
            } catch {
                print("[warn] LLM 调用失败: \(error.localizedDescription)")
                return ""
            }
            return output
        }

        // 3. 完整构建链。产物放在固定目录，便于用 scripts/wiki-quality-report.py 分析。
        let wikiDir = ProcessInfo.processInfo.environment["WIKI_REAL_OUT"]
            ?? (tmp as NSString).appendingPathComponent("wiki")
        let pagesDir = (wikiDir as NSString).appendingPathComponent("pages")
        try? FileManager.default.createDirectory(atPath: pagesDir, withIntermediateDirectories: true)
        let builder = WikiBuilder(wikiDirectory: wikiDir) { messages, shouldCancel in
            await generate(messages, shouldCancel)
        }
        // 与生产 RAGEngine 同款接线：md 不再写 source_chunks，构建/归并结束时
        // 把内存切片溯源提交到 wiki.db，读侧也从 db 取（旧 md 字段仅兼容兜底）。
        let ftsPath = (wikiDir as NSString).appendingPathComponent("wiki.db")
        builder.sourceChunksResolver = { paths in
            guard let store = try? WikiStore(path: ftsPath) else { return [:] }
            defer { store.close() }
            return store.sourceChunks(forFilePaths: paths)
        }
        builder.sourceChunksCommitter = { map in
            guard let store = try? WikiStore(path: ftsPath) else { return }
            defer { store.close() }
            try? store.replaceSourceChunks(map)
        }
        let buildStart = Date()
        var stats = await builder.build(
            sourceChunks: selected, batchCharBudget: batchBudget,
            shouldCancel: { Task.isCancelled },
            progress: { done, total, step in print("[进度] \(done)/\(total) \(step)") },
            log: { print("[wiki] \($0)") })
        let consolidateStart = Date()
        let consolidated = await builder.consolidate(shouldCancel: { Task.isCancelled },
                                                     log: { print("[wiki] \($0)") })
        stats.mergesApplied = consolidated.merges
        print("[wiki] 归并耗时 \(Int(Date().timeIntervalSince(consolidateStart)))s，"
            + "合并 \(consolidated.merges) 个词条")

        // 4. 构建后质检（分层抽样 + 疑点修复写回）。
        var pages = WikiBuilder.loadExistingPages(in: pagesDir,
            sourceChunksByPath: {
                guard let store = try? WikiStore(path: ftsPath) else { return [:] }
                defer { store.close() }
                let paths = (try? FileManager.default.contentsOfDirectory(atPath: pagesDir))?
                    .filter { $0.hasSuffix(".md") }
                    .map { (pagesDir as NSString).appendingPathComponent($0) } ?? []
                return store.sourceChunks(forFilePaths: paths)
            }())
        let verifier = WikiVerifier(generate: { messages, shouldCancel in
            await generate(messages, shouldCancel)
        })
        let verifyStart = Date()
        let (summary, repairs) = await verifier.verify(pages: pages, chunks: selected,
                                                       shouldCancel: { Task.isCancelled },
                                                       log: { print("[verify] \($0)") },
                                                       repair: true)
        var repairedCount = 0
        for repair in repairs {
            if WikiBuilder.writeRepairedPage(slug: repair.slug, markdown: repair.markdown,
                                             sources: repair.sources, pages: &pages,
                                             pagesDirectory: pagesDir) {
                repairedCount += 1
            }
        }
        print("[verify] 抽样 \(summary.sampledPages) 页（pass \(summary.passPages) / "
            + "疑点 \(summary.issuePages) / 无法回验 \(summary.failedPages)），"
            + "修复写回 \(repairedCount)/\(repairs.count)，质检耗时 "
            + "\(Int(Date().timeIntervalSince(verifyStart)))s")

        // 5. escalations / _index / SKILL / FTS 索引 / 构建报告。
        WikiBuilder.writeEscalations(pagesDirectory: pagesDir, verifyPages: summary.pages,
                                     outcomes: [], failedBatches: stats.failedBatches,
                                     pages: &pages)
        WikiBuilder.writeIndex(pages: pages, wikiDirectory: wikiDir)
        WikiBuilder.writeSkill(pages: pages, wikiDirectory: wikiDir)
        let fts = try WikiStore(path: (wikiDir as NSString).appendingPathComponent("wiki.db"))
        // 与生产 wikiRecordsFromPages 同口径：切片溯源从内存 pages 带值，
        // 不从已不写 source_chunks 的 md 重新 parse（否则把 db 映射清空）。
        let records = pages.keys.sorted().map { slug -> WikiPageRecord in
            let path = (pagesDir as NSString).appendingPathComponent("\(slug).md")
            var record = WikiPageParser.parse(markdown: pages[slug]!.markdown, filePath: path)
            record.sourceChunks = pages[slug]!.sourceChunks
            return record
        }
        try fts.rebuildAll(records: records)
        let indexedPages = fts.pageCount()
        fts.close()
        WikiBuildReport.save(
            WikiBuildReport(
                finishedAt: ISO8601DateFormatter().string(from: Date()),
                fingerprint: "real-validation-\(selected.count)Slices",
                indexPages: pages.count, batches: stats.batches,
                failedBatches: stats.failedBatches, pagesWritten: stats.pagesWritten,
                mergesApplied: stats.mergesApplied, skippedShells: stats.skippedShells,
                loopTrimmedBatches: stats.loopTrimmedBatches,
                truncatedBatches: stats.truncatedBatches,
                duplicateEmissions: stats.duplicateEmissions,
                usedMainModelFallback: stats.usedMainModelFallback,
                verify: summary),
            wikiDirectory: wikiDir)

        // 6. 最终统计：覆盖 + 复读残留 + 变体页 + 各页体量。
        let totalSeconds = Int(Date().timeIntervalSince(buildStart))
        print("[结果] 批次 \(stats.batches) 失败 \(stats.failedBatches) 写入 "
            + "\(stats.pagesWritten) 页 拒写空壳 \(stats.skippedShells) 循环截尾 "
            + "\(stats.loopTrimmedBatches) 批 截断丢尾 \(stats.truncatedBatches) 批 "
            + "复写拒写 \(stats.duplicateEmissions) 次 归并 \(stats.mergesApplied) "
            + "索引 \(indexedPages) 页，总耗时 \(totalSeconds)s")
        print("[结果] wiki 目录：\(wikiDir)")
        let files = (try? FileManager.default.contentsOfDirectory(atPath: pagesDir))?
            .filter { $0.hasSuffix(".md") }.sorted() ?? []
        print("[结果] 落盘文件 \(files.count) 个：\(files.joined(separator: ", "))")
        var residualLoops = 0
        for slug in pages.keys.sorted() {
            let markdown = pages[slug]!.markdown
            let body = WikiPageParser.splitFrontmatter(markdown).body
            let trimmed = WikiBuilder.trimLoopTail(body)
            let loss = body.count - trimmed.count
            if loss > body.count / 10 {
                residualLoops += 1
                print("[残留复读] \(slug)：截掉 \(loss) / \(body.count) 字符")
            }
            print("[页面] \(slug)：\(markdown.count) 字符 正文 \(body.count) 字符")
        }
        print("[结果] 复读残留页 \(residualLoops) 个；变体残留 "
            + "\(pages.keys.filter { WikiBuilder.seriesVariantBase($0) != nil }.count) 个")
    }
}
