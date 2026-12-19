import XCTest
@testable import BaseAgentCore

/// 临时对比基准：普通向量模式 vs 静态向量模式。
/// 通过环境变量 BENCH_CORPUS_DIR 指定语料，默认 /tmp/static-vector-benchmark-corpus。
final class StaticVsVectorBenchmarkTests: XCTestCase {
    private struct Query {
        let text: String
        let gt: String
        let kind: String
    }

    private struct Result {
        let mode: String
        let ingestSeconds: Double
        let backfillSeconds: Double
        let indexReadySeconds: Double
        let chunks: Int
        let avgMs: Double
        let medianMs: Double
        let hit1: Int
        let hitK: Int
        let mrr: Double
        let total: Int
        let errors: Int
        let titleHit1: Int
        let titleTotal: Int
        let paraHit1: Int
        let paraTotal: Int
    }

    private func normalizeSource(_ s: String) -> String {
        let last = (s as NSString).lastPathComponent as NSString
        return last.deletingPathExtension.lowercased()
    }

    private func scanCorpus(_ dir: String) -> [URL] {
        let fm = FileManager.default
        guard let e = fm.enumerator(at: URL(fileURLWithPath: dir),
                                    includingPropertiesForKeys: nil,
                                    options: [.skipsHiddenFiles]) else { return [] }
        var files: [URL] = []
        for case let url as URL in e where ["md", "markdown", "txt"].contains(url.pathExtension.lowercased()) {
            files.append(url)
        }
        return files.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    private func queries(for files: [URL]) -> [Query] {
        var out: [Query] = []
        for url in files {
            let gt = normalizeSource(url.lastPathComponent)
            guard let text = try? String(contentsOf: url, encoding: .utf8) else { continue }
            var title: String?
            var firstParagraph = ""
            for line in text.components(separatedBy: .newlines) {
                let t = line.trimmingCharacters(in: .whitespaces)
                if title == nil, t.hasPrefix("# ") {
                    title = String(t.dropFirst(2)).trimmingCharacters(in: .whitespaces)
                    continue
                }
                if t.isEmpty { continue }
                if firstParagraph.isEmpty, t.count >= 20 {
                    firstParagraph = String(t.prefix(100))
                }
            }
            if let title, title.count >= 4 { out.append(Query(text: title, gt: gt, kind: "标题")) }
            if !firstParagraph.isEmpty { out.append(Query(text: firstParagraph, gt: gt, kind: "首段")) }
        }
        return out
    }

    private func wait(_ engine: RAGEngine, staticMode: Bool,
                      expectedChunks: Int, timeout: TimeInterval) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            let complete = engine.vectorCompleteness().complete
            let sparseReady = !staticMode
                || ((try? engine.shimmerIndexedCount()) ?? 0) >= expectedChunks
            if complete && sparseReady { return true }
            try? await Task.sleep(nanoseconds: 300_000_000)
        }
        return false
    }

    private func run(mode: String, corpus: String, workspace: String,
                     queries: [Query]) async throws -> Result {
        var config = AgentConfig()
        config.workspace = workspace
        config.knowledgeBase = corpus
        config.ragMode = mode
        config.ragSemanticChunking = false
        config.ragChunkSize = 300
        config.ragChunkOverlap = 30
        config.ragShimmerModelPath = "/Volumes/SSD/embedding&reranker/shimmer-multilingual-onnx-int8"
        setenv("BASE_AGENT_BLINK_MODEL",
               FileManager.default.currentDirectoryPath + "/models/blink-multilingual-64M-onnx-int8", 1)
        let engine = RAGEngine(config: config, knowledgeBase: corpus)
        defer { engine.close() }

        var start = Date()
        let stats = await engine.ingest(force: true)
        let ingestSeconds = Date().timeIntervalSince(start)
        start = Date()
        _ = engine.requestVectorBackfill()
        let backfillStarted = start
        let ready = await wait(engine, staticMode: mode == "static",
                               expectedChunks: stats.chunks, timeout: 600)
        let backfillSeconds = Date().timeIntervalSince(backfillStarted)
        XCTAssertTrue(ready, "\(mode) 回填/索引未在 600s 内完成")

        // 预热一次
        _ = try? await engine.searchWithCitations(query: queries.first?.text ?? "测试", topK: 3)

        var times: [Double] = []
        var hit1 = 0, hitK = 0, mrrSum = 0.0, errors = 0
        var titleHit1 = 0, titleTotal = 0, paraHit1 = 0, paraTotal = 0
        for q in queries {
            let s = Date()
            do {
                let outcome = try await engine.searchWithCitations(query: q.text, topK: 3)
                times.append(Date().timeIntervalSince(s) * 1000)
                let sources = outcome.citations.map(\.source)
                var rank: Int?
                for (i, source) in sources.enumerated() where normalizeSource(source) == q.gt {
                    rank = i + 1
                    break
                }
                if q.kind == "标题" { titleTotal += 1 } else { paraTotal += 1 }
                if let rank {
                    hitK += 1
                    if rank == 1 {
                        hit1 += 1
                        if q.kind == "标题" { titleHit1 += 1 } else { paraHit1 += 1 }
                    }
                    mrrSum += 1.0 / Double(rank)
                }
            } catch {
                errors += 1
            }
        }
        let sorted = times.sorted()
        let avg = times.isEmpty ? 0 : times.reduce(0, +) / Double(times.count)
        let median = sorted.isEmpty ? 0 : (sorted.count % 2 == 0
            ? (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
            : sorted[sorted.count / 2])
        return Result(mode: mode, ingestSeconds: ingestSeconds,
                      backfillSeconds: backfillSeconds,
                      indexReadySeconds: backfillSeconds, chunks: stats.chunks,
                      avgMs: avg, medianMs: median, hit1: hit1, hitK: hitK,
                      mrr: queries.isEmpty ? 0 : mrrSum / Double(queries.count),
                      total: queries.count, errors: errors,
                      titleHit1: titleHit1, titleTotal: titleTotal,
                      paraHit1: paraHit1, paraTotal: paraTotal)
    }

    func testCompareStaticAndVector() async throws {
        let corpus = ProcessInfo.processInfo.environment["BENCH_CORPUS_DIR"]
            ?? "/tmp/static-vector-benchmark-corpus"
        let files = scanCorpus(corpus)
        XCTAssertFalse(files.isEmpty)
        let qs = queries(for: files)
        XCTAssertFalse(qs.isEmpty)
        let base = "/tmp/static-vs-vector-bench-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: base) }

        let vector = try await run(mode: "vector", corpus: corpus,
                                   workspace: base + "/vector", queries: qs)
        let staticMode = try await run(mode: "static", corpus: corpus,
                                       workspace: base + "/static", queries: qs)

        func line(_ name: String, _ a: String, _ b: String) {
            print(String(format: "| %@ | %@ | %@ |", name, a, b))
        }
        print("\n========== 静态向量 vs 普通向量 ==========")
        print("语料: \(files.count) 文档，\(qs.count) 查询，topK=3")
        print("| 指标 | 普通向量 | 静态向量 |")
        print("|---|---|---|")
        line("入库耗时", String(format: "%.1fs", vector.ingestSeconds),
             String(format: "%.1fs", staticMode.ingestSeconds))
        line("回填/索引就绪", String(format: "%.1fs", vector.backfillSeconds),
             String(format: "%.1fs", staticMode.backfillSeconds))
        line("切片数", "\(vector.chunks)", "\(staticMode.chunks)")
        line("平均查询", String(format: "%.0fms", vector.avgMs),
             String(format: "%.0fms", staticMode.avgMs))
        line("中位查询", String(format: "%.0fms", vector.medianMs),
             String(format: "%.0fms", staticMode.medianMs))
        line("hit@1", String(format: "%.1f%%", Double(vector.hit1) / Double(vector.total) * 100),
             String(format: "%.1f%%", Double(staticMode.hit1) / Double(staticMode.total) * 100))
        line("hit@3", String(format: "%.1f%%", Double(vector.hitK) / Double(vector.total) * 100),
             String(format: "%.1f%%", Double(staticMode.hitK) / Double(staticMode.total) * 100))
        line("MRR", String(format: "%.4f", vector.mrr), String(format: "%.4f", staticMode.mrr))
        line("查询失败", "\(vector.errors)", "\(staticMode.errors)")
        line("标题查询 hit@1", String(format: "%.1f%%", Double(vector.titleHit1) / Double(max(1, vector.titleTotal)) * 100),
             String(format: "%.1f%%", Double(staticMode.titleHit1) / Double(max(1, staticMode.titleTotal)) * 100))
        line("首段查询 hit@1", String(format: "%.1f%%", Double(vector.paraHit1) / Double(max(1, vector.paraTotal)) * 100),
             String(format: "%.1f%%", Double(staticMode.paraHit1) / Double(max(1, staticMode.paraTotal)) * 100))
    }
}
