import Foundation
import CryptoKit
import Darwin

// MARK: - 统计 / Manifest

public struct IngestStats: Sendable {
    public var processed: Int = 0
    public var skipped: Int = 0
    public var removed: Int = 0
    /// 正文过短、整份丢弃的文件数量。
    public var discarded: Int = 0
    /// 按内容哈希清理掉的重复副本数量。
    public var deduplicated: Int = 0
    public var chunks: Int = 0
    public var errors: [String] = []
    public var cancelled: Bool = false

    public init() {}

    public var summary: String {
        var parts = ["已处理 \(processed) 个文件", "跳过 \(skipped)", "删除 \(removed)",
                     "去重 \(deduplicated)", "写入 \(chunks) 个切片"]
        if discarded > 0 { parts.append("丢弃过短 \(discarded)") }
        if !errors.isEmpty { parts.append("失败 \(errors.count)") }
        if cancelled { parts.append("已取消") }
        return parts.joined(separator: "，")
    }
}

/// 手动向量去重结果。
public struct VectorDedupStats: Sendable {
    public var removedChunks: Int = 0
    public var affectedSources: Int = 0
    public var emptiedSources: Int = 0
    public var remainingChunks: Int = 0

    public init() {}

    public var summary: String {
        "移除 \(removedChunks) 个重复切片，涉及 \(affectedSources) 个来源"
            + (emptiedSources > 0 ? "，清空 \(emptiedSources) 个副本来源" : "")
            + "，剩余 \(remainingChunks) 条切片"
    }
}

/// 手动向量去重前的扫描结果（不修改数据）。
public struct VectorDedupPreview: Sendable {
    public var totalChunks: Int = 0
    public var duplicateChunks: Int = 0
    public var affectedSources: Int = 0

    public init(totalChunks: Int = 0,
                duplicateChunks: Int = 0,
                affectedSources: Int = 0) {
        self.totalChunks = totalChunks
        self.duplicateChunks = duplicateChunks
        self.affectedSources = affectedSources
    }
}

struct RAGManifestEntry: Codable, Sendable {
    var mtime: Double
    var size: Int64
    var fingerprint: String
    var digest: String
    var docName: String
    var mdPath: String
    /// 生成该条目时使用的解析/切片签名。缺失表示旧版 manifest，需要重建。
    /// 每个文件单独记录，配置变化或中途取消后可以只重建未完成的文件。
    var ingestSignature: String?
    /// 完成入库的切片数。缺失表示旧版 manifest；实际库内数量不一致时强制重建。
    var chunkCount: Int?
    /// 是否完整处理。存在失败页/旧版条目时为 false，增量同步会重试。
    var complete: Bool?
    /// 内容重复副本指向的保留来源。该条目没有自己的向量，增量同步会跳过。
    var duplicateOf: String?
    /// 正文过短、已整体丢弃的来源。内容未变化时增量同步不再解析。
    var discarded: Bool? = nil
    /// 正文 SimHash(64) 指纹（十六进制），供入库前近似副本排重。旧条目缺失。
    var simhash: String? = nil
}

struct RAGManifest: Codable, Sendable {
    var files: [String: RAGManifestEntry] = [:]
}

/// journal 中的一条增量记录：只包含本次 merge 触达的条目。
private struct RAGManifestJournalRecord: Codable {
    var updated: [String: RAGManifestEntry] = [:]
    var removed: [String] = []
}

/// manifest 的增量写入。
///
/// 每次 merge 只向 `.journal` 追加一行 JSON（updated + removed），避免
/// N 个文件每次都重写完整 manifest 形成 O(N²) 的编解码与写盘。加载时先读
/// 压实后的基线 `manifest.json`，再按行回放 journal；尾部半行（崩溃中断）
/// 解析失败直接忽略。
///
/// 压实（compact）在 flock 内重写基线后删除 journal。写基线先于删 journal，
/// 中途读取最多重复回放一次增量记录（set/remove 幂等），不会读到缺数据的
/// 中间态。跨进程仍由 `.lock` 文件串行化。
final class ManifestStore: @unchecked Sendable {
    let path: String
    private var journalPath: String { path + ".journal" }
    /// journal 超过该体积时在 merge 内自动压实，避免无限增长。
    private static let compactThresholdBytes = 512 * 1024
    private let lock = NSRecursiveLock()

    init(path: String) { self.path = path }

    func load() -> [String: RAGManifestEntry] {
        lock.lock(); defer { lock.unlock() }
        return loadUnlocked()
    }

    private func loadUnlocked() -> [String: RAGManifestEntry] {
        var files = loadBaseUnlocked()
        for record in journalRecordsUnlocked() {
            apply(record, to: &files)
        }
        return files
    }

    private func loadBaseUnlocked() -> [String: RAGManifestEntry] {
        guard let data = FileManager.default.contents(atPath: path),
              let manifest = try? JSONDecoder().decode(RAGManifest.self, from: data) else {
            return [:]
        }
        return manifest.files
    }

    private func journalRecordsUnlocked() -> [RAGManifestJournalRecord] {
        guard let data = FileManager.default.contents(atPath: journalPath) else { return [] }
        let decoder = JSONDecoder()
        return data.split(separator: 0x0A).compactMap { line -> RAGManifestJournalRecord? in
            try? decoder.decode(RAGManifestJournalRecord.self, from: Data(line))
        }
    }

    private func apply(_ record: RAGManifestJournalRecord,
                       to files: inout [String: RAGManifestEntry]) {
        for key in record.removed { files.removeValue(forKey: key) }
        for (key, value) in record.updated { files[key] = value }
    }

    /// 合并写入：只覆盖/删除本次触达的条目，保留其它实例写入的记录。
    /// 增量记录追加到 journal；journal 过大时在同一次 flock 内压实。
    func merge(updated: [String: RAGManifestEntry], removed: Set<String>) {
        guard !updated.isEmpty || !removed.isEmpty else { return }
        lock.lock(); defer { lock.unlock() }
        withFileLock {
            appendJournalLocked(updated: updated, removed: removed)
            if journalSizeUnlocked() > Self.compactThresholdBytes {
                compactLocked()
            }
        }
    }

    private func appendJournalLocked(updated: [String: RAGManifestEntry],
                                     removed: Set<String>) {
        let record = RAGManifestJournalRecord(
            updated: updated,
            removed: Array(removed).sorted())
        guard let data = try? JSONEncoder().encode(record) else { return }

        // 记录前置换行：上次崩溃留下的半行会成为独立坏行被跳过，
        // 不会和后续追加的记录拼接成一条无法解析的长行。
        var payload = Data("\n".utf8)
        payload.append(data)

        let fd = open(journalPath, O_CREAT | O_WRONLY | O_APPEND, 0o644)
        guard fd >= 0 else {
            // 无法打开 journal（磁盘/权限异常）时退回完整重写，保证不丢更新。
            var files = loadUnlocked()
            apply(record, to: &files)
            writeBaseLocked(files)
            return
        }
        payload.withUnsafeBytes { raw in
            _ = Darwin.write(fd, raw.baseAddress, raw.count)
        }
        close(fd)
    }

    private func journalSizeUnlocked() -> Int {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: journalPath),
              let size = attributes[.size] as? NSNumber else { return 0 }
        return size.intValue
    }

    /// 把 journal 回放结果写成新的基线并删除 journal。
    /// 同步结束时调用一次，让下一次加载保持 O(N) 的单文件编解码。
    func compact() {
        lock.lock(); defer { lock.unlock() }
        withFileLock { compactLocked() }
    }

    private func compactLocked() {
        guard FileManager.default.fileExists(atPath: journalPath) else { return }
        writeBaseLocked(loadUnlocked())
        try? FileManager.default.removeItem(atPath: journalPath)
    }

    private func writeBaseLocked(_ files: [String: RAGManifestEntry]) {
        let manifest = RAGManifest(files: files)
        if let data = try? JSONEncoder().encode(manifest) {
            try? AtomicFile.write(data, to: path)
        }
    }

    private func withFileLock<T>(_ body: () -> T) -> T {
        let lockPath = path + ".lock"
        let fd = open(lockPath, O_CREAT | O_RDWR, 0o644)
        guard fd >= 0 else { return body() }
        flock(fd, LOCK_EX)
        defer {
            flock(fd, LOCK_UN)
            close(fd)
        }
        return body()
    }

    func clear() {
        lock.lock(); defer { lock.unlock() }
        try? FileManager.default.removeItem(atPath: path)
        try? FileManager.default.removeItem(atPath: journalPath)
    }
}

/// 本轮同步内的「正文内容哈希」去重登记表。
///
/// 解析/清洗后、切片/embedding 前先算正文哈希：
/// - 命中 manifest 中仍完整的历史文档 → 直接写 tombstone，跳过切片与向量化；
/// - 命中本轮正在处理且正文相同的文档 → 等它结束：成功则写 tombstone 跳过，
///   失败/取消则由等待者接手，避免把去重结果押在一个最终失败的文件上。
final class ContentDedupRegistry: @unchecked Sendable {
    enum Claim: Sendable {
        /// 由本次调用负责切片/embedding。
        case owner
        /// 正文已由 `canonical` 负责，当前来源只需写 tombstone。
        case duplicate(canonical: String)
    }

    private struct Waiter {
        let source: String
        let continuation: CheckedContinuation<Claim, Never>
    }

    private let lock = NSLock()
    /// digest → manifest 中可能可用的保留来源（第一次遇到时再验证库内切片）。
    private let manifestCandidates: [String: [String]]
    private var resolvedDigests = Set<String>()
    /// digest → 已确认可用的保留来源（历史文档或本轮完成文档）。
    private var canonicals: [String: String] = [:]
    /// digest → 当前负责切片/embedding 的来源。
    private var owners: [String: String] = [:]
    private var waiters: [String: [Waiter]] = [:]
    private let isUsable: @Sendable (String) -> Bool

    /// - Parameters:
    ///   - manifest: 同步开始时的 manifest 快照（已排除本轮删除的来源）。
    ///   - sources: 本轮仍存在的来源集合。
    ///   - isUsable: 历史条目是否仍有切片在库中；用于避免 tombstone 指向空来源。
    init(manifest: [String: RAGManifestEntry],
         sources: Set<String>,
         isUsable: @escaping @Sendable (String) -> Bool) {
        self.isUsable = isUsable
        var candidates: [String: [String]] = [:]
        for (source, entry) in manifest where sources.contains(source) {
            guard entry.complete == true,
                  (entry.chunkCount ?? 0) > 0,
                  entry.duplicateOf == nil,
                  !entry.digest.isEmpty else { continue }
            candidates[entry.digest, default: []].append(source)
        }
        manifestCandidates = candidates.mapValues {
            $0.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
        }
    }

    /// 认领正文哈希。返回 `.duplicate` 时调用方不得再切片/embedding。
    func claim(digest: String, source: String) async -> Claim {
        // 历史 manifest 候选只在该 digest 第一次出现时验证一次（COUNT 查询），
        // 避免同步开头对每条 manifest 都扫一遍库。
        var candidatesToVerify: [String]?
        lock.lock()
        if !resolvedDigests.contains(digest) {
            resolvedDigests.insert(digest)
            candidatesToVerify = manifestCandidates[digest]
        }
        lock.unlock()

        if let candidatesToVerify {
            // 关闭查询可能在处理中删掉旧向量，因此以「当前库内确实有切片」为准。
            let usable = candidatesToVerify.first {
                $0 != source && isUsable($0)
            }
            if let usable {
                lock.lock()
                if canonicals[digest] == nil { canonicals[digest] = usable }
                lock.unlock()
            }
        }

        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                lock.lock()
                if let canonical = canonicals[digest], canonical != source {
                    lock.unlock()
                    continuation.resume(returning: .duplicate(canonical: canonical))
                    return
                }
                if let owner = owners[digest] {
                    if owner == source {
                        lock.unlock()
                        continuation.resume(returning: .owner)
                        return
                    }
                    waiters[digest, default: []].append(
                        Waiter(source: source, continuation: continuation))
                    lock.unlock()
                    return
                }
                owners[digest] = source
                lock.unlock()
                continuation.resume(returning: .owner)
            }
        } onCancel: {
            // 等待中的任务取消后必须唤醒自己，否则 owner 永远等不到结果。
            self.removeWaiter(digest: digest, source: source)
        }
    }

    /// owner 成功完成入库后调用，唤醒所有等待者写 tombstone。
    func complete(digest: String, source: String) {
        lock.lock()
        canonicals[digest] = source
        if owners[digest] == source { owners.removeValue(forKey: digest) }
        let waiting = waiters.removeValue(forKey: digest) ?? []
        lock.unlock()
        for waiter in waiting {
            waiter.continuation.resume(returning: .duplicate(canonical: source))
        }
    }

    /// owner 失败或取消后调用：让下一个等待者接手，其余继续排队。
    func fail(digest: String, source: String) {
        lock.lock()
        guard owners[digest] == source else {
            lock.unlock()
            return
        }
        guard var list = waiters[digest], !list.isEmpty else {
            owners.removeValue(forKey: digest)
            lock.unlock()
            return
        }
        let next = list.removeFirst()
        if list.isEmpty {
            waiters.removeValue(forKey: digest)
        } else {
            waiters[digest] = list
        }
        owners[digest] = next.source
        lock.unlock()
        next.continuation.resume(returning: .owner)
    }

    /// 同步结束时兜底：唤醒所有等待者，避免异常路径留下永久挂起的任务。
    func cancelAll() {
        lock.lock()
        let waiting = waiters
        waiters.removeAll()
        owners.removeAll()
        lock.unlock()
        for list in waiting.values {
            for waiter in list {
                waiter.continuation.resume(returning: .owner)
            }
        }
    }

    private func removeWaiter(digest: String, source: String) {
        lock.lock()
        guard var list = waiters[digest],
              let index = list.firstIndex(where: { $0.source == source }) else {
            lock.unlock()
            return
        }
        let waiter = list.remove(at: index)
        if list.isEmpty {
            waiters.removeValue(forKey: digest)
        } else {
            waiters[digest] = list
        }
        lock.unlock()
        waiter.continuation.resume(returning: .owner)
    }
}

// MARK: - RAG Engine

// MARK: - 并发 Ingest 任务

struct ScannedFile: Sendable {
    let path: String
    let relativePath: String
}

/// 原始文件采样指纹相同的文件组。代表文件负责解析/入库，其余副本清理向量。
/// 全量哈希二次校验后，只有内容确实一致的文件才会进入同一组。
struct DuplicateFileGroup: Sendable {
    let representative: ScannedFile
    let duplicates: [ScannedFile]
}

private struct IngestJob: Sendable {
    let index: Int
    let total: Int
    let file: ScannedFile
    let label: String
}

private struct IngestOutcome: Sendable {
    var source: String
    var skipped = false
    var processed = false
    /// 正文过短、整份丢弃（不切片/向量化）。
    var discarded = false
    var cancelled = false
    /// 命中正文哈希、只写 tombstone 的副本（没有切片/向量化）。
    var deduplicated = false
    var chunks = 0
    var error: String?
}

/// 工作队列：多个 worker 依次领取文件，避免慢文件拖住整批。
private actor IngestJobQueue {
    private let jobs: [IngestJob]
    private var nextIndex = 0

    init(_ jobs: [IngestJob]) {
        self.jobs = jobs
    }

    func next() -> IngestJob? {
        guard nextIndex < jobs.count else { return nil }
        let job = jobs[nextIndex]
        nextIndex += 1
        return job
    }
}

private actor IngestAccumulator {
    private var outcomes: [IngestOutcome] = []

    func record(_ outcome: IngestOutcome) {
        outcomes.append(outcome)
    }

    func snapshot() -> [IngestOutcome] {
        outcomes
    }
}

/// 文档查找结果：歧义时返回全部候选，避免静默选错同名书。
public enum DocumentLookupResult: Sendable, Equatable {
    case found(DocumentRecord)
    case ambiguous([DocumentRecord])
    case notFound
}

/// 已入库文档的清单条目（manifest 视角）：MCP `list_document` 等外部接口使用。
public struct RAGDocumentSummary: Sendable, Equatable {
    public var docName: String
    public var source: String
    public var mdPath: String
    public var chunkCount: Int?
    public var sizeBytes: Int64?
    public var modifiedAt: Double?
    public var duplicateOf: String?
    public var discarded: Bool?

    public init(docName: String, source: String, mdPath: String,
                chunkCount: Int? = nil, sizeBytes: Int64? = nil,
                modifiedAt: Double? = nil, duplicateOf: String? = nil,
                discarded: Bool? = nil) {
        self.docName = docName
        self.source = source
        self.mdPath = mdPath
        self.chunkCount = chunkCount
        self.sizeBytes = sizeBytes
        self.modifiedAt = modifiedAt
        self.duplicateOf = duplicateOf
        self.discarded = discarded
    }
}

/// 知识遗忘/删除结果。
public enum RAGDeleteOutcome: Sendable, Equatable {
    /// 已删除：`chunksRemoved` = 清掉的切片数，`docName` = 实际删除的文档。
    case deleted(chunksRemoved: Int, docName: String)
    /// 同名/同路径多候选，拒绝猜测性删除。
    case ambiguous([String])
    case notFound
}

/// `rag_outline` 使用的增强目录：修复后的目录 + 已生成的章节/全书摘要。
public struct EnrichedDocumentOutline: Sendable, Equatable {
    public var record: DocumentRecord
    public var chapterSummaries: [ChapterSummaryRecord]
    public var bookSummary: BookSummaryRecord?
    public var jobProgress: DocumentSummaryProgress
    /// 目录修复后的 TOC；无摘要时回退 `record.digest`。
    public var repairedTOC: String

    public init(record: DocumentRecord, chapterSummaries: [ChapterSummaryRecord],
                bookSummary: BookSummaryRecord?,
                jobProgress: DocumentSummaryProgress,
                repairedTOC: String) {
        self.record = record
        self.chapterSummaries = chapterSummaries
        self.bookSummary = bookSummary
        self.jobProgress = jobProgress
        self.repairedTOC = repairedTOC
    }
}

/// 辅助模型精简的阶段：map 阶段处理单个章节分片，reduce 阶段整合多段摘要。
public enum RAGCondenseStage: Sendable, Equatable {
    /// map：单章节 / 单分片的局部摘要。
    case chapter
    /// reduce：多段章节摘要的合并去重。
    case merge
}

/// 知识库引擎：解析 → 清洗 → 切片 → embedding → SQLite 写入；
/// 检索走 FTS5 + 向量 RRF，再按配置做 rerank。
public final class RAGEngine {
    public let config: AgentConfig
    public let ragDir: String
    /// 自动发现的附加参考索引：路径由文件夹本身给出，与用户配置的源目录无关。
    /// 只参与检索，不参与同步/回填/图谱构建。
    public let isReferenceIndex: Bool
    public let markdownDir: String
    /// 图谱抽取限额（来自配置，构建/增量都使用同一套参数）。
    private var kgExtractionLimits: KGExtractionLimits {
        KGExtractionLimits(
            maxEntitiesPerChunk: config.ragKGMaxEntitiesPerChunk,
            maxRelationsPerChunk: config.ragKGMaxRelationsPerChunk,
            maxDescriptionCharacters: config.ragKGMaxDescriptionChars)
    }
    /// 按知识库隔离的向量库路径（ragDir/index.sqlite）。
    public var indexDBPath: String {
        (ragDir as NSString).appendingPathComponent("index.sqlite")
    }
    /// 检索阅读模式的独立向量库路径（ragDir/colbert.db，与 index.sqlite 隔离）。
    public var colbertDBPath: String {
        (ragDir as NSString).appendingPathComponent("colbert.db")
    }
    private let manifestStore: ManifestStore
    public private(set) var knowledgeBase: String

    private let parserRegistry: DocumentParserRegistry
    private var embedding: EmbeddingProvider?
    /// 后台回填专用调度器：与主 ingest 的临时调度器同样按吞吐/内存自适应子批，
    /// 但实例独立（后台低优先级，不干扰主同步的子批状态）。
    private var backfillScheduler: AdaptiveEmbeddingScheduler?
    private let backfillSchedulerLock = NSLock()
    private var reranker: RerankProvider?
    private var store: VectorStore?
    /// 仅元数据用途的库连接（目录/摘要读写），不依赖 embedding。检索阅读模式下
    /// 普通 embedding 常未就绪，主 store 打不开，用它保证文档元数据照常读写。
    private var metadataStore: VectorStore?
    private let storeLock = NSLock()
    /// 检索阅读模式（ColBERT 大分片多向量检索）的服务实例（惰性）。
    private var colbertReader: ColBERTReaderService?
    private let colbertLock = NSLock()
    /// 知识图谱子系统的惰性实例。
    private var kgStore: KnowledgeGraphStore?
    private var kgGraph: KnowledgeGraph?
    private let kgLock = NSLock()
    /// 知识 Wiki 子系统（惰性）：FTS5 词条索引 + markdown 页目录。
    /// wiki 模式（ragMode == "wiki"）的检索与构建都走它，与向量库完全解耦。
    private var wikiStore: WikiStore?
    private let wikiLock = NSLock()
    /// shimmer 稀疏离线检索通道（惰性，默认配置关闭）。
    private var shimmerRetriever: ShimmerSparseRetriever?
    private let shimmerLock = NSLock()
    /// 静态向量检索模式：blink int8 稠密库 + 自带分词配置的 shimmer 稀疏通道。
    private var staticVectorStore: StaticVectorStore?
    private let staticStoreLock = NSLock()
    private var blinkEmbedding: BlinkStaticEmbedding?
    private let blinkLock = NSLock()

    /// wiki 数据目录（词条 markdown、_index.md、wiki.db 都在其中）。
    public var wikiDirectory: String {
        (ragDir as NSString).appendingPathComponent("wiki")
    }
    /// 同步收尾的增量图谱更新任务：后台执行，不阻塞同步返回。
    /// `pending` 用于运行期间又被同步触发的补跑，避免连续同步漏抽新切片。
    private let kgIncrementalLock = NSLock()
    private var kgIncrementalScheduled = false
    private var kgIncrementalPending = false
    /// 后台向量/编码回填服务：切片正文先入库后，异步补齐 embedding 与 ColBERT 编码。
    private var backfillService: VectorBackfillService?
    private let backfillLock = NSLock()
    /// 跨 engine 共享的 embedding 串行闸：多分区实例共用同一 provider，
    /// 后台回填必须全局串行，避免并发 forward 触发 Metal 竞态。
    private static let backfillEmbeddingGate = AsyncSemaphore(value: 1)

    /// 决策判定模型打分器（懒加载，与检索阅读模式互斥；后端由 config.decisionModelKind 决定）。
    private var decisionScorer: (any BinaryDecisionScoring)?
    private let decisionLock = NSLock()
    /// 决策模型运行时自下载状态回调（UI 进度）。构造 scorer 前设置即可生效。
    public var decisionModelDownloadHandler: (@Sendable (String) -> Void)? {
        get {
            decisionLock.lock()
            defer { decisionLock.unlock() }
            return decisionModelDownloadHandlerStorage
        }
        set {
            decisionLock.lock()
            decisionModelDownloadHandlerStorage = newValue
            decisionLock.unlock()
        }
    }
    private nonisolated(unsafe) var decisionModelDownloadHandlerStorage: (@Sendable (String) -> Void)?
    /// 后台任务（回填排空 / ANN 构建完成）状态变化时回调，供 UI 刷新完备状态。
    public var onBackgroundStatusChanged: (() -> Void)?

    /// 知识图谱抽取/关键词提取用的辅助模型（由 AppModel 注入，与 Agent.auxLLM 同实例）。
    public var auxLLM: LLMService?
    /// 辅助模型不可用时，知识图谱抽取的主模型兜底提供者。
    /// 用闭包动态读取，避免主模型切换后持有已释放的旧实例。
    public var fallbackLLMProvider: (() -> LLMService?)?
    /// 本次抽取确实改用主模型兜底时回调（App 侧据此弹窗提醒用户）。
    /// 引擎不直接依赖 UI；是否提示、提示几次由调用方决定。
    public var onMainModelFallback: (() -> Void)?
    /// 保护「使用 store」的整段读操作；close/reload 必须等读操作结束。
    private let searchLock = NSLock()
    /// ingest/close/reload 的互斥标志。不能用 NSRecursiveLock：
    /// async 函数在 await 后可能换线程，跨线程 unlock 会让锁永久保持占用。
    private let ingestFlagLock = NSLock()
    private var ingestActive = false
    private var closePending = false
    private var cancelRequested = false
    private let cancelLock = NSLock()
    /// `status()` 的快照缓存。轮次提示词与状态栏都只读这里，
    /// 避免在千万级切片的库上重复执行全表 COUNT。
    private let statusLock = NSLock()
    private var statusSnapshot: [String: JSONValue]?
    private var statusSnapshotTime: TimeInterval = 0
    /// 写操作使快照失效时自增；并发中的 `status()` 若跨了一次失效，
    /// 不再把旧统计写回缓存（否则会继续展示最长 `maxAge` 秒）。
    private var statusGeneration: UInt64 = 0
    /// 超时后返回的「跳过」快照：短时间内不再重复等待同一个超时，
    /// 否则状态栏每 30 秒刷新一次、每次都要白等满整个超时。
    private var statusSkipSnapshot: [String: JSONValue]?
    private var statusSkipUntil: TimeInterval = 0
    private var lastTimeoutLog: TimeInterval = 0
    private static let statusSkipCacheSeconds: TimeInterval = 30
    /// 后台打开向量库：上次同步被中断/应用被强杀后，SQLite 需要先恢复遗留
    /// WAL，可能要数分钟。打开放到后台队列，读路径只等 `timeout` 秒。
    private let openCondition = NSCondition()
    private var openInFlight = false
    private var openFailure: Error?
    private let openQueue = DispatchQueue(label: "base-agent.rag.open", qos: .utility)
    /// ANN 后台自动构建状态。构建不占 `searchLock`，检索与状态查询随时可用。
    private let annBuildLock = NSLock()
    private var annBuildTask: Task<Void, Never>?
    private var annBuildScheduled = false
    private var annBuildActive = false
    private var annBuildProgress: ANNBuildProgress?
    private var annBuildGeneration: UInt64 = 0
    /// 最近一次构建的目标；仅用于状态展示（运行结束后不再有含义）。
    private var annBuildTarget: ANNIndexTarget = .dense

    public static let supportedExtensions: Set<String> = [
        "pdf", "txt", "md", "markdown", "html", "htm", "xhtml",
        "epub", "mobi", "azw3", "prc", "docx", "xlsx", "pptx", "doc", "xls", "ppt",
        "csv", "json", "rst", "tex", "log",
        // 独立图片文件：Apple Vision OCR。
        "png", "jpg", "jpeg", "tiff", "tif", "bmp", "heic", "heif", "webp",
    ]

    public init(config: AgentConfig,
                knowledgeBase: String? = nil,
                embedding: EmbeddingProvider? = nil,
                reranker: RerankProvider? = nil,
                parserRegistry: DocumentParserRegistry? = nil,
                ragDirOverride: String? = nil) {
        self.config = config
        self.isReferenceIndex = ragDirOverride != nil
        // Vision OCR 全局闸门：rag_vision_concurrency > 0 时覆盖默认（CPU 核数）。
        // 须在首次 OCR 前设置——闸门信号量在首次访问时才惰性初始化。
        if config.ragVisionConcurrency > 0 {
            VisionPDFParser.requestedConcurrency = config.ragVisionConcurrency
        }
        let kb = knowledgeBase ?? config.resolvedKnowledgeBase
        // 统一成真实路径：macOS 的 /var 与 /private/var 是 firmlink，
        // URL.resolvingSymlinksInPath() 不会转换，必须用 realpath。
        self.knowledgeBase = Self.canonicalPath(kb)
        // 知识库目录只读（原始文件）；索引、markdown 产物、manifest 全部
        // 放在工作目录下按知识库隔离的 rag_data 子目录，不对原文件目录做任何改动。
        // 传入的 knowledgeBase 参数优先于 config（测试/多库场景）。
        // ragDirOverride 用于「从其它机器拷来的索引分区」：目录名里的源路径哈希
        // 在新机器上不再成立，直接按文件夹本身定位，不依赖任何源目录配置。
        if let override = ragDirOverride {
            self.ragDir = URL(fileURLWithPath: override).standardizedFileURL.path
        } else {
            self.ragDir = AgentConfig.ragIndexDirectory(
                forKB: self.knowledgeBase, workspace: config.workspace)
        }
        // 参考分区是现成索引，绝不能触发旧版索引搬移（会改动导入目录）。
        if ragDirOverride == nil {
            Self.migrateLegacyIndex(base: (self.ragDir as NSString).deletingLastPathComponent,
                                    target: self.ragDir,
                                    workspace: config.workspace,
                                    currentKB: self.knowledgeBase)
        }
        self.markdownDir = (self.ragDir as NSString).appendingPathComponent("documents")
        // manifest 按「切片存储归属」分组，而非按模式逐个拆：
        // - 向量检索 / 决策判定共用 index.sqlite 的 chunks，签名相同 → 共用 manifest.json；
        // - 极速检索的切片在独立 colbert.db，用 manifest-colbert.json，与向量组互不干扰。
        // 这样模式切换后各自读回自己的 manifest、签名自洽，不会触发全量重建；
        // 只有源目录（knowledgeBase）变化才会因 ragDir 不同而换一套 manifest + 索引。
        self.manifestStore = ManifestStore(
            path: (self.ragDir as NSString).appendingPathComponent(Self.manifestFileName(for: config))
        )
        // Matryoshka：nomic / jina-v3 等支持俄罗斯套娃的模型先截断、再重新归一化。
        // 入库与查询必须共用同一实例，保证两侧变换完全一致。
        // 静态向量模式：主库只承载正文/pending，稠密检索走独立静态库；
        // 用 blink provider 打开库，避免依赖 jina 主 embedding 是否就绪。
        let baseEmbedding: EmbeddingProvider? = config.isStaticMode
            ? (embedding ?? StaticBlinkEmbeddingProvider())
            : (embedding ?? LocalModelFactory.shared.makeEmbedding(config: config))
        self.embedding = config.isStaticMode
            ? baseEmbedding
            : baseEmbedding.map {
                MatryoshkaEmbedding.wrap($0,
                                         mode: config.ragMatryoshka,
                                         dimension: config.ragMatryoshkaDim)
            }
        self.reranker = reranker ?? LocalModelFactory.shared.makeReranker(config: config)
        self.parserRegistry = parserRegistry ?? DocumentParserRegistry.makeDefault(config: config)
        try? FileManager.default.createDirectory(atPath: self.markdownDir,
                                                 withIntermediateDirectories: true)
    }

    /// `realpath` 规范化：解析 `/var` → `/private/var` 与其它符号链接，
    /// 保证扫描路径、相对路径和 manifest 键完全一致。
    private static func canonicalPath(_ path: String) -> String {
        let expanded = (path as NSString).expandingTildeInPath
        guard let resolved = realpath(expanded, nil) else {
            return URL(fileURLWithPath: expanded).standardizedFileURL.path
        }
        defer { free(resolved) }
        return String(cString: resolved)
    }

    /// 文档名容错匹配用的归一化：全角→半角、去扩展名、删除空白与各类
    /// 连字符/冒号标点，最后小写。模型常把 `46亿年的地球物语-地球起源到今天`
    /// 复述成 `46 亿年的地球物语 - 地球起源到今天`，SQL 的 instr 子串匹配对
    /// 空格敏感会直接漏掉，归一化后再比一次即可消除这类 outline 失败。
    static func normalizedDocumentKey(_ name: String) -> String {
        var scalars = String.UnicodeScalarView()
        for scalar in name.unicodeScalars {
            let value = scalar.value
            if value >= 0xFF01 && value <= 0xFF5E,
               let half = Unicode.Scalar(value - 0xFEE0) {
                scalars.append(half)               // 全角 ASCII → 半角
            } else if value == 0x3000 {
                scalars.append(" ")                // 全角空格
            } else {
                scalars.append(scalar)
            }
        }
        var stem = String(scalars).lowercased()
        for ext in [".pdf", ".epub", ".mobi", ".azw3", ".prc", ".docx", ".doc", ".txt", ".md"] {
            if stem.hasSuffix(ext) {
                stem = String(stem.dropLast(ext.count))
                break
            }
        }
        // 连字符/冒号/破折号等分隔符一律删除：书名里的 "-"、"：" 常被模型
        // 互相替换，删掉后 "借地而生-写给地球人" 与 "借地而生：写给地球人"
        // 归一化结果一致。
        let separators = CharacterSet(charactersIn: "-－—–_:：·、,.，。()（）[]【】\"'“”")
        let scalarsOut = stem.unicodeScalars.filter {
            !CharacterSet.whitespacesAndNewlines.contains($0) && !separators.contains($0)
        }
        return String(String.UnicodeScalarView(scalarsOut))
    }

    // MARK: 旧版共享索引迁移

    /// 旧版布局把所有知识库目录的索引共用 `rag_data` 根目录，切换知识库目录
    /// 后同步会把对方条目当「已删除文件」清空。首次按新布局访问时把遗留文件
    /// 搬进归属知识库的专属子目录：优先读取 `index_owner.json` 记录的归属，
    /// 无记录时视为当前配置的知识库（旧版本最后同步的就是它）。
    private static func migrateLegacyIndex(base: String, target: String,
                                           workspace: String, currentKB: String) {
        let fm = FileManager.default
        let legacyNames = ["manifest.json", "manifest.json.lock", "index.sqlite",
                           "index.sqlite-wal", "index.sqlite-shm",
                           "ingest_signature.txt", "documents"]
        let root = { (name: String) in (base as NSString).appendingPathComponent(name) }
        guard legacyNames.contains(where: { fm.fileExists(atPath: root($0)) }) else { return }

        let lockPath = root(".migrate.lock")
        let fd = open(lockPath, O_CREAT | O_RDWR, 0o644)
        if fd >= 0 { flock(fd, LOCK_EX) }
        defer {
            if fd >= 0 {
                flock(fd, LOCK_UN)
                Darwin.close(fd)
                try? fm.removeItem(atPath: lockPath)
            }
        }

        // 归属判定：marker 记录的 KB 优先（覆盖上次迁移被打断的场景），
        // 无记录时视为当前配置的知识库（旧版本最后同步的就是它）。
        var ownerKB = currentKB
        if let data = try? Data(contentsOf: URL(fileURLWithPath: root("index_owner.json"))),
           let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: String],
           let recorded = obj["kb"], !recorded.isEmpty {
            ownerKB = recorded
        }
        let ownerDir = ownerKB == currentKB
            ? target
            : AgentConfig.ragIndexDirectory(forKB: ownerKB, workspace: workspace)
        try? fm.createDirectory(atPath: ownerDir, withIntermediateDirectories: true)
        // 逐文件搬移；目标已存在同名文件时不覆盖（新布局数据优先）。
        var moved = 0
        for name in legacyNames {
            let src = root(name)
            let dst = (ownerDir as NSString).appendingPathComponent(name)
            guard fm.fileExists(atPath: src), !fm.fileExists(atPath: dst) else { continue }
            if (try? fm.moveItem(atPath: src, toPath: dst)) != nil {
                moved += 1
            }
        }
        if !fm.fileExists(atPath: root("index_owner.json")),
           let data = try? JSONSerialization.data(withJSONObject: ["kb": ownerKB],
                                                  options: [.sortedKeys]) {
            try? data.write(to: URL(fileURLWithPath: root("index_owner.json")), options: .atomic)
        }
        if moved > 0 {
            AgentLog.warning("RAG: 旧版共享索引已迁移至 \(ownerDir)（归属 \(ownerKB)），共 \(moved) 项")
        }
    }

    deinit {
        // 兜底：调用方忘记 close 时也不要把 SQLite 连接留到进程结束。
        store?.close()
        shutdownColbert()
    }

    /// 释放检索阅读模式的模型与 colbert.db 连接。close/reload/deinit 共用。
    /// 先在 colbertLock 内摘下 service 引用（后续访问会按需新建），再在锁外做
    /// 可能阻塞的 shutdown（opLock + SQLite close），避免持 colbertLock 拖慢状态刷新。
    private func shutdownColbert() {
        colbertLock.lock()
        let service = colbertReader
        colbertReader = nil
        colbertLock.unlock()
        service?.shutdown()
    }

    // MARK: Store

    /// 当前生效的 Matryoshka 截断维（未启用时为 0）。
    public var effectiveMatryoshkaDimension: Int {
        (embedding as? MatryoshkaEmbedding)?.truncateDimension ?? 0
    }

    /// 当前生效的落盘元素类型：embedding provider 的硬性约束优先
    /// （当前内置模型均无约束），否则使用用户配置。
    public var effectiveVectorElementType: VectorElementType {
        (embedding as? EmbeddingVectorElementConstraining)?
            .requiredVectorElementType ?? config.ragVectorElementType
    }

    /// 二值签名位宽；主存储为 bin 时不启用（bin 只有单阶段检索）。
    public var binarySignatureDimension: Int {
        guard effectiveVectorElementType != .bin else { return 0 }
        return (embedding as? EmbeddingBinarySigning)?.binaryDimension ?? 0
    }

    /// 二值签名来源标识。Matryoshka 不改变签名来源，避免截断维变化误清空 bin 表。
    public var binarySignatureSource: String {
        guard binarySignatureDimension > 0, let embedding else { return "" }
        return (embedding as? EmbeddingBinarySigning)?.binarySourceIdentifier
            ?? embedding.identifier
    }

    /// 检索阅读模式服务（惰性创建；未启用时返回 nil）。
    func colbertService() -> ColBERTReaderService? {
        guard config.colbertReaderEnabled else { return nil }
        colbertLock.lock()
        defer { colbertLock.unlock() }
        // 此处已持有 colbertLock，必须直接读 storage；若走计算属性
        // colbertDownloadStatusHandler 的 getter 会再次 lock 同一把非递归
        // NSLock，造成自重入死锁（启动预加载与状态刷新会互相挂死）。
        if let existing = colbertReader {
            // handler 可能晚于 service 创建才被设置：每次访问幂等同步，
            // 保证几百 MB 下载进度始终上抛。
            existing.downloadStatusHandler = colbertDownloadStatusHandlerStorage
            return existing
        }
        let service = ColBERTReaderService(config: config, dbPath: colbertDBPath)
        // 模型下载状态上抛（几百 MB 从 hf-mirror 下载），UI 层可接进度提示。
        service.downloadStatusHandler = colbertDownloadStatusHandlerStorage
        colbertReader = service
        return service
    }

    /// 检索阅读模式模型下载状态回调。
    /// 读写都经 `colbertLock`（写端在 MainActor、读端在后台线程，裸属性是数据竞争）。
    public var colbertDownloadStatusHandler: (@Sendable (String) -> Void)? {
        get {
            colbertLock.lock()
            defer { colbertLock.unlock() }
            return colbertDownloadStatusHandlerStorage
        }
        set {
            colbertLock.lock()
            defer { colbertLock.unlock() }
            colbertDownloadStatusHandlerStorage = newValue
        }
    }

    private nonisolated(unsafe) var colbertDownloadStatusHandlerStorage: (@Sendable (String) -> Void)?

    /// 构建 / 续建检索阅读模式的 ANN 向量索引，返回摘要。
    /// - Parameter shouldCancel: 块间取消检查；中断后已写块保留，续建从水位继续。
    ///   未传时也始终检查 `cancel()` 与外层 Task 取消——否则自动续建无法中断。
    @discardableResult
    public func buildColbertANN(shouldCancel: (() -> Bool)? = nil) async throws -> String {
        guard let colbert = colbertService() else {
            throw AgentError.storage("极速检索模式未启用，请先在 RAG 模式配置中切换到极速检索模式并应用配置")
        }
        // 构建开始重置 cancel 标志，与普通 ANN 构建一致，避免上一次的残留取消态。
        cancelLock.lock(); cancelRequested = false; cancelLock.unlock()
        let combined: () -> Bool = {
            if shouldCancel?() == true { return true }
            return Task.isCancelled || self.isCancelled
        }
        return try await colbert.buildANN(shouldCancel: combined)
    }

    /// 取消检索阅读模式进行中的模型加载/下载（如停止同步时）。
    public func cancelColbertLoading() {
        colbertService()?.cancelLoading()
    }

    /// 检索阅读模式 ANN 索引的当前状态摘要；忙碌（长任务持锁）时返回 nil。
    public func colbertANNStatus() -> String? {
        guard config.colbertReaderEnabled else { return "未启用" }
        return colbertService()?.annStatus()
    }

    /// 索引指纹：向量语义 + 落盘布局（`embedding.identifier | dimension |
    /// matryoshkaDim | elementType`）。任一字段变化都必须显式重建。
    ///
    /// Matryoshka 未实际截断时记 0：只切换 `auto`/`on` 而实际行为不变时，
    /// 不应被误判成需要重建。
    public var vectorIndexFingerprint: String {
        guard let embedding else { return "" }
        return [
            embedding.identifier,
            "dimension=\(embedding.dimension)",
            "matryoshka=\(effectiveMatryoshkaDimension)",
            "element=\(effectiveVectorElementType.rawValue)",
        ].joined(separator: "|")
    }

    private func ensureStore() throws -> VectorStore {
        storeLock.lock(); defer { storeLock.unlock() }
        if let existing = store {
            // 防漂移：embedding 实例/配置变化后（签名位宽或来源不同），缓存 store
            // 的 bin 表位宽已不代表当前 provider——继续写入必然报维度错误。关闭
            // 重建：setupBinaryIndexLocked 按当前位宽重建 bin 表并归零计数，
            // 主向量数据不受影响，回填随后补齐签名。
            let declaredDimension = binarySignatureDimension
            let declaredSource = binarySignatureSource
            // declaredDimension == 0 表示 provider 未声明位宽（含极速模式：
            // embedding 为 nil）——无从判断对错，保持现状不动库。
            if declaredDimension > 0,
               existing.binaryDimension != declaredDimension
                || existing.binarySource != declaredSource {
                AgentLog.warning("RAG: 已打开库的二值位宽/来源（\(existing.binaryDimension)位/"
                    + "\(existing.binarySource.isEmpty ? "-" : existing.binarySource)）与当前"
                    + " embedding（\(declaredDimension)位/"
                    + "\(declaredSource.isEmpty ? "-" : declaredSource)）不一致，重建向量库对齐")
                existing.close()
                store = nil
            } else {
                return existing
            }
        }
        guard let embedding else {
            throw AgentError.storage("embedding 模型不可用，无法打开向量库；请检查 local_embedding_model 配置")
        }
        // 占位 provider（模型缺失/未下载）给出的维度和指纹不代表真实配置：
        // 若照常打开向量库，会把占位维度当成新配置，误报「向量库需要重建」
        // 甚至改写 meta。此时直接不打开，模型就绪后重启即可恢复。
        guard embedding.isAvailable else {
            throw AgentError.storage(
                "embedding 模型未就绪，暂不打开向量库；模型下载完成后重启即可恢复向量检索")
        }
        let newStore = try VectorStore(dbPath: self.indexDBPath,
                                       dimension: embedding.dimension,
                                       enableSQLiteVec: config.ragSQLiteVecEnabled,
                                       elementType: effectiveVectorElementType,
                                       binaryDimension: binarySignatureDimension,
                                       binarySource: binarySignatureSource,
                                       indexFingerprint: vectorIndexFingerprint)
        if newStore.didResetForDimensionChange {
            // 空库按新维度/类型采纳配置后，缓存的 manifest 若不同步失效，
            // 下一次同步会把所有文件当成「未变化」而全部跳过。
            manifestStore.clear()
            AgentLog.warning("RAG: 向量库为空且配置已变化，旧索引已重置，"
                + "已清空 manifest，下次同步将全量重建")
        }
        if let reason = newStore.rebuildReason {
            if config.isStaticMode {
                // 静态模式的稠密/稀疏检索走独立表，主库向量通道待重建不影响它。
                AgentLog.info("RAG: 主向量库配置不匹配（\(reason)），静态模式使用独立"
                    + " blink/shimmer 索引，检索不受影响")
            } else {
                // 不静默删数据：旧切片与文档保留，FTS 仍可检索，向量通道暂时关闭。
                AgentLog.warning("RAG: 向量库与当前配置不匹配，需显式重建（\(reason)）；"
                    + "向量检索暂停，全文检索仍可用")
            }
        }
        store = newStore
        return newStore
    }

    /// 文档元数据（目录/章节摘要/全书摘要）专用库连接：不依赖 embedding 可用性。
    /// 主 store 已打开时直接复用；否则开一个仅元数据的连接（向量通道可能待重建，
    /// 但 documents / summary 系列表照常读写）。检索阅读模式下用这条路径。
    private func ensureMetadataStore() throws -> VectorStore {
        storeLock.lock(); defer { storeLock.unlock() }
        if let store { return store }
        if let metadataStore { return metadataStore }
        let opened = try VectorStore.openForMetadata(dbPath: self.indexDBPath)
        metadataStore = opened
        return opened
    }

    /// 在读锁内使用 store：close/reload 会等待整个 body 结束。
    private func withStore<T>(_ body: (VectorStore) throws -> T) throws -> T {
        searchLock.lock(); defer { searchLock.unlock() }
        return try body(try ensureStore())
    }

    /// 只读查询的安全封装：限时取锁/打开库/执行，失败（含超时）时打日志并返回 nil，
    /// 避免 `withStore` 无超时导致的永久卡死，以及 `try?` 直接吞错导致的「静默失败」。
    /// 用于 rag_outline / 文档列举等读路径。
    private func withStoreSafe<T>(timeout: Double = RAGEngine.defaultReadTimeout,
                                  _ body: (VectorStore) throws -> T) -> T? {
        let budget = max(2, timeout)
        do {
            return try withStoreBounded(timeout: budget, body)
        } catch {
            AgentLog.warning("RAG: 只读查询失败（\(String(format: "%.0f", budget))s）："
                + error.localizedDescription)
            return nil
        }
    }

    /// 文档元数据只读封装：用不依赖 embedding 的元数据 store。检索阅读模式下
    /// ensureStore 会因 embedding 未就绪失败，这里保证目录/摘要/文档列表照常可读。
    private func withMetadataStoreSafe<T>(_ body: (VectorStore) throws -> T) -> T? {
        do {
            return try body(try ensureMetadataStore())
        } catch {
            AgentLog.warning("RAG: 文档元数据读取失败：\(error.localizedDescription)")
            return nil
        }
    }

    private static let defaultReadTimeout: Double = 5

    /// 供 UI/工具读取当前生效的查询超时秒数（0 = 关闭超时）。
    public var queryTimeoutSeconds: Double { config.ragQueryTimeoutSeconds }

    /// 只读查询的实际超时：显式参数优先，否则用配置（0 = 不设超时）。
    private func resolvedTimeout(_ explicit: Double?) -> Double {
        explicit ?? config.ragQueryTimeoutSeconds
    }

    /// 带超时的只读查询入口：限时取 `searchLock`、限时等「打开库」、限时执行语句。
    /// 任何一步超时都抛 `AgentError.timeout`，由调用方跳过本次查询
    /// （状态查询转成提示快照，检索转成工具失败信息），不阻塞整个过程。
    private func withStoreBounded<T>(timeout: Double,
                                     _ body: (VectorStore) throws -> T) throws -> T {
        guard timeout > 0 else { return try withStore(body) }
        let deadline = Date().addingTimeInterval(timeout)
        guard searchLock.lock(before: deadline) else {
            throw logTimeout(AgentError.timeout(
                "知识库正忙（同步/维护进行中），本次查询已跳过"))
        }
        defer { searchLock.unlock() }
        do {
            let store = try storeBounded(by: deadline)
            let remaining = deadline.timeIntervalSinceNow
            guard remaining > 0 else { throw AgentError.timeout("查询超出时限被跳过") }
            return try store.withQueryDeadline(seconds: remaining) {
                try body(store)
            }
        } catch {
            throw logTimeout(error)
        }
    }

    /// 带超时的检索入口：限时取 `searchLock`、限时等「打开库」，然后把剩余
    /// 期限交给 `hybridSearch`（向量候选在写入锁内取，FTS/hydrate 走只读
    /// WAL 快照，不再整段持有写入锁）。任何一步超时都抛 `AgentError.timeout`，
    /// 由调用方跳过本次查询。
    private func withSnapshotStoreBounded<T>(
        timeout: Double,
        _ body: (VectorStore, Date?) throws -> T
    ) throws -> T {
        guard timeout > 0 else { return try withStore { try body($0, nil) } }
        let deadline = Date().addingTimeInterval(timeout)
        guard searchLock.lock(before: deadline) else {
            throw logTimeout(AgentError.timeout(
                "知识库正忙（同步/维护进行中），本次查询已跳过"))
        }
        defer { searchLock.unlock() }
        do {
            let store = try storeBounded(by: deadline)
            let remaining = deadline.timeIntervalSinceNow
            guard remaining > 0 else { throw AgentError.timeout("查询超出时限被跳过") }
            return try body(store, deadline)
        } catch {
            throw logTimeout(error)
        }
    }

    /// 限时拿到已打开的 store。打开动作放后台队列执行（同一时刻只有一个），
    /// 超时即抛出；打开完成后后续查询自动可用，不会重复建连接。
    private func storeBounded(by deadline: Date) throws -> VectorStore {
        storeLock.lock()
        if let store { storeLock.unlock(); return store }
        storeLock.unlock()

        openCondition.lock()
        if !openInFlight {
            openInFlight = true
            openFailure = nil
            openCondition.unlock()
            openQueue.async { [weak self] in self?.runBackgroundOpen() }
            openCondition.lock()
        }
        while openInFlight {
            guard openCondition.wait(until: deadline) else {
                openCondition.unlock()
                throw AgentError.timeout(
                    "知识库仍在打开（可能是上次同步中断后的恢复），本次查询已跳过")
            }
        }
        let failure = openFailure
        openCondition.unlock()
        if let failure { throw failure }
        storeLock.lock(); defer { storeLock.unlock() }
        guard let store else { throw AgentError.storage("向量库不可用") }
        return store
    }

    private func runBackgroundOpen() {
        var failure: Error?
        do { _ = try ensureStore() } catch { failure = error }
        openCondition.lock()
        openInFlight = false
        openFailure = failure
        openCondition.broadcast()
        openCondition.unlock()
        if let failure {
            AgentLog.warning("RAG: 后台打开向量库失败: \(failure.localizedDescription)")
        }
    }

    /// 超时日志限流：同一次卡顿只提示一次，避免刷屏。
    private func logTimeout(_ error: Error) -> Error {
        guard case AgentError.timeout = error else { return error }
        statusLock.lock()
        let now = Date().timeIntervalSince1970
        let shouldLog = now - lastTimeoutLog > 60
        if shouldLog { lastTimeoutLog = now }
        statusLock.unlock()
        guard shouldLog else { return error }
        AgentLog.warning("RAG: 查询超时已跳过（\(error.localizedDescription)）；"
            + "若持续出现，可能是上次同步中断后索引仍在恢复，或向量库过大")
        return error
    }

    public func close() {
        // 有同步在途时不要关闭连接：事务被打断会留下未完成状态。
        // 记下 pending，等同步收尾后自动关闭，避免旧连接长期悬挂。
        guard tryBeginIngest() else {
            // 同步在途也要停回填：close 终将关闭 store/colbert，不能让后台继续写。
            backfillLock.lock()
            backfillService?.requestStop()
            backfillLock.unlock()
            storeLock.lock()
            closePending = true
            storeLock.unlock()
            cancel()
            AgentLog.warning("RAG: 同步进行中，close 推迟到同步结束")
            return
        }
        defer { releaseIngestFlag() }
        // 停止后台回填：close 后 store/colbert 会失效，避免后台任务访问已关闭实例。
        backfillLock.lock()
        backfillService?.requestStop()
        backfillLock.unlock()
        // 显式释放 ColBERT 模型/DB（可能阻塞），放在其它锁之前，避免持锁等待。
        shutdownColbert()
        searchLock.lock(); defer { searchLock.unlock() }
        storeLock.lock(); defer { storeLock.unlock() }
        store?.close()
        store = nil
        metadataStore?.close()
        metadataStore = nil
        kgLock.lock()
        kgGraph = nil
        kgStore = nil
        kgLock.unlock()
        closeWikiStore()
    }

    public func reload() {
        guard tryBeginIngest() else {
            AgentLog.warning("RAG: 同步进行中，跳过 reload")
            return
        }
        defer {
            invalidateStatusCache()
            releaseIngestFlag()
        }
        // 注意：reload 在每次同步结束都会调用，ColBERT 服务刻意保持常驻（预热意图），
        // 不随 reload 释放；仅在 close/deinit（切换配置/销毁引擎）时显式 shutdown。
        searchLock.lock(); defer { searchLock.unlock() }
        storeLock.lock()
        store?.close()
        store = nil
        metadataStore?.close()
        metadataStore = nil
        storeLock.unlock()
        // wiki 索引连接随 reload 释放：同步后词条/索引可能重建，下次检索惰性重开。
        closeWikiStore()
    }

    /// 二值签名位宽与库不一致时的对齐重建：丢弃当前 store，下次 ensureStore
    /// 按当前 embedding 的位宽重建 bin 表（setupBinaryIndexLocked），主向量
    /// 数据不受影响。不同于 close()/reload()，这里不停回填服务——回填闭包
    /// 下一轮会自然拿到重建后的新 store。
    private func discardStoreForBinaryRealignment() {
        searchLock.lock(); defer { searchLock.unlock() }
        storeLock.lock()
        store?.close()
        store = nil
        metadataStore?.close()
        metadataStore = nil
        storeLock.unlock()
    }

    // MARK: 知识图谱

    /// 知识图谱快照文件路径。
    public var knowledgeGraphSnapshotPath: String {
        (ragDir as NSString).appendingPathComponent("knowledge_graph.snapshot.json")
    }

    /// 测试用：获取图谱 store（验证外部切片反查/增量哈希等内部状态）。
    func testKnowledgeGraphStore() throws -> KnowledgeGraphStore {
        try ensureKnowledgeGraphStore()
    }

    /// 懒加载知识图谱存储层（独立 SQLite 连接 + embedding）。
    private func ensureKnowledgeGraphStore() throws -> KnowledgeGraphStore {
        kgLock.lock(); defer { kgLock.unlock() }
        if let kgStore { return kgStore }
        guard let embedding else {
            throw AgentError.storage("embedding 模型不可用，无法使用知识图谱")
        }
        let s = try KnowledgeGraphStore(dbPath: indexDBPath, embedding: embedding,
                                        enableSQLiteVec: config.ragSQLiteVecEnabled)
        kgStore = s
        return s
    }

    /// 懒加载内存图谱（优先快照恢复，否则从数据库加载）。
    private func ensureKnowledgeGraph() throws -> (KnowledgeGraphStore, KnowledgeGraph) {
        let s = try ensureKnowledgeGraphStore()
        if kgGraph == nil {
            let g = KnowledgeGraph(snapshotPath: knowledgeGraphSnapshotPath,
                                   revisionProvider: { [weak s] in try? s?.revision() })
            try? g.loadOrRestore(from: s)
            kgGraph = g
        }
        guard let g = kgGraph else {
            throw AgentError.storage("知识图谱初始化失败")
        }
        return (s, g)
    }

    /// 图谱状态（不加载 embedding 模型，直接查 SQLite）。
    public func knowledgeGraphStatus() -> (built: Bool, entities: Int, relationships: Int) {
        guard let db = try? SQLiteDatabase(path: indexDBPath, readOnly: true) else {
            return (false, 0, 0)
        }
        defer { db.close() }
        let e = (try? db.scalar("SELECT COUNT(*) FROM \(KnowledgeGraphStore.entitiesTable)").intValue) ?? 0
        let r = (try? db.scalar("SELECT COUNT(*) FROM \(KnowledgeGraphStore.relationshipsTable)").intValue) ?? 0
        let entities = Int(e), relationships = Int(r)
        let state = (try? db.scalar("SELECT value FROM meta WHERE key = ?",
                                    [.text(KnowledgeGraphStore.buildStateKey)]))?.stringValue
        let built: Bool
        if let state {
            // 新库以构建状态为准：只有全量抽取并建图完成（complete）才算建成。
            built = state == KnowledgeGraphStore.BuildState.complete.rawValue
        } else {
            // 旧库没有状态标记：沿用「有实体或关系」的判定。
            built = entities > 0 || relationships > 0
        }
        return (built: built, entities: entities, relationships: relationships)
    }

    /// 把知识图谱检索到的实体/关系上下文融合进主检索结果（用于极速/决策模式）。
    /// 主召回与 citations 保持不变，图谱 context 作为增强前缀附加；图谱不可用时原样返回。
    public func mergedWithKnowledgeGraph(_ outcome: RAGRetrievalOutcome,
                                         query: String,
                                         source: String?) async -> RAGRetrievalOutcome {
        guard config.ragRetrievalStrategy.usesKnowledgeGraph else { return outcome }
        guard let kg = try? await knowledgeGraphSearch(query: query, source: source,
                                                       chunksInContext: false),
              !kg.context.isEmpty else { return outcome }
        let merged = """
        \(kg.context)

        【本库检索结果】
        \(outcome.context)
        """
        // 图谱 context（默认上限 3000 token）+ 主检索 context 可能超预算，
        // 统一走既有 condense（按章节 map-reduce 压缩），避免挤占回答模型上下文。
        let condensed = await condenseIfNeeded(merged)
        return RAGRetrievalOutcome(context: condensed, citations: outcome.citations,
                                   maxScore: outcome.maxScore,
                                   relevanceConfirmed: outcome.relevanceConfirmed)
    }

    /// 本库可作为知识图谱抽取输入的全部切片。
    /// 极速模式（colbert.db document 表）与向量/决策模式（index.sqlite chunks 表）
    /// 都覆盖；多分区聚合由 Agent 层遍历 zoneEngines 后合并。
    public func knowledgeGraphSourceChunks() -> [KnowledgeGraphStore.ChunkListItem] {
        if config.colbertReaderEnabled,
           let service = try? colbertService(),
           let rows = try? service.listAllChunkTexts() {
            return rows.map {
                KnowledgeGraphStore.ChunkListItem(id: $0.id, text: $0.text,
                                                  source: $0.source, heading: $0.heading)
            }
        }
        guard let db = try? SQLiteDatabase(path: indexDBPath, readOnly: true) else { return [] }
        defer { db.close() }
        var out: [KnowledgeGraphStore.ChunkListItem] = []
        try? db.stream("SELECT id, text, source, heading FROM \(VectorStore.chunksTable) "
                       + "ORDER BY source, chunk_index") { row in
            guard let id = row.text(0), let text = row.text(1), !text.isEmpty else { return true }
            out.append(KnowledgeGraphStore.ChunkListItem(id: id, text: text,
                                                         source: row.text(2) ?? "",
                                                         heading: row.text(3) ?? ""))
            return true
        }
        return out
    }

    /// 第一阶段（快速初稿）输入标记：draft 阶段不按字数分批，全部材料合并成
    /// 一批抽取。标记放在 `heading` 里供 `wikiDraftBatches(from:)` 识别；
    /// 用「初稿·」前缀以兼容旧版三组标记（旧数据也一并归到同一批）。
    private static let draftGroupPrefix = "初稿·"
    private static let draftGroupAll = "初稿·目录摘要前言简介章节"

    /// 第一阶段（快速初稿）输入：每个文件产出 1 个合成切片，按序拼接
    /// 「目录结构 + 全书摘要 + 前言/简介 + 章节摘要」四类材料，不再分批切碎。
    /// 字数不限；`wikiDraftBatches(from:)` 把所有文件的切片汇总成恰好 1 批交给
    /// 抽取。没有任何材料的文件不产出切片（避免空输入诱导模型编造）；目录来自
    /// documents.chapters 完整树（不是 digest 的 1-2 级骨架）。
    public func wikiDraftChunks() -> [KnowledgeGraphStore.ChunkListItem] {
        guard let store = try? ensureMetadataStore() else { return [] }
        // draft| 前缀：与真实切片 id 区分，便于溯源与调试。source 用 mdPath
        // （绝对路径）：与 refined 阶段的 chunks.source 同格式——保证两阶段词条
        // 的 sources/热点溯源/目录树键全程对齐（docName 是相对路径，跨阶段错位
        // 会让 draft 命中的热点在 refined 切片里匹配不上）。
        var out: [KnowledgeGraphStore.ChunkListItem] = []
        for doc in store.allDocumentRows() {
            var parts: [String] = []
            // ① 目录结构 + 全书摘要。
            if let outline = OutlineResolver.outlineText(fromChaptersJSON: doc.chapters),
               !outline.isEmpty {
                parts.append("【章节目录结构】\n\(outline)")
            }
            if let book = try? store.bookSummary(docID: doc.docID), !book.summary.isEmpty {
                parts.append("【全书摘要】\n\(book.summary)")
            }
            // ② 前言 + 简介（原文行扫描，见 draftFrontSections）。
            parts.append(contentsOf: Self.draftFrontSections(document: doc)
                .map { "\($0.label)\n\($0.text)" })
            // ③ 全部章节摘要。
            let chapters = (try? store.chapterSummaries(docID: doc.docID)) ?? []
            if !chapters.isEmpty {
                let lines = chapters.map { c -> String in
                    let title = c.title.isEmpty ? c.heading : c.title
                    return "- \(title)：\(c.summary)"
                }
                parts.append("【章节摘要】\n\(lines.joined(separator: "\n"))")
            }
            guard !parts.isEmpty else { continue }
            let source = doc.mdPath.isEmpty ? doc.docName : doc.mdPath
            out.append(KnowledgeGraphStore.ChunkListItem(
                id: "draft|\(doc.docID)|all", text: parts.joined(separator: "\n\n"),
                source: source, heading: Self.draftGroupAll))
        }
        return out
    }

    /// 把所有 draft 切片汇总成恰好 1 批（顺序即 `chunks` 顺序，由
    /// `allDocumentRows()` 决定），不按字数再切、不打碎任何一片。识别「初稿·」
    /// 前缀以兼容旧版三组标记。用于 `WikiBuilder.build(prebuiltBatches:)`。
    static func wikiDraftBatches(from chunks: [KnowledgeGraphStore.ChunkListItem])
        -> [[KnowledgeGraphStore.ChunkListItem]] {
        let draft = chunks.filter { $0.heading.hasPrefix(draftGroupPrefix) }
        return draft.isEmpty ? [] : [draft]
    }

    /// 从原文补取「前言/序言」与「简介/内容简介」：这两块常在目录与章节摘要之外，
    /// 却是全书论证链的密集区（实测 20k 大批次下整片丢失），作为初稿原材料补入。
    /// 前言用行扫描定位标题行、截到下一个正式章节标题行；不能用 OutlineResolver
    /// 的 section 边界——其 TOC 页码插值会把《地址的故事》序言从 8800 字符切到
    /// 仅 324 字符（页 13→32 的插值边界落在序言开头），丢失整段论证链。
    /// 简介多为段落内标签而非标题，同样用行扫描截取到下一段落标记。
    private static func draftFrontSections(document: DocumentRecord) -> [(label: String, text: String)] {
        guard !document.mdPath.isEmpty,
              let markdown = try? String(contentsOfFile: document.mdPath, encoding: .utf8),
              !markdown.isEmpty else { return [] }
        var out: [(label: String, text: String)] = []

        let keywords = ["前言", "序言", "导言", "引言", "绪论", "推荐序", "preface", "introduction"]
        let tocTitles = (OutlineResolver.outlineText(fromChaptersJSON: document.chapters) ?? "")
            .components(separatedBy: .newlines).map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        // 目录行带页码点线，正文标题行没有；用它区分正文前言与目录里的同名条目。
        // 不限长度：OCR 常把标题与首段正文黏成一行（《集装箱》推荐序 131 字符）。
        func isPrefaceTitle(_ t: String) -> Bool {
            !t.contains("…") && !t.contains(".....")
                && keywords.contains { t.lowercased().hasPrefix($0) }
        }
        // 章节标题：目录标题精确前缀 + 空格，或「第 N 章 / 数字、」编号；
        // 正文里「发展 1、加尔各答…」这类标题与首段黏行也能命中。
        func isChapterTitle(_ line: String) -> Bool {
            let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !t.isEmpty, !t.contains("…"), !t.contains(".....") else { return false }
            if t.hasPrefix("#") { return true }
            // OCR 黏行：标题后直接跟正文（《集装箱》「第 1 章、…新泽西州的纽华克港」），
            // 因此只看前缀、不限行长，否则整章会被当前言吞进来。
            if t.range(of: #"^\d+、|^第\s*\d+\s*章|^附录"#, options: .regularExpression) != nil {
                return true
            }
            return tocTitles.contains { t.hasPrefix($0) }
        }

        let lines = markdown.components(separatedBy: .newlines)
        var i = 0
        while i < lines.count {
            let t = lines[i].trimmingCharacters(in: .whitespacesAndNewlines)
            guard isPrefaceTitle(t) else { i += 1; continue }
            // 从标题行本身收起：OCR 黏行里标题后紧跟正文，跳过会丢首段。
            var j = i
            var body: [String] = []
            while j < lines.count {
                let next = lines[j].trimmingCharacters(in: .whitespacesAndNewlines)
                let anotherPreface = j > i && isPrefaceTitle(next)
                if j > i, isChapterTitle(lines[j]), !anotherPreface { break }
                body.append(next)
                j += 1
            }
            let text = body.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if text.count >= 40 { out.append(("【前言】", text)) }
            i = j
        }

        if let intro = draftIntroText(from: markdown) {
            out.append(("【简介】", intro))
        }
        return out
    }

    /// 行扫描截取「内容简介：…」到「作者简介/目录/序言」等下一段落标记。
    private static func draftIntroText(from markdown: String) -> String? {
        let labels = ["内容简介：", "内容简介:", "内容概要：", "简介：", "简介:"]
        let stops = ["作者简介", "目录", "媒体&名人推荐", "序言", "前言",
                     "推荐序", "导言", "引言", "绪论", "# "]
        let lines = markdown.components(separatedBy: .newlines)
        guard let start = lines.firstIndex(where: { line in
            let t = line.trimmingCharacters(in: .whitespaces)
            return labels.contains { t.hasPrefix($0) }
        }) else { return nil }
        var first = lines[start].trimmingCharacters(in: .whitespaces)
        for label in labels where first.hasPrefix(label) {
            first = String(first.dropFirst(label.count))
            break
        }
        var collected: [String] = []
        var count = first.count
        if !first.isEmpty { collected.append(first) }
        for line in lines[(start + 1)...] {
            let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if t.isEmpty {
                if collected.last?.isEmpty == false { collected.append("") }
                continue
            }
            if stops.contains(where: { t.hasPrefix($0) }) { break }
            if count + t.count > 4_000 { break }
            collected.append(t)
            count += t.count
        }
        let text = collected.joined(separator: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return text.count >= 20 ? text : nil
    }

    /// 选择知识图谱抽取模型：显式传入 > 已注入辅助模型 > 主模型兜底。
    /// 返回 `usedFallback` 供调用方提示「抽取期间系统会变慢」。
    private func resolveKnowledgeGraphLLM(
        preferred: LLMService?
    ) -> (service: LLMService, usedFallback: Bool)? {
        if let preferred { return (preferred, false) }
        if let aux = auxLLM { return (aux, false) }
        // 主模型尚未加载时不要用占位实现兜底，否则会白跑一轮并可能弄脏图谱。
        if let fallback = fallbackLLMProvider?(), !(fallback is UnloadedLLMService) {
            return (fallback, true)
        }
        return nil
    }

    /// 构建知识图谱：后台用辅助模型在已完成切片上抽取实体/关系，聚合入库，
    /// 随后建 SwiftGraph 并落快照。weight 随证据重算（不保留旧标量）。
    /// 辅助模型不可用时改用主模型 isolated 兜底，并通过回调提醒调用方。
    @discardableResult
    public func buildKnowledgeGraph(
        auxLLM: LLMService? = nil,
        progress: ((Int, Int, String) -> Void)? = nil,
        log: ((String) -> Void)? = nil,
        extraChunkRefs: [KnowledgeGraphStore.ChunkListItem] = []
    ) async -> KnowledgeGraphBuilder.BuildStats {
        var stats = KnowledgeGraphBuilder.BuildStats()
        var priorState: KnowledgeGraphStore.BuildState?
        var priorRevision = 0
        do {
            guard let selection = resolveKnowledgeGraphLLM(preferred: auxLLM) else {
                log?("[kg] 辅助模型与主模型均不可用，无法构建知识图谱")
                return stats
            }
            if selection.usedFallback {
                log?("[kg] 辅助模型不可用，改用主模型 isolated 兜底抽取"
                    + "（抽取期间系统响应会变慢）")
                onMainModelFallback?()
            } else {
                self.auxLLM = selection.service
            }
            let llm = selection.service
            let store = try ensureKnowledgeGraphStore()
            priorState = try store.buildState()
            priorRevision = store.revision()
            // 先在旁路图上构建，成功后才替换内存图；失败时旧图谱仍可用。
            let graph = KnowledgeGraph(snapshotPath: knowledgeGraphSnapshotPath,
                                       revisionProvider: { [weak store] in
                                           try? store?.revision()
                                       })
            let builder = KnowledgeGraphBuilder(store: store, graph: graph, llm: llm,
                                                limits: kgExtractionLimits,
                                                format: config.ragKGExtractionFormat,
                                                maxConcurrency: config.ragKGMaxConcurrency)
            stats = try await builder.build(progress: progress, log: log,
                                            extraChunkRefs: extraChunkRefs)
            kgLock.lock()
            kgGraph = graph
            kgLock.unlock()
        } catch {
            if let store = try? ensureKnowledgeGraphStore() {
                // 数据库已被原子替换过（revision 变化）则只能等重建；
                // 否则恢复构建前状态，旧图谱继续可用。
                if store.revision() != priorRevision {
                    try? store.markBuildState(.stale)
                } else {
                    try? store.markBuildState(priorState ?? .stale)
                }
                // 抽取缓存按内容哈希保留：重试时可直接复用已完成的切片。
            }
            log?("[kg] 知识图谱构建失败: \(error.localizedDescription)")
        }
        return stats
    }

    // MARK: 知识 Wiki

    /// 惰性打开/创建 wiki FTS5 索引（`<ragDir>/wiki/wiki.db`）。
    public func ensureWikiStore() throws -> WikiStore {
        wikiLock.lock(); defer { wikiLock.unlock() }
        if let wikiStore { return wikiStore }
        let store = try WikiStore(
            path: (wikiDirectory as NSString).appendingPathComponent("wiki.db"))
        wikiStore = store
        return store
    }

    /// 从 wiki.db 批量读取词条的来源切片。传给 WikiBuilder 作 resolver，以及
    /// loadExistingPages 在构建/质检阶段恢复切片溯源（md frontmatter 已不再存）。
    private func wikiSourceChunksResolver(_ paths: [String]) -> [String: [WikiChunkRef]] {
        guard let store = try? ensureWikiStore() else { return [:] }
        return store.sourceChunks(forFilePaths: paths)
    }

    /// 加载 pages 目录全部词条，并用 wiki.db 的映射补全来源切片。
    private func loadWikiPagesWithDBChunks(_ pagesDir: String) -> [String: WikiBuilder.ExistingPage] {
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: pagesDir)) ?? []
        let paths = entries.filter { $0.hasSuffix(".md") && $0 != "_index.md" }
            .map { (pagesDir as NSString).appendingPathComponent($0) }
        return WikiBuilder.loadExistingPages(in: pagesDir,
                                             sourceChunksByPath: wikiSourceChunksResolver(paths))
    }

    /// 从内存中的词条（已带来源切片）构造待入 FTS 索引的 records。切片溯源
    /// 不再从 md frontmatter 读（那里已不写），直接用 ExistingPage 的内存值。
    private func wikiRecordsFromPages(_ pages: [String: WikiBuilder.ExistingPage],
                                      pagesDir: String) -> [WikiPageRecord] {
        pages.map { slug, page in
            let filePath = (pagesDir as NSString).appendingPathComponent("\(slug).md")
            var record = WikiPageParser.parse(markdown: page.markdown, filePath: filePath)
            record.sourceChunks = page.sourceChunks
            return record
        }
    }

    /// 关闭并丢弃 wiki 索引连接（close/reload 时随库一起释放）。
    private func closeWikiStore() {
        wikiLock.lock()
        let store = wikiStore
        wikiStore = nil
        wikiLock.unlock()
        store?.close()
    }

    /// wiki 词条数（未构建时 0）。
    public func wikiPageCount() -> Int {
        (try? ensureWikiStore())?.pageCount() ?? 0
    }

    /// 当前 wiki 构建阶段与对应源指纹（未构建过返回 nil）。
    public func wikiBuildStage() -> (stage: WikiBuildStage, fingerprint: String)? {
        (try? ensureWikiStore())?.buildStage()
    }

    /// 查询命中热点记账：把命中的原始文档 source（绝对路径，不带 zone 前缀）
    /// 写入本引擎 wiki.db，供按需优先提取使用。供 wikiSearch 调用。
    public func recordWikiHotHits(_ sources: [String]) {
        guard !sources.isEmpty, let store = try? ensureWikiStore() else { return }
        store.recordHotHits(sources)
    }

    /// 本引擎待提取的热点 source（命中后尚未被热点 pass 处理）。
    public func pendingWikiHotSources(limit: Int = 64) -> [String] {
        guard let store = try? ensureWikiStore() else { return [] }
        return store.pendingHotSources(limit: limit)
    }

    /// 把本引擎这些 source 的热点标记为已提取（热点 pass 处理后调用）。
    public func markWikiHotExtracted(_ sources: [String]) {
        guard !sources.isEmpty, let store = try? ensureWikiStore() else { return }
        store.markHotExtracted(sources)
    }

    /// wiki 构建数据源选择（与 KnowledgeGraphBuilder 的 extraChunkRefs 契约一致）。
    /// extraChunkRefs 非空时视为调用方提供的完整集合（按 id 去重，跨分区聚合里
    /// 已含本分区），不再拼接自身 chunks 表，避免默认分区切片重复蒸馏。
    static func resolveSourceChunks(own: [KnowledgeGraphStore.ChunkListItem],
                                    extraChunkRefs: [KnowledgeGraphStore.ChunkListItem])
        -> [KnowledgeGraphStore.ChunkListItem] {
        guard !extraChunkRefs.isEmpty else { return own }
        var seen = Set<String>()
        return extraChunkRefs.filter { seen.insert($0.id).inserted }
    }

    /// 目录树来源选择：extra 非空 = 调用方已聚合全部分区（与切片来源同契约），
    /// 直接使用；否则读本分区 documents 表。
    static func resolveDocOutlines(own: [String: String],
                                   extra: [String: String]) -> [String: String] {
        extra.isEmpty ? own : extra
    }

    /// 本分区各文档的目录树（仅章节标题，来自 documents 表的 chapters JSON）。
    /// wiki 构建批次随批下发，使命名与粒度跨批一致；无目录的文档不在映射里。
    /// 键用 mdPath（绝对路径）：与 chunks.source 同格式，draft/refined 两个
    /// 阶段的 `docOutlines[chunk.source]` 都能命中（docName 相对路径查不到）。
    public func wikiDocOutlines() -> [String: String] {
        var out: [String: String] = [:]
        for record in store?.allDocumentRows() ?? [] {
            guard let text = OutlineResolver.outlineText(fromChaptersJSON: record.chapters),
                  !text.isEmpty else { continue }
            let key = record.mdPath.isEmpty ? record.docName : record.mdPath
            out[key] = text
        }
        return out
    }

    /// 本分区数据源指纹：文档数 + 各文档「名称:内容哈希」排序拼接。
    /// 同步新增文档 / 重同步（内容变化）都会改变指纹；空闲 Dreaming 据此
    /// 判断 wiki 是否需要重建，避免每次空闲都全量重跑。空库返回固定值。
    public func wikiSourceFingerprint() -> String {
        Self.sourceFingerprint(from: store?.allDocumentRows() ?? [])
    }

    /// 指纹计算（纯函数可测）：顺序无关；空表固定 "empty"。
    static func sourceFingerprint(from records: [DocumentRecord]) -> String {
        let rows = records.map { "\($0.docName):\($0.contentHash)" }.sorted()
        return rows.isEmpty ? "empty" : "\(rows.count)|" + rows.joined(separator: ",")
    }

    /// wiki 断点指纹：由本轮实际参与蒸馏的切片集合推导（id + 来源 + 内容哈希
    /// 逐一折叠）。不能用文档行指纹：多分区构建时切片来自所有挂载分区，而
    /// 文档行指纹只覆盖本分区——其它分区文档更新时指纹不变，断点会错误跳过
    /// 已完成前缀，新内容永远蒸馏不进来。切片集合任何变化都改变指纹。
    static func wikiCorpusFingerprint(from chunks: [KnowledgeGraphStore.ChunkListItem]) -> String {
        var combined: UInt64 = 0xcbf29ce484222325
        for chunk in chunks {
            for piece in [chunk.id, chunk.source, KnowledgeGraphBuilder.contentHash(chunk.text)] {
                for byte in piece.utf8 {
                    combined ^= UInt64(byte)
                    combined = combined &* 0x100000001b3
                }
                // 分段分隔符也参与折叠，防 "a"+"bc" 与 "ab"+"c" 拼接歧义。
                combined ^= 0x1f
                combined = combined &* 0x100000001b3
            }
        }
        return "chunks|\(chunks.count)|\(String(combined, radix: 16))"
    }

    /// 构建知识 Wiki：把知识库切片蒸馏成 markdown 词条页 + FTS5 索引。
    ///
    /// LLM 选择与知识图谱构建同策略：辅助模型优先（`auxLLM` 显式传入 >
    /// 已注入的 `self.auxLLM`），不可用时用主模型 isolated 兜底并回调提醒。
    /// 构建过程串行分批（每批一次 LLM 调用），支持取消。
    @discardableResult
    public func buildKnowledgeWiki(
        auxLLM: LLMService? = nil,
        progress: ((Int, Int, String) -> Void)? = nil,
        log: ((String) -> Void)? = nil,
        extraChunkRefs: [KnowledgeGraphStore.ChunkListItem] = [],
        extraDocOutlines: [String: String] = [:],
        stage: WikiBuildStage = .refined,
        extraDraftChunks: [KnowledgeGraphStore.ChunkListItem] = [],
        sourceFingerprint: String = "",
        hotSources: [String] = [],
        checkpointKey: String = ""
    ) async -> WikiBuildStats {
        var stats = WikiBuildStats()
        guard let selection = resolveKnowledgeGraphLLM(preferred: auxLLM) else {
            log?("[wiki] 辅助模型与主模型均不可用，无法构建 wiki")
            return stats
        }
        stats.usedMainModelFallback = selection.usedFallback
        if selection.usedFallback {
            log?("[wiki] 辅助模型不可用，改用主模型 isolated 兜底抽取"
                + "（构建期间系统响应会变慢）")
            onMainModelFallback?()
        }
        let service = selection.service
        // 数据源：extraChunkRefs 非空 = 调用方已提供完整跨库/跨模式切片集合
        // （与 KnowledgeGraphBuilder 同契约），按 id 去重后直接使用；
        // 为空才读本引擎 chunks 表。此前是「自身 + extra」拼接，而调用方传入的
        // 全分区聚合（allZonesKnowledgeGraphSourceChunks）已包含默认分区，
        // 导致默认分区切片被蒸馏两遍（单分区也整库翻倍、双倍 LLM 批次）。
        var chunks: [KnowledgeGraphStore.ChunkListItem]
        // 第一阶段全部材料合并为 1 批（目录+全书摘要+前言/简介+章节摘要），
        // 不按字数切批；nil = 第二阶段走常规字符预算分批。
        var prebuiltBatches: [[KnowledgeGraphStore.ChunkListItem]]? = nil
        if stage == .draft {
            // 第一阶段：每文件产出 1 个含全部材料的合成切片（见 wikiDraftChunks）。
            // extra 非空 = 调用方已聚合全部挂载分区的 draft（同 extraChunkRefs 契约）。
            chunks = Self.resolveSourceChunks(own: wikiDraftChunks(),
                                              extraChunkRefs: extraDraftChunks)
            if chunks.isEmpty {
                log?("[wiki] 还没有任何文档摘要（目录/前言/简介/章节摘要/全书摘要），"
                    + "无法生成 wiki 初稿；请先生成摘要或直接做完整构建")
                return stats
            }
            let contentBatches = Self.wikiDraftBatches(from: chunks)
            if !contentBatches.isEmpty {
                prebuiltBatches = contentBatches
                log?("[wiki] 第一阶段（初稿）：全部材料合并为 \(contentBatches.count) 批"
                    + "（目录/全书摘要+前言/简介+章节摘要），共 \(chunks.count) 份切片")
            } else {
                // 调用方传入的 draft 切片没有分组标记（跨版本兼容）：退回按字数分批。
                log?("[wiki] 第一阶段（初稿）：\(chunks.count) 份切片无内容分组，退回字数分批")
            }
        } else {
            chunks = Self.resolveSourceChunks(own: knowledgeGraphSourceChunks(),
                                              extraChunkRefs: extraChunkRefs)
            guard !chunks.isEmpty else {
                log?("[wiki] 知识库还没有任何切片，请先完成知识同步再构建 wiki")
                return stats
            }
        }
        // 热点优先 pass：只保留命中文档的切片，让热点文件先被细化。热源的
        // source 带 zone 前缀（分区名/绝对路径），与 chunks.source 同格式；
        // 也兼容不带前缀的原始绝对路径（单分区直调）。makeBatches 按 source
        // 连续切批，热点切片自然排进前面的批，先落盘、可抢占时保住热点成果。
        if stage == .refined, !hotSources.isEmpty {
            // 热源格式（Agent.allZonesPendingWikiHotSources）：
            //   `zoneID|zoneName/原始source`（原始 source 多为 /abs/path）。
            // chunk.source 格式（allZonesKnowledgeGraphSourceChunks）：
            //   `zoneName//abs/path`。
            // 归一到「原始文档路径」比较，兼容：带/不带 zoneID、带/不带 zoneName、
            // 单库直调（裸路径）与多库聚合（双前缀）各种组合。
            func normalizedPath(_ s: String) -> String {
                var x = s
                if let bar = x.firstIndex(of: "|") { x = String(x[x.index(after: bar)...]) }
                // 去掉第一个 "/" 之前的 zoneName 段（保留 "/" 起的路径）
                if let slash = x.firstIndex(of: "/") { x = String(x[slash...]) }
                // 折叠 // 前缀为单 /（zoneName//abs/path → /abs/path）
                while x.hasPrefix("//") { x.removeFirst() }
                return x
            }
            let hotPaths = Set(hotSources.map(normalizedPath))
            let filtered = chunks.filter { chunk in
                let path = normalizedPath(chunk.source)
                if hotPaths.contains(path) { return true }
                // 兜底后缀匹配：路径可能只到目录或带不同前缀深度。
                return hotPaths.contains { path.hasSuffix($0) || $0.hasSuffix(path) }
            }
            if filtered.isEmpty {
                log?("[wiki] 热点 pass：\(hotSources.count) 个热点文档无可细化切片，跳过")
                return stats
            }
            chunks = filtered
            log?("[wiki] 热点优先 pass：\(hotSources.count) 个热点文档 / \(chunks.count) 切片")
        }
        // 目录树与切片同契约：extra 非空 = 全分区聚合（AppModel 注入），否则读本分区。
        let docOutlines = Self.resolveDocOutlines(own: wikiDocOutlines(),
                                                  extra: extraDocOutlines)
        log?("[wiki] 开始构建：\(chunks.count) 个切片，\(docOutlines.count) 份目录树")

        let builder = WikiBuilder(wikiDirectory: wikiDirectory) { messages, shouldCancel in
            await Self.collectWikiOutput(service: service, messages: messages,
                                         shouldCancel: shouldCancel)
        }
        builder.sourceChunksResolver = { [weak self] in self?.wikiSourceChunksResolver($0) ?? [:] }
        // md 已不写 source_chunks：build/consolidate 结束时把内存里的切片溯源
        // 整体提交到 wiki.db（首次构建时 db 为空，这一步是唯一持久化出口）。
        builder.sourceChunksCommitter = { [weak self] map in
            guard let self, let store = try? self.ensureWikiStore() else { return }
            try? store.replaceSourceChunks(map)
        }
        // 批次输入预算按所选模型的窗口自适应：默认 6000 字符（本地 4B 主模型
        // 在 20k 大批次下复读/跑偏，小批次覆盖明显更好）；窗口特别小的辅助
        // 模型可在 4000 字符下限再收一档，超窗会把系统提示截掉，模型失去 SOP
        // 后输出的就是无格式垃圾。切片整片装入、批总量可上浮 20%。
        // 阶段参与指纹：draft/refined 输入不同，检查点必须分开，否则 refined
        // 会命中 draft 的检查点而被整体跳过（新内容永远蒸馏不进来）。
        let resumeFP = (checkpointKey.isEmpty ? "" : checkpointKey + "|")
            + stage.rawValue + "|" + Self.wikiCorpusFingerprint(from: chunks)
        stats = await builder.build(sourceChunks: chunks,
                                    docOutlines: docOutlines,
                                    batchCharBudget: Self.wikiBatchCharBudget(
                                        contextWindowTokens: service.contextWindow),
                                    prebuiltBatches: prebuiltBatches,
                                    resumeFingerprint: resumeFP,
                                    checkpointKey: checkpointKey,
                                    shouldCancel: { Task.isCancelled },
                                    progress: progress, log: log)

        // 归并 pass：跨批次重复词条归拢（organizer 的语义部分）。LLM 只产出
        // 「谁并入谁」计划，执行是机械的；归并后再重建索引，保证索引与页一致。
        let consolidateStart = Date()
        let consolidated = await builder.consolidate(shouldCancel: { Task.isCancelled },
                                                     log: log)
        stats.mergesApplied = consolidated.merges
        if consolidated.merges > 0 || consolidated.calls > 0 {
            log?("[wiki] 归并阶段耗时 \(Int(Date().timeIntervalSince(consolidateStart)))s"
                + "（\(consolidated.calls) 次计划调用，合并 \(consolidated.merges) 个词条）")
        }

        // 构建后质检（analyzer Verify 的收缩实现）：抽样回验词条事实是否有
        // 切片原文支撑，只报告疑点不改写词条。先于 resolver 与索引重建执行
        // （抽样看的是构建产出的词条页；escalations 页本身不参与抽样）。
        // 被取消（Dreaming 被抢占）或本轮无产出（纯断点续跑完成）时跳过。
        var verifySummary: WikiVerifySummary?
        var gapOutcomes: [WikiResolver.GapOutcome] = []
        let pagesDir = (wikiDirectory as NSString).appendingPathComponent("pages")
        var allPages = loadWikiPagesWithDBChunks(pagesDir)
        // 热点 pass 只带命中文档的切片（子集），却要验全库 pages，非热点页会因
        // 切片缺席被误记「无法回验」、虚增 failedPages。热点是局部增量，全量质检
        // 由常规 refined/质检抽检负责，这里跳过 verify/resolver。
        if !Task.isCancelled, checkpointKey.isEmpty,
           stats.pagesWritten > 0 || stats.mergesApplied > 0 {
            let verifier = WikiVerifier(
                evidenceCharBudget: Self.wikiBatchCharBudget(
                    contextWindowTokens: service.contextWindow)) { messages, shouldCancel in
                await Self.collectWikiOutput(service: service, messages: messages,
                                             shouldCancel: shouldCancel)
            }
            var (summary, repairs) = await verifier.verify(
                pages: allPages,
                chunks: chunks,
                shouldCancel: { Task.isCancelled },
                log: log,
                repair: true)
            // 修复写回：套用覆写保护（丢事实拒写）；修复后的页面随下方
            // escalations/_index/FTS 重建一并生效。
            var applied = 0
            for repair in repairs {
                if WikiBuilder.writeRepairedPage(slug: repair.slug,
                                                 markdown: repair.markdown,
                                                 sources: repair.sources,
                                                 pages: &allPages,
                                                 pagesDirectory: pagesDir) {
                    applied += 1
                } else {
                    summary.repairFailures = (summary.repairFailures ?? 0) + 1
                }
            }
            summary.repairedPages = applied
            summary.passKind = "build"
            verifySummary = summary
            if applied > 0 {
                log?("[wiki] 质检修复：\(applied)/\(repairs.count) 页已按切片证据修正")
            }
            if summary.sampledPages > 0 {
                log?("[wiki] 质检抽验：\(summary.verifiedPages)/\(summary.sampledPages) 页完成"
                    + "（通过 \(summary.passPages)，疑点 \(summary.issuePages)，"
                    + "无法回验 \(summary.failedPages)）")
            }

            // 缺口解决（wiki-resolver 收缩）：逐条取证作答 → 已答且匹配到词条页
            // 的机械追加「缺口补全」段 → 结论进疑点清单。
            if !stats.openGaps.isEmpty {
                // 联网查证（可选，默认关闭）：只有本地切片答不了的缺口才检索公开
                // 资料，且只在此处使用；命中按主机白名单过滤后交给 resolver。
                // 白名单先取出为局部常量，避免在 @Sendable 闭包里捕获整个配置。
                let allowedHosts = config.wikiWebResearchHosts
                // 三元表达式里直接写闭包会让类型推导失败（Swift 无法据此推断
                // @Sendable 闭包类型），这里显式构造。AgentConfig 是值类型
                // （Sendable），闭包只捕获它，不捕获引擎实例。
                let webConfig = config
                var webSearch: WikiResolver.WebSearchFn?
                if config.wikiWebResearchEnabled {
                    webSearch = { query in
                        await Self.searchWebForGap(query, allowedHosts: allowedHosts,
                                                   config: webConfig)
                    }
                }
                if webSearch != nil {
                    log?("[wiki] 缺口联网查证已启用：本地切片答不了的缺口将检索公开资料")
                }
                let resolver = WikiResolver(webSearch: webSearch, generate: { messages, shouldCancel in
                    await Self.collectWikiOutput(service: service, messages: messages,
                                                 shouldCancel: shouldCancel)
                })
                gapOutcomes = await resolver.resolve(gaps: stats.openGaps,
                                                     chunks: chunks,
                                                     pages: allPages,
                                                     shouldCancel: { Task.isCancelled },
                                                     log: log)
                WikiBuilder.appendGapAnswers(outcomes: gapOutcomes,
                                             pages: &allPages,
                                             pagesDirectory: pagesDir)
                let answered = gapOutcomes.filter { $0.verdict == "answered" }.count
                log?("[wiki] 缺口解决：\(answered)/\(gapOutcomes.count) 条已答"
                    + "（未决缺口进疑点清单）")
            }
        }

        // 疑点聚合页（escalations.md，参考实现根部红旗清单的收缩版）+ 目录重建：
        // 都要在索引重建之前落盘，随 FTS 一起可检索。
        if stats.pagesWritten > 0 || stats.mergesApplied > 0 || !allPages.isEmpty {
            // 热点 pass 跳过了 verify/resolver，verifySummary/gapOutcomes 是空值；
            // 若此处用空数据重写 escalations，会抹掉全量构建积累的疑点/缺口清单。
            // 热点是局部增量——保留既有 escalations.md，只重建随页变化的目录/技能页。
            if checkpointKey.isEmpty {
                WikiBuilder.writeEscalations(pagesDirectory: pagesDir,
                                             verifyPages: verifySummary?.pages ?? [],
                                             outcomes: gapOutcomes,
                                             failedBatches: stats.failedBatches,
                                             pages: &allPages)
            }
            WikiBuilder.writeIndex(pages: allPages, wikiDirectory: wikiDirectory)
            WikiBuilder.writeSkill(pages: allPages, wikiDirectory: wikiDirectory)
        }

        // 索引重建：事务内清空后按 pages 目录全量写入（写入失败/取消留下的
        // 页面也会入索引，保证索引与页文件一致）；并发检索不会看到半空索引。
        var indexPages = 0
        do {
            let store = try ensureWikiStore()
            let records = wikiRecordsFromPages(allPages, pagesDir: pagesDir)
            try store.rebuildAll(records: records)
            indexPages = store.pageCount()
            // 护栏计数：非零时说明模型输出质量有问题（空壳/复读/截断），
            // 构建慢或词条少时先看这几个数。
            var guards = ""
            if stats.skippedShells > 0 { guards += "，拒写空壳 \(stats.skippedShells)" }
            if stats.loopTrimmedBatches > 0 { guards += "，循环截尾 \(stats.loopTrimmedBatches) 批" }
            if stats.truncatedBatches > 0 { guards += "，截断丢尾 \(stats.truncatedBatches) 批" }
            if stats.duplicateEmissions > 0 { guards += "，拒写复写 \(stats.duplicateEmissions)" }
            log?("[wiki] 索引完成：\(indexPages) 个词条"
                + "（页 \(stats.pagesWritten)，归并 \(stats.mergesApplied)，"
                + "失败批 \(stats.failedBatches)\(guards)）")
        } catch {
            log?("[wiki] 索引重建失败：\(error.localizedDescription)")
        }

        // 阶段记账：只有真正跑过（有批次）才落 stage，避免空跑覆盖已完成阶段。
        // fingerprint 用「源文档指纹」（非 chunks），与 dreaming 判定同源；
        // 细化阶段完成即记 refined，draft 完成记 draft。
        // 热点 pass（checkpointKey 非空）不写 stage：它是局部增量，不应把全局
        // 阶段/指纹改成子集状态（否则会误导 dreaming 认为全量已细化）。
        if checkpointKey.isEmpty, stats.batches > 0, stats.failedBatches < stats.batches {
            let sourceFP = sourceFingerprint.isEmpty
                ? Self.wikiCorpusFingerprint(from: chunks) : sourceFingerprint
            if let store = try? ensureWikiStore() {
                try? store.setBuildStage(stage, fingerprint: sourceFP)
            }
        }

        // 构建报告落盘：护栏计数与质检结论持久化（设置页读取展示，排查不再
        // 依赖翻日志）。
        WikiBuildReport.save(
            WikiBuildReport(
                finishedAt: ISO8601DateFormatter().string(from: Date()),
                stage: stage.rawValue,
                fingerprint: Self.wikiCorpusFingerprint(from: chunks),
                indexPages: indexPages,
                batches: stats.batches,
                failedBatches: stats.failedBatches,
                pagesWritten: stats.pagesWritten,
                mergesApplied: stats.mergesApplied,
                skippedShells: stats.skippedShells,
                loopTrimmedBatches: stats.loopTrimmedBatches,
                truncatedBatches: stats.truncatedBatches,
                duplicateEmissions: stats.duplicateEmissions,
                usedMainModelFallback: stats.usedMainModelFallback,
                verify: verifySummary),
            wikiDirectory: wikiDirectory)
        return stats
    }

    /// Dreaming 质检抽检（wiki 已是最新时）：随机抽样页回验 + 疑点页修复。
    /// 时间种子逐轮抽中不同页，多轮逐步覆盖全库；修复写回后重建索引与目录，
    /// 让 wiki 在无人值守下持续变好。返回质检摘要（无词条/无可用模型返回 nil）。
    public func wikiQualityPass(shouldCancel: @escaping () -> Bool = { false },
                                log: ((String) -> Void)? = nil,
                                extraChunkRefs: [KnowledgeGraphStore.ChunkListItem] = [])
        async -> WikiVerifySummary? {
        let pagesDir = (wikiDirectory as NSString).appendingPathComponent("pages")
        var allPages = loadWikiPagesWithDBChunks(pagesDir)
        guard !allPages.isEmpty else { return nil }
        guard let selection = resolveKnowledgeGraphLLM(preferred: nil) else {
            log?("[wiki] 质检抽检：辅助模型与主模型均不可用，跳过")
            return nil
        }
        if selection.usedFallback {
            log?("[wiki] 质检抽检：辅助模型不可用，用主模型 isolated 兜底")
            onMainModelFallback?()
        }
        // 切片必须与构建同源：多分区挂载时本分区的库只是其中一部分，
        // 漏掉其它分区的切片会让来源原文取不到、大批页面被记为「无法回验」。
        var chunks = knowledgeGraphSourceChunks()
        if !extraChunkRefs.isEmpty {
            let known = Set(chunks.map(\.id))
            chunks.append(contentsOf: extraChunkRefs.filter { !known.contains($0.id) })
        }
        let service = selection.service
        let verifier = WikiVerifier(
            evidenceCharBudget: Self.wikiBatchCharBudget(
                contextWindowTokens: service.contextWindow)) { messages, shouldCancel in
            await Self.collectWikiOutput(service: service, messages: messages,
                                         shouldCancel: shouldCancel)
        }
        var (summary, repairs) = await verifier.verify(
            pages: allPages,
            chunks: chunks,
            shouldCancel: shouldCancel,
            log: log,
            randomSeed: nil,
            mode: .random(10),
            repair: true)
        var applied = 0
        for repair in repairs {
            if WikiBuilder.writeRepairedPage(slug: repair.slug, markdown: repair.markdown,
                                             sources: repair.sources,
                                             pages: &allPages, pagesDirectory: pagesDir) {
                applied += 1
            } else {
                summary.repairFailures = (summary.repairFailures ?? 0) + 1
            }
        }
        summary.repairedPages = applied
        summary.passKind = "dream"
        if applied > 0 {
            // 页面被修复：重建 _index.md / SKILL.md / FTS 索引，保持检索一致。
            do {
                let store = try ensureWikiStore()
                let records = wikiRecordsFromPages(allPages, pagesDir: pagesDir)
                try store.rebuildAll(records: records)
                WikiBuilder.writeIndex(pages: allPages, wikiDirectory: wikiDirectory)
                WikiBuilder.writeSkill(pages: allPages, wikiDirectory: wikiDirectory)
                log?("[wiki] 质检修复：\(applied)/\(repairs.count) 页已修正，索引已重建")
            } catch {
                log?("[wiki] 质检修复后索引重建失败：\(error.localizedDescription)")
            }
        }
        return summary
    }

    /// 一次性 LLM 调用（wiki 抽取）：isolated 优先（不碰主会话 KV），
    /// 不支持独立会话的辅助后端回退普通会话；取消/失败返回空串。
    private static func collectWikiOutput(service: LLMService,
                                          messages: [ChatMessage],
                                          shouldCancel: @escaping () -> Bool) async -> String {
        let options: LLMRequestOptions = service.supportsConcurrentIsolatedRequests
            ? LLMRequestOptions(enableThinking: false, isolated: true)
            : LLMRequestOptions(enableThinking: false)
        var output = ""
        do {
            // 温度 0.35（原 0.2）：本机主模型兜底常为 4B 级小模型，温度过低
            // 时长文输出极易退化成复读循环（实测整批只解析出 1 页垃圾，同一
            // 段重复几十遍直到撞止损线）。稍高的温度换稳定性，格式由 SOP 约束。
            for try await event in service.chatStream(messages: messages, tools: [],
                                                      temperature: 0.35, options: options) {
                if Task.isCancelled || shouldCancel() { break }
                if event.kind == .content {
                    output += event.content
                    if output.count >= WikiBuilder.maxOutputChars { break }
                }
                if event.kind == .done { break }
            }
        } catch {
            AgentLog.warning("[wiki] LLM 调用失败: \(error.localizedDescription)")
            return ""
        }
        return output
    }

    /// 按模型上下文窗口估算 wiki 批次输入的字符预算（第二阶段细化用）。
    /// 中文按 ≈1 token/字保守估算；预留系统提示 + 词条清单 + 可合并原文
    /// （≈9k 字符）与输出止损线（8k 字符）后全部给切片。默认上限 6k
    /// （本地 4B 主模型 20k 大批次实测复读/覆盖塌缩，见 WikiBuilder 注释）；
    /// 窗口再小也保底 4k 字符（批次变多但每批完整可用）。32k 主模型窗口下
    /// 就是 6k，8k 辅助模型窗口下退到 4k。第一阶段初稿不按字数分批。
    static func wikiBatchCharBudget(contextWindowTokens: Int) -> Int {
        guard contextWindowTokens > 0 else { return WikiBuilder.batchCharBudget }
        return max(4_000, min(WikiBuilder.batchCharBudget, contextWindowTokens - 17_000))
    }

    /// 缺口联网查证：主引擎并发检索（与 web_search 工具同一套聚合后端）→
    /// 归一化为 WebHit → 主机白名单过滤 → 首个命中用 web_scan 工具抓正文摘录。
    /// 只服务于 wiki 缺口（resolver），检索失败返回空数组（缺口保持不可解）。
    static func searchWebForGap(_ query: String,
                                allowedHosts: [String],
                                config: AgentConfig) async -> [WikiResolver.WebHit] {
        let session = WebSearchSession()
        defer { session.shutdown() }
        let options = WebSearchOptions(query: query, page: 1, language: "zh-CN",
                                       timeRange: nil, safeSearch: .off)
        let (merged, _) = await WebSearchAggregator.search(options: options,
                                                           engines: WebSearchEngine.primary,
                                                           session: session)
        let hits = merged.prefix(10).map { hit in
            WikiResolver.WebHit(title: hit.title, url: hit.url, snippet: hit.snippet)
        }
        var filtered = WikiResolver.filterWebHits(Array(hits), allowedHosts: allowedHosts)
        guard !filtered.isEmpty else { return filtered }
        // 检索摘要往往只有一两句，证据不足以断言：直接用现成的 web_scan 工具
        // 抓首个命中的可见正文（不做 JS 渲染，控制耗时），截断后作为补充证据。
        if let text = await Self.fetchPageText(url: filtered[0].url, config: config) {
            filtered[0].pageText = text
        }
        return filtered
    }

    /// 用 web_scan 工具抓取单页可见正文并截断（失败返回 nil，不影响检索结果）。
    static func fetchPageText(url: String, config: AgentConfig) async -> String? {
        let tool = WebScanTool(config: config, callbacks: nil)
        defer { tool.shutdown() }
        guard let result = try? await tool.run(["url": .string(url),
                                                "render": .string("never")]),
              result.success, !result.output.isEmpty else { return nil }
        let text = result.output.trimmingCharacters(in: .whitespacesAndNewlines)
        guard text.count > 200 else { return nil }
        return String(text.prefix(webScanExcerptChars))
    }

    /// 单页正文摘录上限（字符）：只给查证用，不追求全文。
    static let webScanExcerptChars = 2_000

    /// wiki 模式检索：BM25 加权命中 → 回读 markdown 原文 → 组装检索产出。
    ///
    /// - `context`：top 命中的**词条原文**（frontmatter + 正文）供模型总结，
    ///   其余命中给标题/路径/描述索引（模型需要时用 file_tools 按 file_path 读）。
    /// - `citations`：全部命中（气泡展示原文）。
    /// - 完成度：BM25 命中即认为「检索找到了材料」（relevanceConfirmed =
    ///   hits 非空，maxScore 命中时 1.0），与向量模式的最高分语义不可比，
    ///   不输出假分数。
    public func wikiSearch(query: String, topK: Int = 3,
                           source: String? = nil) async throws -> RAGRetrievalOutcome {
        let store = try ensureWikiStore()
        let wikiTopK = max(1, min(topK, 10))
        var hits = try store.search(query: query, limit: wikiTopK, source: nil)
        // source 语义与原文 FTS 轨对齐：都是「文档名/来源路径子串」。wiki 的词条
        // file_path 是 pages/<slug>.md，与文档名无关，不能用 WikiStore 的
        // file_path LIKE；改为按词条来源过滤：md frontmatter 的 sources 文件路径
        // + wiki.db 里的来源切片 source（切片溯源已从 md 迁到 db）。
        if let source = source, !source.isEmpty {
            hits = hits.filter { hit in
                guard let original = WikiStore.readOriginal(filePath: hit.filePath) else {
                    return false
                }
                if original.markdown.localizedCaseInsensitiveContains(source) { return true }
                return store.sourceChunks(for: hit.filePath).contains {
                    $0.source.localizedCaseInsensitiveContains(source)
                }
            }
        }

        // 双轨检索：wiki 词条BM25 + 原文本切片库BM25（文本库回路只用 FTS，
        // 不依赖 embedding / reranker，wiki 模式下模型预加载本就跳过它们）。
        let textHits: [SearchHit]
        do {
            // 直接用 metadata store 跑 FTS，不经过 decisionCoarseFTS 的
            // `try? ensureMetadataStore()`（它会把库打不开的错误吞成空数组）。
            let textStore = try ensureMetadataStore()
            textHits = try textStore.searchFTS(query: query,
                                               topK: max(3, wikiTopK),
                                               sourceContains: source)
        } catch {
            AgentLog.warning("[wiki] 原文切片 BM25 轨失败：\(error.localizedDescription)")
            textHits = []
        }

        guard !(hits.isEmpty && textHits.isEmpty) else {
            let built = store.pageCount() > 0
            // 参考实现 organizer 把 _index.md 作为「未来智能体第一个读的目录」、
            // SKILL.md 作为用法说明；零命中时把两者的绝对路径交给模型，
            // file_tools 可直接通览全部词条后再定位。
            let dir = wikiDirectory as NSString
            let hint = built
                ? "（wiki 词条索引与原文切片库均未命中「\(query)」，可换措辞重试；也可用 file_tools "
                  + "读取用法说明 \(dir.appendingPathComponent("SKILL.md")) 与目录索引 "
                  + "\(dir.appendingPathComponent("_index.md")) 通览全部词条后再定位）"
                : "（知识 Wiki 尚未构建：请先完成知识同步，再在设置 → 知识同步中执行「构建知识 Wiki」）"
            return RAGRetrievalOutcome(context: "wiki 检索无命中。\n\(hint)", citations: [])
        }

        var citations: [RAGCitation] = []
        var seenCitationIDs = Set<String>()
        var contextSections: [String] = []
        var sourceChunkRefs: [WikiChunkRef] = []
        // ① wiki 轨：全部命中进气泡；top-1 词条原文进上下文，其余给描述索引。
        for hit in hits.prefix(3) {  // 气泡与 context 都只取 wiki top3
            guard let original = WikiStore.readOriginal(filePath: hit.filePath) else {
                continue  // 页文件被外部删除：索引过期，跳过该命中。
            }
            let fileName = (hit.filePath as NSString).lastPathComponent
            let isPrimary = citations.isEmpty
            let id = "wiki|\(hit.filePath)"
            guard seenCitationIDs.insert(id).inserted else { continue }
            citations.append(RAGCitation(
                id: id, rank: citations.count + 1,
                source: original.title.isEmpty ? fileName : original.title,
                heading: fileName, text: original.markdown,
                score: hit.score, isPrimary: isPrimary))
            let record = WikiPageParser.parse(markdown: original.markdown,
                                              filePath: hit.filePath)
            // 切片溯源已从 md 迁到 wiki.db；从映射表取，兼容旧页 md 里残留的字段。
            let dbChunks = store.sourceChunks(for: hit.filePath)
            sourceChunkRefs.append(contentsOf: dbChunks.isEmpty ? record.sourceChunks : dbChunks)
            if isPrimary {
                contextSections.append("""
                【wiki 词条 #1】\(original.title)（\(fileName)）
                \(WikiBuilder.retrievalExcerpt(markdown: original.markdown,
                                              limit: WikiBuilder.retrievalBodyCharLimit))
                """)
            } else {
                let summary = record.description.isEmpty
                    ? String(record.body.prefix(160)) : record.description
                contextSections.append("""
                【wiki 词条 #\(citations.count)】\(original.title)（\(fileName)）
                描述：\(summary)
                正文路径：\(hit.filePath)（可用 file_tools 按行读取全文）
                """)
            }
        }

        // ② 原文本切片轨：top3 全部进气泡；top-1 原文进上下文供模型总结。
        // citation id 统一用 chunk|<rowID>，③ 的来源切片若与它相同会被 seenCitationIDs
        // 过滤，避免同一原文切片冒出两个气泡。
        let textTop = Array(textHits.prefix(3))
        var seenTextRowID = Set<Int64>()
        for (idx, hit) in textTop.enumerated() {
            let id = "chunk|\(hit.rowID)"
            guard seenCitationIDs.insert(id).inserted else { continue }
            seenTextRowID.insert(hit.rowID)
            citations.append(RAGCitation(
                id: id, rank: citations.count + 1,
                source: (hit.source as NSString).lastPathComponent,
                heading: hit.heading, text: hit.text,
                score: hit.score, isPrimary: idx == 0))
            if idx == 0 {
                contextSections.append("""
                【原文切片 #1】\((hit.source as NSString).lastPathComponent)（\(hit.heading)）
                \(String(hit.text.prefix(1_000)))
                """)
            }
        }

        // ③ wiki 词条来源切片：按 chunkID 精确回读原文，进气泡供点击。
        // 气泡数量设上限，避免一个词条跨多批累积后几十个 chip 把 UI 撑爆；
        // 核心句仍覆盖全部来源切片（见 ④），只是气泡不全量展示。
        let bubbleSourceCap = 12
        var seenChunkID = Set<String>()
        let orderedRefs = sourceChunkRefs.filter { seenChunkID.insert($0.chunkID).inserted }
        let sourceHits: [SearchHit]
        do {
            let metadataStore = try ensureMetadataStore()
            // 多库构建时 chunkID 带 `zoneID|` 前缀（见 Agent.allZonesKnowledgeGraphSourceChunks），
            // 而词条只存于默认库、默认库的 chunks 表是裸 id。直接按带前缀 id 查
            // 恒为空 → 剥掉前缀再查一次（默认分区切片的正文就在本库）。非默认
            // 分区切片的正文在各自库，这里取不到，由 multiZoneSearch 逐库检索时
            // 各自的原文 FTS 轨补气泡。
            var wanted: [String] = []
            var seenWanted = Set<String>()
            for ref in orderedRefs {
                let candidates = [ref.chunkID,
                                  ref.chunkID.split(separator: "|", maxSplits: 1).last
                                      .map(String.init) ?? ref.chunkID]
                for id in candidates {
                    guard !id.isEmpty, seenWanted.insert(id).inserted else { continue }
                    wanted.append(id)
                }
            }
            sourceHits = try metadataStore.chunks(withIDs: wanted, limit: 256)
        } catch {
            AgentLog.warning("[wiki] 词条来源切片回读失败：\(error.localizedDescription)")
            sourceHits = []
        }
        var sourceBubbles = 0
        for hit in sourceHits where sourceBubbles < bubbleSourceCap {
            let id = "chunk|\(hit.rowID)"
            guard seenCitationIDs.insert(id).inserted else { continue }
            sourceBubbles += 1
            citations.append(RAGCitation(
                id: id, rank: citations.count + 1,
                source: (hit.source as NSString).lastPathComponent,
                heading: hit.heading.isEmpty ? "词条来源切片" : hit.heading,
                text: hit.text, score: 0, isPrimary: false))
        }

        // ④ 核心观点句：原文切片 top2/top3 + wiki 词条来源切片，按 rowID 去重后
        // **合并成一次** CoreOpinionExtractor 调用（逐条调用各自跑 O(n²) TextRank，
        // 64 条会耗时数十秒）。合并后按预算截断，避免核心句被后面的内容挤掉。
        let supplemental = textTop.dropFirst() + sourceHits
        var seenRowID = Set<Int64>()
        let deduped = supplemental.filter { seenRowID.insert($0.rowID).inserted }
        if !deduped.isEmpty {
            let mergedText = deduped.map(\.text).joined(separator: "\n")
            let core = try? await Self.withTimeout(10) {
                CoreOpinionExtractor.compressed(mergedText, query: query,
                                                topN: CoreOpinionExtractor.perMethodTopN)
            }
            if let core = core, !core.isEmpty {
                // 放在最前：内核 L1 按 maxChars 从尾部裁剪，核心句放最后会
                // 在长 context 下被静默丢掉，用户要求"提供给模型参考"就落空。
                contextSections.insert("""
                【核心观点句（原文剩余切片 + 词条来源切片去重提取）】
                \(String(core.prefix(2_000)))
                """, at: 0)
            }
        }

        guard !citations.isEmpty else {
            return RAGRetrievalOutcome(
                context: "（wiki 索引命中但页文件已丢失，请重新构建知识 Wiki）", citations: [])
        }
        // 热点记账：三轨命中的原始文档 source 都算（双轨检索的 wiki 词条轨经
        // 来源切片拿到 source，原文 FTS 轨与词条来源切片轨直接是 hit.source）。
        // 记到本引擎 wiki.db；多分区由各 zone 引擎各自记录，构建前统一聚合。
        var hotSources = sourceChunkRefs.map { $0.source }
        hotSources += textHits.map { $0.source }
        hotSources += sourceHits.map { $0.source }
        recordWikiHotHits(hotSources)

        return RAGRetrievalOutcome(
            context: contextSections.joined(separator: "\n\n---\n\n"),
            citations: citations,
            maxScore: hits.isEmpty ? (textHits.first?.score ?? 0) : 1.0,
            relevanceConfirmed: !hits.isEmpty || !textHits.isEmpty)
    }

    /// 知识库内容变化后图谱失效：标记 stale 并丢弃内存图，检索自动回退 naive，
    /// 直到用户重新构建知识图谱。
    private func invalidateKnowledgeGraph(reason: String) {
        guard let store = try? ensureKnowledgeGraphStore() else { return }
        do {
            try store.markBuildState(.stale)
            kgLock.lock()
            kgGraph = nil
            kgLock.unlock()
            AgentLog.info("[kg] 图谱已失效（\(reason)），重新构建后才能使用图谱检索")
        } catch {
            AgentLog.warning("[kg] 图谱失效标记写入失败：\(error.localizedDescription)")
        }
    }

    /// 新切片入库后，仅对未进入图谱的切片做增量抽取，并合并进现有图谱与快照。
    private func updateKnowledgeGraphIncrementally() async {
        // 先判定切片是否被改写/删除；这一步不依赖辅助模型，否则无 auxLLM
        // 时会直接 return，旧图谱保持 complete，后续会用失效的 chunk 引用。
        guard let store = try? ensureKnowledgeGraphStore(),
              store.buildState() == .complete else { return }
        // 已有切片被改写/删除时，增量无法撤回旧证据，只能整体重建。
        guard let refs = try? store.listChunkRefs() else { return }
        // 多分区/极速模式构建的图谱其切片带 zone 前缀、存于外部切片表，
        // 增量比对必须把它们一并纳入，否则裸 id 与前缀 id 不匹配会误判全部切片被删。
        let allRefs = refs + store.listExternalChunkRefs()
        let current = Dictionary(uniqueKeysWithValues: allRefs.map {
            ($0.id, KnowledgeGraphBuilder.contentHash($0.text))
        })
        let processed = store.processedChunkHashes()
        if processed.contains(where: { current[$0.key] != $0.value }) {
            invalidateKnowledgeGraph(reason: "已有切片被修改或删除")
            return
        }
        // 跨分区/极速模式的图谱由手动全量构建生成；增量更新器只认本地 chunks 表，
        // 无法安全处理带 zone 前缀的外部切片，跳过增量以免重复抽取/误改图。
        // 外部切片变化会通过上面的 hash 比对被检测为 stale，提示用户重建。
        if !store.listExternalChunkRefs().isEmpty { return }
        guard let selection = resolveKnowledgeGraphLLM(preferred: nil) else { return }
        if selection.usedFallback {
            AgentLog.warning("[kg] 辅助模型不可用，增量抽取改用主模型 isolated 兜底"
                + "（抽取期间系统响应会变慢）")
            onMainModelFallback?()
        }
        let llm = selection.service
        guard let (_, graph) = try? ensureKnowledgeGraph() else { return }
        let builder = KnowledgeGraphBuilder(store: store, graph: graph, llm: llm,
                                            limits: kgExtractionLimits,
                                            format: config.ragKGExtractionFormat,
                                            maxConcurrency: config.ragKGMaxConcurrency)
        do {
            let result = try await builder.buildIncremental()
            // 只对变更项做内存图 upsert，避免整图重建；快照交给 1 秒防抖保存。
            for entity in result.changedEntities {
                graph.replaceEntity(entity)
            }
            for id in result.removedRelationshipIDs {
                graph.removeRelationship(id: id)
            }
            for relationship in result.changedRelationships {
                graph.replaceRelationship(relationship)
            }
            if result.stats.chunksProcessed > 0 {
                AgentLog.info("[kg] 增量更新：\(result.stats.chunksProcessed) 个切片，"
                    + "变更实体 \(result.stats.entities)、关系 \(result.stats.relationships)")
            }
        } catch {
            try? store.markBuildState(.stale)
            AgentLog.warning("[kg] 增量更新失败，图谱标记为 stale：\(error.localizedDescription)")
        }
    }

    /// 同步收尾后的增量图谱更新转到后台：同步先返回，图谱稍后补齐。
    /// 同一时刻只跑一个；运行期间再次触发只记 pending，结束后补跑一轮。
    private func scheduleIncrementalKnowledgeGraphUpdate() {
        kgIncrementalLock.lock()
        if kgIncrementalScheduled {
            kgIncrementalPending = true
            kgIncrementalLock.unlock()
            AgentLog.info("[kg] 增量更新仍在后台执行，本次同步结束后补跑")
            return
        }
        kgIncrementalScheduled = true
        kgIncrementalLock.unlock()
        Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            await self.updateKnowledgeGraphIncrementally()
            self.kgIncrementalLock.lock()
            self.kgIncrementalScheduled = false
            let rerun = self.kgIncrementalPending
            self.kgIncrementalPending = false
            self.kgIncrementalLock.unlock()
            if rerun {
                self.scheduleIncrementalKnowledgeGraphUpdate()
            }
        }
    }

    /// 等待后台增量图谱更新结束（测试用；生产路径不需要等待）。
    func waitForIncrementalKnowledgeGraphUpdate() async {
        while true {
            kgIncrementalLock.lock()
            let running = kgIncrementalScheduled
            kgIncrementalLock.unlock()
            guard running else { return }
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
    }

    /// 手动触发图谱实体消歧：用向量语义相似度对同指实体做进一步合并。
    ///
    /// 「构建知识图谱」阶段仅做字符全匹配（快速、不依赖向量），本方法用于事后
    /// 「进一步」收敛重复实体（如「川普」与「特朗普」）。需要 embedding 可用
    /// （懒加载 store 会校验，缺失时抛错）。合并后重建内存图并落快照。
    @discardableResult
    public func resolveKnowledgeGraphDuplicates(threshold: Double = 0.90) async throws
        -> (mergedGroups: Int, removedEntities: Int, entities: Int, relationships: Int) {
        let store = try ensureKnowledgeGraphStore()
        let (_, graph) = try ensureKnowledgeGraph()
        let result = try await store.resolveEntityDuplicates(threshold: threshold)
        graph.rebuild(entities: result.entities, relationships: result.relationships)
        return (result.mergedGroups, result.removedEntities,
                result.entities.count, result.relationships.count)
    }

    // MARK: - 知识图谱 MCP 门面

    /// 图谱检索策略（GraphRAG 风格）。
    public enum GraphSearchMode: String, Sendable {
        /// 从命中实体拉邻边与关联实体，适合问具体细节。
        case local
        /// 从命中关系反查两边实体及度数，适合跨文档的宏观主题/总结。
        case global
        /// 实体和关系两路都做，子图轮询交织合并，适合既要细节又要全貌。
        case hybrid
        /// 实体 + 关系 + 原文 chunk 全部都做，适合在图谱语境之上还想要原始文本片段兜底。
        case mix
    }

    /// 图谱检索结果。
    public struct GraphSearchResult: Sendable {
        public let mode: String
        public let entities: [KGEntity]
        public let relationships: [KGRelationship]
        public let chunks: [String]
        public init(mode: String, entities: [KGEntity],
                    relationships: [KGRelationship], chunks: [String]) {
            self.mode = mode
            self.entities = entities
            self.relationships = relationships
            self.chunks = chunks
        }
    }

    public func graphEntity(named name: String) -> KGEntity? {
        (try? ensureKnowledgeGraph().1.entity(named: name)) ?? nil
    }

    public func graphNeighbors(name: String) -> [String] {
        (try? ensureKnowledgeGraph().1.neighbors(of: name)) ?? []
    }

    public func graphDegree(name: String) -> Int {
        (try? ensureKnowledgeGraph().1.degree(of: name)) ?? 0
    }

    public func graphIncidentRelationships(name: String) -> [KGRelationship] {
        (try? ensureKnowledgeGraph().1.incidentRelationships(of: name)) ?? []
    }

    public func graphSubgraph(root: String, depth: Int,
                              edgeTypes: [String]?) -> KGSubgraph {
        (try? ensureKnowledgeGraph().1.subgraph(root: root, depth: depth, edgeTypes: edgeTypes))
            ?? KGSubgraph(entities: [], relationships: [])
    }

    public func graphPath(from a: String, to b: String,
                          algorithm: KGPathAlgorithm) -> KGPath {
        (try? ensureKnowledgeGraph().1.shortestPath(from: a, to: b, algorithm: algorithm))
            ?? KGPath(nodes: [], relationships: [])
    }

    /// 新增实体节点（写入存储层 + 内存图，并落快照）。
    public func graphAddEntity(name: String, type: String = "") async throws -> KGEntity {
        let store = try ensureKnowledgeGraphStore()
        let (_, graph) = try ensureKnowledgeGraph()
        let now = Date().timeIntervalSince1970
        // 同名实体（含 UNKNOWN 占位）就地升级，避免同一实体出现两行。
        if var existing = try store.entityByName(name) {
            if !type.isEmpty { existing.type = type }
            existing.updatedAt = now
            try store.upsertEntity(existing)
            graph.upsertEntity(existing)
            graph.flush()
            return existing
        }
        let entity = KGEntity(id: UUID().uuidString, name: name, type: type,
                              description: "", properties: [:], sourceIDs: [],
                              createdAt: now, updatedAt: now)
        try store.upsertEntity(entity)
        graph.upsertEntity(entity)
        graph.flush()
        return entity
    }

    /// 新增关系边（同一对实体合并 keywords/来源；端点不存在时落库 `UNKNOWN` 占位）。
    public func graphAddRelationship(source: String, target: String,
                                     relation: String) async throws -> KGRelationship {
        let store = try ensureKnowledgeGraphStore()
        let (_, graph) = try ensureKnowledgeGraph()
        let now = Date().timeIntervalSince1970
        if var existing = try store.relationship(byPair: source, dst: target) {
            var keywords = Set(existing.relationType.split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty })
            let trimmed = relation.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { keywords.insert(trimmed) }
            existing.relationType = keywords.sorted().joined(separator: ",")
            existing.updatedAt = now
            try store.upsertRelationship(existing)
            graph.upsertRelationship(existing)
            graph.flush()
            return existing
        }
        let rel = KGRelationship(id: UUID().uuidString, srcEntity: source, dstEntity: target,
                                 relationType: relation, description: "", weight: 1.0,
                                 properties: [:], sourceIDs: [], createdAt: now, updatedAt: now)
        try store.upsertRelationship(rel)
        for endpoint in [source, target] {
            if (try store.entityByName(endpoint)) == nil {
                let placeholder = KGEntity(id: "unknown-\(endpoint.lowercased())",
                                           name: endpoint, type: "UNKNOWN",
                                           description: "", properties: [:], sourceIDs: [],
                                           createdAt: now, updatedAt: now)
                try store.upsertEntity(placeholder)
            }
        }
        graph.upsertRelationship(rel)
        graph.flush()
        return rel
    }

    /// 删除实体节点及其关联边（存储层 + 内存图同步）。
    public func graphDeleteEntity(name: String) async throws {
        let store = try ensureKnowledgeGraphStore()
        let (_, graph) = try ensureKnowledgeGraph()
        try store.deleteEntity(name: name)
        graph.deleteEntity(name)
        graph.flush()
    }

    /// 图谱检索（GraphRAG 风格）：local/global/hybrid/mix 四种策略。
    /// 命中实体/关系先用字符包含匹配（不依赖 embedding，始终可用）；
    /// mix 模式额外叠加原文 chunk 兜底。
    public func graphSearch(query: String, mode: GraphSearchMode,
                            topK: Int = 20) async throws -> GraphSearchResult {
        let totalStarted = Date()
        let graphStarted = Date()
        let (_, graph) = try ensureKnowledgeGraph()
        let graphSeconds = Date().timeIntervalSince(graphStarted)
        var matchSeconds = 0.0
        var expandSeconds = 0.0
        var mixSearchSeconds = 0.0
        var entityCount = 0
        var relationshipCount = 0
        var chunkCount = 0
        let ms: (Double) -> String = { String(format: "%.0fms", $0 * 1000) }
        defer {
            AgentLog.info("[kg][direct] graphSearch 耗时: "
                + "图谱加载=\(ms(graphSeconds)), "
                + "关键词匹配=\(ms(matchSeconds)), "
                + "子图扩展/排序=\(ms(expandSeconds)), "
                + "mix原文检索=\(ms(mixSearchSeconds)), "
                + "总计=\(ms(Date().timeIntervalSince(totalStarted)))；"
                + "mode=\(mode.rawValue), 实体=\(entityCount), "
                + "关系=\(relationshipCount), 原文=\(chunkCount)")
        }
        let matchStarted = Date()
        let tokens = query.lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { $0.count >= 2 }
        let allE = graph.allEntities()
        let allR = graph.allRelationships()
        let matchedE = allE.filter { e in
            let hay = (e.name + " " + e.type + " " + e.description).lowercased()
            return tokens.contains { hay.contains($0) }
        }
        let matchedR = allR.filter { r in
            let hay = (r.relationType + " " + r.srcEntity + " " + r.dstEntity + " " + r.description)
                .lowercased()
            return tokens.contains { hay.contains($0) }
        }
        matchSeconds = Date().timeIntervalSince(matchStarted)
        let expandStarted = Date()

        var entities: [KGEntity] = []
        var relationships: [KGRelationship] = []

        func collectEntity(_ e: KGEntity) {
            if !entities.contains(where: { $0.name.lowercased() == e.name.lowercased() }) {
                entities.append(e)
            }
        }
        func collectRelationship(_ r: KGRelationship) {
            if !relationships.contains(where: { $0.id == r.id }) {
                relationships.append(r)
            }
        }

        switch mode {
        case .local:
            // 命中实体的 1 跳邻居子图（适合具体细节）。
            for e in matchedE {
                collectEntity(e)
                for nb in graph.neighbors(of: e.name) {
                    if let ne = graph.entity(named: nb) { collectEntity(ne) }
                }
                for rel in graph.incidentRelationships(of: e.name) { collectRelationship(rel) }
            }
        case .global:
            // 命中关系反查两端实体 + 度数（适合跨文档宏观主题/总结）。
            for r in matchedR {
                collectRelationship(r)
                for end in [r.srcEntity, r.dstEntity] {
                    if let e = graph.entity(named: end) { collectEntity(e) }
                }
            }
            entities.sort { graph.degree(of: $0.name) > graph.degree(of: $1.name) }
            relationships.sort { graph.relationRank($0) > graph.relationRank($1) }
        case .hybrid:
            // 实体 + 关系两路都做，子图轮询交织合并。
            for e in matchedE {
                collectEntity(e)
                for nb in graph.neighbors(of: e.name) {
                    if let ne = graph.entity(named: nb) { collectEntity(ne) }
                }
                for rel in graph.incidentRelationships(of: e.name) { collectRelationship(rel) }
            }
            for r in matchedR {
                collectRelationship(r)
                for end in [r.srcEntity, r.dstEntity] {
                    if let e = graph.entity(named: end) { collectEntity(e) }
                }
            }
        case .mix:
            // hybrid + 原文 chunk 兜底。
            let hybrid = try await graphSearch(query: query, mode: .hybrid, topK: topK)
            entities = hybrid.entities
            relationships = hybrid.relationships
        }

        expandSeconds = Date().timeIntervalSince(expandStarted)
        if entities.count > topK { entities = Array(entities.prefix(topK)) }
        if relationships.count > topK { relationships = Array(relationships.prefix(topK)) }

        let mixStarted = Date()
        var chunks: [String] = []
        if mode == .mix {
            if let hits = try? await search(query: query, topK: min(topK, 10), source: nil) {
                chunks = hits.map { $0.text }
            }
        }
        mixSearchSeconds = Date().timeIntervalSince(mixStarted)
        entityCount = entities.count
        relationshipCount = relationships.count
        chunkCount = chunks.count
        return GraphSearchResult(mode: mode.rawValue, entities: entities,
                                 relationships: relationships, chunks: chunks)
    }

    /// 启动时把本地 Embedding / Reranker 权重加载好并保持常驻。
    ///
    /// 首次检索现场加载 ONNX session 实测要 10~15s；提前加载后首问只付检索时间。
    /// 单个模型失败只记录到 `failures`，不影响另一个模型继续预加载。
    @discardableResult
    /// 组装（幂等）后台回填服务。闭包在运行时取当前 store/embedding/colbert，
    /// 避免持有失效引用（配置切换/close 后会重建这些实例）。
    private func ensureBackfillService() -> VectorBackfillService {
        backfillLock.lock()
        if let service = backfillService {
            backfillLock.unlock()
            return service
        }
        let context = VectorBackfillService.Context(
            vectorPendingCount: { [weak self] in
                guard let self, !self.config.colbertReaderEnabled,
                      !self.config.isDecisionMode, !self.config.isWikiMode,
                      let store = try? self.ensureStore() else { return 0 }
                return store.pendingVectorCount()
            },
            backfillVectorBatch: { [weak self] limit, cancel in
                guard let self, !self.config.isDecisionMode, !self.config.isWikiMode,
                      let store = try? self.ensureStore() else { return 0 }
                let pending = store.nextPendingTexts(limit: limit)
                guard !pending.isEmpty else { return 0 }
                // 静态向量模式：blink 编码后写入独立静态向量库，不碰主向量表。
                if self.config.isStaticMode {
                    let gate = Self.backfillEmbeddingGate
                    guard await gate.acquire() else { return 0 }
                    defer { gate.release() }
                    let vectors = try await self.staticEncodeDocuments(pending.map(\.text))
                    guard vectors.count == pending.count else {
                        throw AgentError.storage("静态向量回填数量与待处理切片不一致")
                    }
                    guard let staticStore = try? self.makeStaticVectorStore() else { return 0 }
                    var done = 0
                    for (i, item) in pending.enumerated() {
                        if cancel() { break }
                        do {
                            try staticStore.fillPending(rowID: item.rowid, vector: vectors[i])
                            done += 1
                        } catch {
                            store.retryPendingVector(rowid: item.rowid)
                            AgentLog.warning("[backfill] 静态向量回填失败 rowid=\(item.rowid)："
                                + error.localizedDescription)
                        }
                    }
                    return done
                }
                // 走自适应子批调度器（与主 ingest 同策略），而非原始 provider。
                guard let embedding = self.backfillEmbeddingScheduler() else { return 0 }
                let texts = pending.map(\.text)
                // 多分区实例共享同一 embedding provider：跨 engine 的后台回填必须
                // 全局串行，否则并发 forward 触发 Metal 竞态（崩溃）。
                let gate = Self.backfillEmbeddingGate
                guard await gate.acquire() else { return 0 }
                defer { gate.release() }
                let requiresSignatures = store.binaryStorageEnabled
                let expectedBinaryDimension = store.binaryDimension
                let expectedBinarySource = store.binarySource
                let vectors: [[Float]]
                let signatures: [Data]?
                // 硬约束：二值存储开启时，一次前向必须同时产出向量与签名。
                // 绝不再降级成 embedDocuments 写 dense-only——那是「回填完成后
                // 仍缺二值向量」的根源。签名接口不可用/数量不符时整批失败、
                // pending 原样保留，等 provider 恢复后用同一批文本重算。
                if requiresSignatures {
                    guard let output = try await embedding.embedDocumentsWithSignatures(texts) else {
                        throw AgentError.storage(
                            "二值存储已开启，但当前 embedding 不提供签名接口；"
                            + "本批保持 pending，禁止写入无签名的 dense 向量")
                    }
                    vectors = output.vectors
                    signatures = output.signatures
                } else {
                    vectors = try await embedding.embedDocuments(texts)
                    signatures = nil
                }
                guard vectors.count == pending.count else {
                    throw AgentError.storage("回填 embedding 数量与待处理切片不一致")
                }
                if requiresSignatures {
                    guard let signatures, signatures.count == pending.count else {
                        throw AgentError.storage(
                            "回填二值签名数量与待处理切片不一致："
                            + "\(signatures?.count ?? 0) != \(pending.count)")
                    }
                }
                // embedding 前向可能耗时数秒；期间同步结束的 closeIfPending 会关闭 store。
                // 必须重新取一次连接，否则下面的 fill 全部报「数据库已关闭」。
                guard let writeStore = try? self.ensureStore() else {
                    if requiresSignatures {
                        throw AgentError.storage("二值回填期间向量库不可用，本批保持 pending")
                    }
                    return 0
                }
                if requiresSignatures {
                    guard writeStore.binaryStorageEnabled,
                          writeStore.binaryDimension == expectedBinaryDimension,
                          writeStore.binarySource == expectedBinarySource else {
                        throw AgentError.storage(
                            "回填期间二值存储能力变化（位宽/来源/可用性不一致）；"
                            + "本批保持 pending，下次用当前配置重算")
                    }
                }
                var done = 0
                for (i, item) in pending.enumerated() {
                    if cancel() { break }
                    do {
                        try writeStore.fillPendingVector(rowid: item.rowid, vector: vectors[i],
                                                         binarySignature: signatures?[i])
                        done += 1
                    } catch let mismatch as BinarySignatureWidthMismatchError {
                        // 位宽不一致不降级：签名来自当前 provider，其位宽才是正确位宽。
                        // 丢弃旧 store 并按当前配置重建（bin 表按当前签名位宽重建、
                        // 计数归零），本批剩余条目保持 pending 由后续批次补齐。
                        AgentLog.warning("[backfill] \(mismatch)，重建向量库对齐二值位宽；"
                            + "rowid=\(item.rowid) 及本批剩余条目待下轮重试")
                        discardStoreForBinaryRealignment()
                        break
                    } catch {
                        // 单条失败退避重试（2s，排到队尾），不永久丢弃、不饿死后续切片。
                        // 若连接刚被关闭，重新取连接再退避，避免对已关闭库执行 UPDATE。
                        let retryStore = (try? self.ensureStore()) ?? writeStore
                        retryStore.retryPendingVector(rowid: item.rowid)
                        AgentLog.warning("[backfill] 切片回填失败，2s 后重试 rowid=\(item.rowid)："
                            + error.localizedDescription)
                    }
                }
                return done
            },
            colbertPendingCount: { [weak self] in
                guard let self, self.config.colbertReaderEnabled,
                      let colbert = self.colbertService() else { return 0 }
                return colbert.pendingEncodeCount()
            },
            backfillColbertBatch: { [weak self] limit, cancel in
                guard let self, let colbert = self.currentColbert() else { return 0 }
                return try await colbert.backfillPending(limit: limit, shouldCancel: cancel)
            },
            rescanMissing: { [weak self] in
                guard let self, !self.config.colbertReaderEnabled,
                      !self.config.isDecisionMode, !self.config.isWikiMode,
                      let store = try? self.ensureStore() else { return 0 }
                if self.config.isStaticMode,
                   let staticStore = try? self.makeStaticVectorStore() {
                    return (try? staticStore.enqueueMissing()) ?? 0
                }
                return store.enqueueMissingVectors()
            },
            onDrained: { [weak self] hadWork in
                guard let self else { return }
                // 静态模式：稀疏索引按缺失切片增量补齐（模型自带 WordPiece 分词）。
                if self.config.isStaticMode {
                    self.ensureShimmerIndexForNewChunks()
                }
                // 仅当本轮确实回填过切片才触发 ANN：避免无 pending 的纯同步
                // 每 3 秒空转后也去构建/续建索引，产生无谓开销和误导日志。
                if hadWork, !self.config.isStaticMode {
                    self.scheduleANNAutoBuild(log: { AgentLog.info($0) })
                }
                // 通知 UI 刷新完备状态（自动回填不经过 AppModel 的事件点）。
                self.onBackgroundStatusChanged?()
            },
            log: { message in AgentLog.info(message) })
        let service = VectorBackfillService(context: context)
        backfillService = service
        backfillLock.unlock()
        return service
    }

    /// 当前可用的普通向量库（持锁读取，配置切换时为 nil）。
    private func currentStore() -> VectorStore? {
        storeLock.lock(); defer { storeLock.unlock() }
        return store
    }

    private func currentEmbedding() -> EmbeddingProvider? {
        storeLock.lock(); defer { storeLock.unlock() }
        return embedding
    }

    /// 自适应子批参数（主 ingest 与后台回填共用同一套配置）。
    private func makeEmbeddingOptions() -> AdaptiveEmbeddingScheduler.Options {
        .init(minBatchSize: config.ragEmbeddingMinBatch,
              maxBatchSize: config.ragEmbeddingMaxBatch,
              initialBatchSize: config.ragEmbeddingInitialBatch,
              step: config.ragEmbeddingBatchStep,
              memoryLimitMB: Double(config.ragEmbeddingMemoryLimitMB),
              throughputTolerance: config.ragEmbeddingThroughputTolerance,
              probeBatches: config.ragEmbeddingProbeBatches,
              probeSeconds: config.ragEmbeddingProbeSeconds,
              tokenBudgetMin: config.ragEmbeddingTokenBudgetMin,
              tokenBudgetMax: config.ragEmbeddingTokenBudgetMax,
              initialTokenBudget: config.ragEmbeddingTokenBudgetInitial,
              tokenBudgetStep: config.ragEmbeddingTokenBudgetStep)
    }

    /// 后台回填专用调度器（惰性创建，config 变化后重建）。
    private func backfillEmbeddingScheduler() -> AdaptiveEmbeddingScheduler? {
        backfillSchedulerLock.lock(); defer { backfillSchedulerLock.unlock() }
        guard let base = embedding else { return nil }
        if let scheduler = backfillScheduler { return scheduler }
        let scheduler = AdaptiveEmbeddingScheduler(base: base,
                                                   options: makeEmbeddingOptions())
        backfillScheduler = scheduler
        return scheduler
    }

    private func currentColbert() -> ColBERTReaderService? {
        colbertLock.lock(); defer { colbertLock.unlock() }
        return colbertReader
    }

    /// 同步完成后启动/继续后台回填。幂等。
    /// 向量模式下按需扫描 chunks 中缺向量的行补入队列：从决策模式切回时，
    /// 决策入库跳过了 embedding（enqueuePending=false），这些切片需要在此补齐。
    /// enqueueMissingVectors 会先比对分区库里的完备标记，已确认无缺失且状态未变
    /// 时直接跳过扫描——启动时每个分区都全表扫一遍正是卡死数分钟的根源。
    public func kickBackfill() {
        if !config.colbertReaderEnabled && !config.isDecisionMode && !config.isWikiMode,
           let store = try? ensureStore() {
            store.enqueueMissingVectors()
        }
        ensureBackfillService().kick()
    }

    /// 同步请求停止后台回填（stopSync 用）：不等待退出，循环下一检查点即停。
    public func requestStopBackfill() {
        backfillLock.lock()
        backfillService?.requestStop()
        backfillLock.unlock()
    }

    /// 停止后台回填（close/deinit 用）。
    private func stopBackfill() async {
        backfillLock.lock()
        let service = backfillService
        backfillLock.unlock()
        await service?.stop()
    }

    /// 当前模式向量库完备状态：(切片总数, 已计算数, 待计算数, 是否完备)。
    /// 向量模式看 index.sqlite chunks/pending；极速模式看 colbert.db document/编码队列。
    /// 决策模式不用向量，返回完备（UI 不显示该行）。
    public func vectorCompleteness() -> (total: Int, filled: Int, pending: Int, complete: Bool) {
        if config.isColbertMode {
            guard let colbert = colbertService() else { return (-1, 0, 0, false) }
            let c = colbert.encodingCompleteness()
            guard c.total >= 0 else { return (-1, 0, 0, false) }
            return (c.total, c.filled, c.pending,
                    c.pending == 0 && c.filled >= c.total)
        }
        if config.isDecisionMode || config.isWikiMode { return (0, 0, 0, true) }
        guard let store = try? ensureStore() else { return (-1, 0, 0, false) }
        if config.isStaticMode {
            guard let staticStore = try? makeStaticVectorStore() else { return (-1, 0, 0, false) }
            let c = store.vectorCompleteness()
            let filled = (try? staticStore.indexedCount()) ?? 0
            return (c.total, filled, c.pending,
                    c.pending == 0 && filled >= c.total)
        }
        let c = store.vectorCompleteness()
        return (c.total, c.filled, c.pending,
                c.pending == 0 && c.filled >= c.total)
    }

    /// 手动触发向量增补：入队缺失项并启动后台回填；返回本次新入队条数。
    @discardableResult
    public func requestVectorBackfill() -> Int {
        var enqueued = 0
        if config.isColbertMode {
            // 极速模式：pending 由 texts-only 自动入队；这里只 kick 后台编码。
            kickBackfill()
        } else if !config.isDecisionMode && !config.isWikiMode,
                  let store = try? ensureStore() {
            // 用户手动「补做向量」必须真扫一遍：启动用的完备标记只代表上次
            // 自动补扫的结论，手动入口要能复核被外部改动/异常绕过的缺口。
            if config.isStaticMode, let staticStore = try? makeStaticVectorStore() {
                enqueued = (try? staticStore.enqueueMissing()) ?? 0
            } else {
                enqueued = store.enqueueMissingVectors(force: true)
            }
            kickBackfill()
        }
        return enqueued
    }

    /// 后台回填状态（供 UI/诊断）。
    public func backfillStatus() -> (running: Bool, pending: Int, processed: Int, error: String?) {
        backfillLock.lock()
        let service = backfillService
        backfillLock.unlock()
        guard let service else { return (false, 0, 0, nil) }
        return (service.isRunning, service.pendingCount,
                service.processedTotal, service.lastError)
    }

    public func preloadAuxiliaryModels() async -> RAGPreloadOutcome {
        var loaded: [String] = []
        var failures: [String] = []
        // wiki 模式只依赖 FTS5 词条索引（构建期用 LLM，检索期零模型依赖）：
        // 不预载 embedding / reranker，避免无关模型白占内存。
        if config.isWikiMode {
            return RAGPreloadOutcome(loaded: [], failures: [])
        }
        // 检索阅读模式与普通 embedding / reranker 完全解耦：只预加载 ColBERT，
        // 不把无关模型拉进内存（也不会因它们缺失而报错）。
        if let colbert = colbertService() {
            do {
                try await colbert.preload()
                loaded.append("ColBERT(\(config.colbertModel))")
            } catch {
                failures.append("ColBERT(\(config.colbertModel)): "
                    + error.localizedDescription)
            }
            if !loaded.isEmpty {
                AgentLog.info("[rag] 预加载完成并常驻：\(loaded.joined(separator: "、"))")
            }
            for failure in failures {
                AgentLog.warning("[rag] 预加载失败：\(failure)")
            }
            return RAGPreloadOutcome(loaded: loaded, failures: failures)
        }
        if let embedding {
            do {
                try await embedding.preload()
                loaded.append(embedding.identifier)
            } catch {
                failures.append("Embedding(\(embedding.identifier)): "
                    + error.localizedDescription)
            }
        }
        // 关闭重排序时不必白占内存加载 reranker。
        if config.ragRerankEnabled, let reranker {
            do {
                try await reranker.preload()
                loaded.append(reranker.identifier)
            } catch {
                failures.append("Reranker(\(reranker.identifier)): "
                    + error.localizedDescription)
            }
        }
        if !loaded.isEmpty {
            AgentLog.info("[rag] 预加载完成并常驻：\(loaded.joined(separator: "、"))")
        }
        for failure in failures {
            AgentLog.warning("[rag] 预加载失败：\(failure)")
        }
        return RAGPreloadOutcome(loaded: loaded, failures: failures)
    }

    /// 尝试占用 ingest 独占标志；已有 ingest/close/reload 时返回 false。
    private func tryBeginIngest() -> Bool {
        ingestFlagLock.lock(); defer { ingestFlagLock.unlock() }
        guard !ingestActive else { return false }
        ingestActive = true
        return true
    }

    private func releaseIngestFlag() {
        ingestFlagLock.lock()
        ingestActive = false
        ingestFlagLock.unlock()
    }

    /// 同步结束后的延迟关闭（由 ingest 的 defer 调用）。
    ///
    /// 不能直接调用 `close()`：它会把 `cancelRequested` 置为 true，
    /// 若此时已有新的 ingest 抢到标志，会把新同步误取消。
    private func closeIfPending() {
        storeLock.lock()
        let pending = closePending
        storeLock.unlock()
        guard pending else { return }
        // 另一个 ingest 已开始：保留 pending，由它的 defer 再次尝试。
        guard tryBeginIngest() else { return }
        defer { releaseIngestFlag() }
        storeLock.lock()
        closePending = false
        storeLock.unlock()
        searchLock.lock(); defer { searchLock.unlock() }
        storeLock.lock()
        store?.close()
        store = nil
        metadataStore?.close()
        metadataStore = nil
        storeLock.unlock()
        // 延迟关闭路径也要释放 ColBERT 连接/模型，否则多分区 close 时泄漏。
        shutdownColbert()
    }

    public func cancel() {
        cancelLock.lock(); defer { cancelLock.unlock() }
        cancelRequested = true
    }

    private var isCancelled: Bool {
        cancelLock.lock(); defer { cancelLock.unlock() }
        return cancelRequested
    }

    // MARK: Ingest

    /// 入库摘要按书并行度：核心句提取是纯 CPU 计算，书与书之间无依赖，
    /// 5 并发在 8-10 核机器上能把长书（200+ 章）的总耗时压到串行的 1/4 左右。
    private static let ingestSummaryConcurrency = 5

    /// 入库收尾：用核心句压缩为本次新增/变更的文档补齐章节与全书摘要。
    ///
    /// 只在 `bookSummaryMode == .coreSentences` 时执行；辅助模型模式仍交给
    /// 空闲摘要任务。书与书之间按 `ingestSummaryConcurrency` 并行处理；
    /// 处理完即写库，`rag_outline` 在同步返回时就能读到完整的章节结构、
    /// 章节摘要与全书摘要。
    private func summarizeIngestedDocuments(store: VectorStore,
                                            log: @escaping (String) -> Void) async -> Int {
        guard config.bookSummaryMode == .coreSentences else { return 0 }
        let documents: [DocumentRecord]
        do {
            documents = try store.summaryCandidates(limit: 10_000)
        } catch {
            log("RAG: 入库摘要候选读取失败：\(error.localizedDescription)")
            return 0
        }
        guard !documents.isEmpty else { return 0 }
        let cancelled: () -> Bool = { [weak self] in
            Task.isCancelled || (self?.isCancelled ?? true)
        }
        // 滑动窗口：同时最多 5 本书，完成一本补位一本；取消时不再补位并
        // 取消在跑的任务（引擎会在章节间检查取消标记，已完成的章节保留）。
        var pending = documents.makeIterator()
        var completed = 0
        await withTaskGroup(of: (Int, String?).self) { group in
            func spawn(_ record: DocumentRecord) {
                group.addTask { [cancelled] in
                    await Self.summarizeOneBook(
                        record: record, store: store, cancelled: cancelled)
                }
            }
            for _ in 0..<min(Self.ingestSummaryConcurrency, documents.count) {
                guard let record = pending.next() else { break }
                spawn(record)
            }
            while let (done, message) = await group.next() {
                completed += done
                if let message { log(message) }
                guard !cancelled(), let record = pending.next() else {
                    if cancelled() { group.cancelAll() }
                    continue
                }
                spawn(record)
            }
        }
        return completed
    }

    /// 单本书的完整摘要流程：读 Markdown → 全部章节 → 全书摘要。
    /// 返回（完成本数，日志行）；正文缺失/为空静默跳过，与串行版语义一致。
    private static func summarizeOneBook(record: DocumentRecord,
                                         store: VectorStore,
                                         cancelled: @escaping () -> Bool) async -> (Int, String?) {
        guard !cancelled(),
              !record.mdPath.isEmpty,
              let markdown = try? String(contentsOfFile: record.mdPath, encoding: .utf8),
              !markdown.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return (0, nil)
        }
        let engine = BookSummaryEngine(store: store, summaryMode: .coreSentences)
        do {
            let chapter = try await engine.processNextChapter(
                document: record, markdown: markdown, llm: nil,
                now: Date(), isCancelled: cancelled, maxChapters: Int.max)
            guard chapter.totalSections > 0, chapter.chapterCompleted else { return (0, nil) }
            _ = try await engine.processBookSummary(
                document: record, markdown: markdown, llm: nil,
                now: Date(), isCancelled: cancelled)
            return (1, "RAG: 入库摘要已补齐 \(record.docName)"
                + "（\(chapter.totalSections) 章，核心句）")
        } catch {
            return (0, "RAG: 入库摘要生成失败 \(record.docName)：\(error.localizedDescription)")
        }
    }

    /// 增量同步知识库。返回统计；同一实例并发调用会被拒绝。
    ///
    /// ANN 索引的自动构建与知识图谱的增量抽取都在同步收尾后转到后台任务执行，
    /// 因此同步一返回，检索与状态查询即可继续（两者都不持有 `searchLock`）。
    public func ingest(force: Bool = false,
                       progress: ((Int, Int, String) -> Void)? = nil,
                       log: ((String) -> Void)? = nil) async -> IngestStats {
        guard tryBeginIngest() else {
            var stats = IngestStats()
            stats.errors.append("另一次同步正在进行，已忽略本次请求")
            return stats
        }
        let logFn: (String) -> Void = { message in
            if let log { log(message) } else { AgentLog.info(message) }
        }
        // 同步期间允许两个 Ovis 实例并行识别；最后一个 OCR 任务结束时
        // 由 OCRModelLifecycle 立即释放权重，不等 3 分钟空闲回收。
        await LocalModelFactory.shared.beginOCRJob()
        var stats = IngestStats()
        var autoBuildRequested = false
        defer {
            invalidateStatusCache()
            releaseIngestFlag()
            closeIfPending()
            // ANN 构建改由后台回填服务的 onDrained 回调触发：等向量全部回填
            // 完成后再建，避免早期构建的索引漏掉后回填的低 rowid 切片。
            // autoBuildRequested 保留供诊断，不再在此立即调度。
            Task { await LocalModelFactory.shared.endOCRJob() }
        }
        cancelLock.lock(); cancelRequested = false; cancelLock.unlock()

        guard FileManager.default.fileExists(atPath: knowledgeBase) else {
            stats.errors.append("知识库目录不存在: \(knowledgeBase)")
            return stats
        }
        let colbertMode = config.colbertReaderEnabled
        // 决策判定 / wiki 模式只用 FTS / 词条索引，不需要 embedding；向量模式必须有。
        if !colbertMode && !config.isDecisionMode && !config.isWikiMode {
            guard embedding != nil else {
                stats.errors.append("embedding 模型不可用")
                return stats
            }
        }

        // 解析引擎 / 切片参数 / embedding 模型变化会让旧切片失效。
        // 签名按文件记录在 manifest 中：配置变化时逐文件重建，中途取消后
        // 已完成的文件保持新签名，下次同步只继续处理剩余文件。
        let configSignature = makeIngestSignature()
        let signatureHash = Self.contentHash(configSignature)
        let effectiveForce = force
        if colbertMode {
            // 检索阅读模式与普通 embedding / 切片参数完全解耦：只报告
            // ColBERT 侧参数，不再依赖 embedding 模型窗口收口切片。
            logFn("RAG: 检索阅读模式（ColBERT 大分片），"
                + "模型 \(config.colbertModel)，量化 \(config.colbertQuantBits)bit，"
                + "粗筛 \(config.colbertCoarseCandidates)，精选 \(config.colbertTopN)")
        } else {
            // 每次同步都打印一次生效的切片参数：用户可据此核对「面板设置 →
            // 实际切片 → 检索呈现」是否一致，而不是只看面板数字。
            let effectiveChunking = Self.resolvedChunkingOptions(config: config,
                                                                 embedding: embedding)
            logFn("RAG: 切片参数 \(effectiveChunking.options.chunkSizeTokens) token"
                + "（含 overlap \(effectiveChunking.options.overlapTokens)），"
                + "语义切片 \(config.ragSemanticChunking ? "开" : "关")"
                + (effectiveChunking.clampedFrom.map {
                    "，面板设置的 \($0) 已按 embedding 模型输入上限收口"
                } ?? ""))
        }

        let files = scanFiles()
        logFn("RAG: 开始同步，共 \(files.count) 个文件（force=\(effectiveForce)）")
        // 检索阅读模式旁路普通向量库；该库仅用于文档元数据/大纲，打开失败
        // （embedding 模型缺失/未就绪）不阻塞 ColBERT 同步与检索。
        let store: VectorStore?
        if colbertMode || config.isDecisionMode || config.isWikiMode {
            // 检索阅读 / 决策判定 / wiki 模式用「仅元数据」store：不依赖 embedding
            // 是否就绪。极速的向量检索由 ColBERT 库承担；决策只用 FTS；wiki 走
            // 词条索引。三者都只需 chunks+FTS。
            store = try? ensureMetadataStore()
            if store == nil {
                logFn("RAG: 文档元数据库未打开；检索不受影响，但目录/摘要可能不可用")
            }
        } else {
            do {
                store = try ensureStore()
            } catch {
                stats.errors.append(error.localizedDescription)
                logFn("RAG: 索引库初始化失败：\(error.localizedDescription)")
                return stats
            }
        }
        // 检索阅读模式旁路接管索引库；删除清理也要同步到 colbert 库。
        let colbertRef = colbertService()
        let existingChunkCount: Int
        do {
            existingChunkCount = colbertMode
                ? (try colbertRef?.totalChunkCount() ?? 0)
                : (store?.count ?? 0)
        } catch {
            // colbert.db 打不开/查询失败：本次同步中止。继续写入有把计数
            // 错当成 0 而误判「索引为空」的风险。
            stats.errors.append("colbert 索引库读取失败：\(error.localizedDescription)")
            logFn("RAG: colbert 索引库读取失败，已中止本次同步：\(error.localizedDescription)")
            return stats
        }
        // B 方案闸门：配置与索引指纹不符时不静默删数据，但也不能继续写入
        // （新向量与旧向量语义/类型不同，混在一个库里检索结果不可信）。
        // 检索阅读模式不使用普通向量通道；静态向量模式的稠密/稀疏检索走独立的
        // chunk_vectors_static / chunk_shimmer_vectors，均不读写主向量表 chunk_vectors，
        // 主库维度不匹配与静态模式无关，二者都不适用该闸门。
        if !colbertMode, !config.isStaticMode, let reason = store?.rebuildReason {
            stats.errors.append("向量库需要重建（\(reason)）；"
                + "请先在设置中执行「重建向量库」再同步")
            logFn("RAG: 向量库待重建（\(reason)），已拒绝本次同步；全文检索仍可用")
            return stats
        }
        logFn("RAG: 索引库就绪（现有 \(existingChunkCount) 切片）")
        if effectiveForce {
            // force 会先删后插全部来源；旧索引的 rowid 全部失效，续建没有意义。
            // 同步开始前直接重置对应库的 ANN，结束后由后台任务按需全量重建。
            // 检索阅读模式的索引在 colbert.db（colbertRef），不在 index.sqlite（store）。
            do {
                if colbertMode {
                    try colbertRef?.resetANN()
                } else {
                    try store?.dropANNIndex()
                }
                logFn("RAG: 强制同步前已重置 \(colbertMode ? "ColBERT" : "普通向量") ANN 索引，"
                    + "结束后将按需重建")
            } catch {
                logFn("RAG: 重置 ANN 索引失败（不影响本次同步）：\(error.localizedDescription)")
            }
        }

        var manifest = manifestStore.load()
        logFn("RAG: manifest 载入 \(manifest.count) 条")
        // SimHash 近似副本索引：从已入库条目的指纹构建（一次构建，所有并发 worker 只读）。
        let simhashIndex = SimHashDedupe.Index()
        var simhashBackfill: [String: String] = [:]
        for (key, entry) in manifest
        where entry.complete != false && entry.duplicateOf == nil && entry.discarded != true {
            if let fp = entry.simhash {
                simhashIndex.insert(key: key, fingerprintHex: fp)
            } else if !entry.mdPath.isEmpty,
                      let md = try? String(contentsOfFile: entry.mdPath, encoding: .utf8),
                      !md.isEmpty {
                // 旧库升级：条目无 simhash 时从 markdown 缓存补算一次，回填 manifest。
                let fp = SimHashDedupe.fingerprint(md)
                simhashIndex.insert(key: key, fingerprintHex: fp)
                simhashBackfill[key] = fp
            }
        }
        if !simhashBackfill.isEmpty {
            var updated: [String: RAGManifestEntry] = [:]
            for (key, fp) in simhashBackfill {
                guard var entry = manifest[key] else { continue }
                entry.simhash = fp
                manifest[key] = entry
                updated[key] = entry
            }
            manifestStore.merge(updated: updated, removed: [])
        }
        // 数据库被删除/重建但 manifest 还在时，增量逻辑会把所有文件当成
        // 「未变化」而跳过，知识库永久为空；此时必须全量重建。
        // 检索阅读模式用 colbert 库判断「索引是否为空」。
        // colbert 计数失败（-1）时保守视为「有数据」：不能因瞬时 IO 错误
        // 清空 manifest 触发整库重建，宁可下次同步再判。
        let indexHasChunks: Bool
        if colbertMode {
            indexHasChunks = ((try? colbertRef?.totalChunkCount()) ?? -1) != 0
        } else {
            indexHasChunks = store?.hasChunks ?? false
        }
        if !indexHasChunks, !manifest.isEmpty {
            logFn("RAG: 索引库为空但 manifest 仍存在，执行全量重建")
            manifest.removeAll()
            manifestStore.clear()
        }
        // 显式强制全量重建时先把所有条目标记为待重建：如果用户中途停止，
        // 未处理文件不会带着旧签名被下次同步误判为「已完成」。
        if effectiveForce, !manifest.isEmpty {
            let stale = manifest.mapValues { entry -> RAGManifestEntry in
                var copy = entry
                copy.ingestSignature = nil
                return copy
            }
            manifestStore.merge(updated: stale, removed: [])
            manifest = stale
        }
        let staleCount = manifest.values.filter { $0.ingestSignature != signatureHash }.count
        if !effectiveForce, staleCount > 0 {
            logFn("RAG: \(staleCount) 个文件使用旧签名（配置变化或上次未完成），将逐文件重建")
        }

        // 原始文件采样指纹去重：同一本书放在不同目录时只解析一个代表文件。
        // 默认信任 manifest 里的 mtime + size + 指纹，未变化文件不再读盘采样；
        // force 或 verify_fingerprint 开启时才重新校验内容。
        let (uniqueFiles, duplicateGroups) = Self.groupDuplicateFiles(
            files, manifest: manifest, force: effectiveForce,
            verifyFingerprint: config.ragVerifyFingerprint)
        let total = uniqueFiles.count
        let duplicateCount = duplicateGroups.reduce(0) { $0 + $1.duplicates.count }
        if duplicateCount > 0 {
            logFn("RAG: 文件指纹去重：跳过 \(duplicateCount) 个重复副本，"
                + "实际处理 \(total)/\(files.count) 个文件")
        }

        let currentSources = Set(files.map { $0.path })
        var removedKeys = Set<String>()

        // 1) 清理已删除文件的向量与缓存。
        for (source, entry) in manifest where !currentSources.contains(source) {
            do {
                if let colbertRef {
                    try colbertRef.delete(source: source)
                } else {
                    _ = try store?.deleteBySource(source)
                }
                // 文档摘要/大纲记录也要删除，否则 rag_outline 会一直列出已删文件。
                // 用一个错误聚合把附属删除也纳入失败判定：任一失败都不从 manifest 移除，
                // 下次同步重新遍历该来源再试，避免 documents 表留下孤儿记录。
                var cleanupError: String?
                do { try store?.deleteDocumentByMdPath(entry.mdPath) }
                catch { cleanupError = error.localizedDescription }
                do { try store?.deleteDocument(docName: entry.docName) }
                catch { cleanupError = cleanupError ?? error.localizedDescription }
                if FileManager.default.fileExists(atPath: entry.mdPath) {
                    do { try FileManager.default.removeItem(atPath: entry.mdPath) }
                    catch { cleanupError = cleanupError ?? error.localizedDescription }
                }
                if let cleanupError {
                    stats.errors.append("删除附属记录失败 \(source): \(cleanupError)")
                    continue
                }
                removedKeys.insert(source)
                stats.removed += 1
                logFn("RAG: 删除已不存在文档 \(source)")
            } catch {
                stats.errors.append("删除失败 \(source): \(error.localizedDescription)")
            }
        }

        // 2) 多文件并发：最多 6 个文件同时解析（ragIngestConcurrency，
        //    上限 6）；每个文件内部
        //    「解析 → 切片 → embedding → 入库」形成流水线。
        //    embedding 由共享调度器串行进入模型，并按吞吐/内存自动调整子批。
        //    检索阅读模式完全旁路该调度器（nil），不依赖 embedding 模型。
        let scheduler: AdaptiveEmbeddingScheduler?
        if colbertMode || config.isDecisionMode || config.isWikiMode {
            // 三种模式都不做 embedding（极速用 ColBERT 编码，决策只用 FTS，
            // wiki 走词条索引）。
            scheduler = nil
        } else if let baseEmbedding = embedding {
            scheduler = AdaptiveEmbeddingScheduler(
                base: baseEmbedding,
                options: makeEmbeddingOptions(),
                log: logFn)
        } else {
            stats.errors.append("embedding 模型不可用")
            return stats
        }
        let binarySignaturesEnabled = !colbertMode
            && effectiveVectorElementType != .bin
            && scheduler?.binaryDimension != nil
        let jobs = uniqueFiles.enumerated().map { index, file in
            IngestJob(index: index, total: total, file: file,
                      label: "[\(index + 1)/\(total)] \(file.relativePath)")
        }
        let accumulator = IngestAccumulator()
        let concurrency = min(max(1, config.ragIngestConcurrency), 6,
                              max(1, uniqueFiles.count))
        // 与转换工具同一套分批策略：≥16MB 的 PDF 单独成批、批间串行，
        // 避免「一个文件夹里大批大文件」同时解析导致内存叠加。
        // 文件内部仍按 PDFProcessingPlan 收紧页级窗口。
        let fileSizes = jobs.map {
            PDFProcessingPlan.fileSize(of: URL(fileURLWithPath: $0.file.path))
        }
        let batches = PDFProcessingPlan.batchIndices(
            fileSizes: fileSizes,
            baseConcurrency: concurrency,
            heavyFileBytes: PDFProcessingPlan.largeFileBytes)
        let heavyCount = fileSizes.filter { $0 >= PDFProcessingPlan.largeFileBytes }.count
        if heavyCount > 0 {
            logFn("RAG: \(heavyCount)/\(total) 个大文件将逐个解析，避免并发叠加内存")
        }
        let registry = parserRegistry
        let storeRef = store
        let manifestStoreRef = manifestStore
        // 已删除文件不再作为副本的保留来源，避免 tombstone 误判为仍完整。
        var snapshot = manifest
        for key in removedKeys { snapshot.removeValue(forKey: key) }
        let manifestSnapshot = snapshot
        // 正文哈希去重登记表：解析/清洗后就能判断的内容副本不再切片/embedding。
        // 历史 manifest 条目在首次命中时验证库内切片，避免 tombstone 指向空来源。
        let contentRegistry = ContentDedupRegistry(
            manifest: snapshot,
            sources: currentSources,
            isUsable: { source in
                // colbert 计数失败（-1）保守视为可用：把有效来源误判为空
                // 会让内容去重登记表错误地保留/丢弃副本。
                let count = (try? Self.chunkCount(source: source, store: storeRef,
                                                  colbert: colbertRef)) ?? -1
                return count != 0
            })
        let markdownDirRef = markdownDir
        let knowledgeBaseRef = knowledgeBase
        let signature = signatureHash
        let force = effectiveForce
        let configRef = config
        let cancelledCheck: () -> Bool = { [weak self] in
            guard let self else { return true }
            return self.isCancelled
        }

        // 批间串行、批内并发：轻文件最多 concurrency 个同时处理，
        // 大文件所在批次只有它自己。
        for batch in batches {
            if Task.isCancelled || cancelledCheck() { break }
            let batchJobs = batch.map { jobs[$0] }
            let queue = IngestJobQueue(batchJobs)
            await withTaskGroup(of: Void.self) { group in
                for _ in 0..<batchJobs.count {
                    group.addTask {
                        while let job = await queue.next() {
                            if Task.isCancelled || cancelledCheck() { break }
                            let outcome = await Self.process(
                                job: job,
                                force: force,
                                config: configRef,
                                binarySignaturesEnabled: binarySignaturesEnabled,
                                registry: registry,
                                contentRegistry: contentRegistry,
                                store: storeRef,
                                embedding: scheduler,
                                colbertReader: colbertRef,
                                manifestStore: manifestStoreRef,
                                manifestSnapshot: manifestSnapshot,
                                simhashIndex: simhashIndex,
                                signatureHash: signature,
                                markdownDir: markdownDirRef,
                                knowledgeBase: knowledgeBaseRef,
                                isCancelled: cancelledCheck,
                                log: logFn,
                                progress: progress
                            )
                            await accumulator.record(outcome)
                            if outcome.cancelled { break }
                        }
                    }
                }
                await group.waitForAll()
            }
        }
        // 兜底唤醒：worker 在异常路径退出时也不能让等待同一正文的任务永久挂起。
        contentRegistry.cancelAll()

        if isCancelled { stats.cancelled = true }
        for outcome in await accumulator.snapshot() {
            if outcome.discarded { stats.discarded += 1 }
            if outcome.skipped { stats.skipped += 1 }
            if outcome.processed {
                stats.processed += 1
                stats.chunks += outcome.chunks
            }
            if outcome.deduplicated { stats.deduplicated += 1 }
            if outcome.cancelled { stats.cancelled = true }
            if let error = outcome.error { stats.errors.append(error) }
        }
        // 已删除文件的 manifest 条目统一收尾；成功/失败条目已由 worker 逐文件落盘。
        manifestStore.merge(updated: [:], removed: removedKeys)

        if stats.cancelled {
            logFn("RAG: 同步已取消，跳过副本向量清理由下次完整同步执行")
        } else {
            // 同步完成后按 content hash 再做一次全局去重，兜住本轮未能提前
            // 判定（例如并发时序/旧版本 manifest）的正文副本。
            stats.deduplicated += Self.deduplicateByContentHash(
                manifestStore: manifestStore,
                duplicateGroups: duplicateGroups,
                existingSources: Set(manifest.keys),
                signatureHash: signatureHash,
                store: store,
                colbertReader: colbertRef,
                markdownDir: markdownDir,
                knowledgeBase: knowledgeBase,
                log: logFn)
            if stats.deduplicated > 0 {
                logFn("RAG: 副本去重完成，移除 \(stats.deduplicated) 个重复来源的向量")
            }
        }
        // 全局签名文件仅作「最近一次完整完成」的诊断记录；增量判断以每个
        // manifest 条目的 ingestSignature 为准，因此取消后仍能续跑。
        if !stats.cancelled {
            try? AtomicFile.write(Data((configSignature + "\n").utf8),
                                  to: ingestSignaturePath)
        }
        if stats.cancelled {
            logFn("RAG: 同步已停止 — \(stats.summary)")
            logFn("RAG: 已完成文件已保留，下次同步将从剩余未完成文件继续")
        } else {
            progress?(total, total, "")
            if let metrics = scheduler?.metricsSnapshot(), metrics.texts > 0 {
                logFn(String(format: "RAG: embedding 实测 %ld token，%.0f token/秒，"
                             + "峰值内存 %.0f MB，当前预算 %ld token / 最多 %ld 条",
                             metrics.tokens, metrics.tokensPerSecond,
                             metrics.peakMemoryMB, metrics.tokenBudget,
                             metrics.maxBatchTexts))
            }
            // 入库后立即补齐章节/全书摘要（核心句模式），保证同步返回时
            // rag_outline 的目录、章节摘要与全书摘要都已可用。
            if let store {
                let summaryStarted = Date()
                let summarized = await summarizeIngestedDocuments(store: store, log: logFn)
                if summarized > 0 {
                    logFn("RAG: 入库摘要补齐完成 — \(summarized) 本，"
                        + "耗时 \(Self.elapsedText(summaryStarted))")
                }
            }
            // 静态模式：切片正文已全部入库（含去重/摘要），同步补齐 shimmer 稀疏
            // 索引到无缺口，保证 ingest 返回后立刻具备完整稀疏召回能力。
            // blink 稠密向量仍走后台回填，与 shimmer 相对独立。
            await syncShimmerIndexAfterIngest(logFn: logFn)
            logFn("RAG: 同步完成 — \(stats.summary)")
            // 切片正文已入库，启动后台向量/编码回填；同步到此即刻返回，软件可立即使用。
            kickBackfill()
            // 同步成功后按需构建/续建 ANN 索引。放到 defer 里、独占标志释放后
            // 由后台任务执行：同步返回即可继续检索，构建不再冻结读路径。
            autoBuildRequested = true
        }
        // journal 已在 worker 内增量追加；同步结束时压实成单文件基线，
        // 下一次加载不必回放整轮同步的全部记录。放在所有 merge（含收尾去重）
        // 之后，保证 manifest.json 对诊断/外部读取仍是最新完整快照。
        manifestStore.compact()
        // 新切片/去重完成后：去重改变了 chunk 标识，只能重建；纯新增则增量更新图谱。
        // 增量抽取转到后台，同步立即返回，不再等图谱抽完。
        // 极速/决策/wiki 模式都不参与知识图谱：极速没有普通切片；决策只用 FTS、
        // 设计上不依赖 embedding；wiki 自建词条索引，不消费图谱。
        if colbertMode || config.isDecisionMode || config.isWikiMode {
            // no-op
        } else if stats.deduplicated > 0 {
            invalidateKnowledgeGraph(reason: "切片去重改变了 chunk 标识")
        } else if stats.processed > 0 {
            scheduleIncrementalKnowledgeGraphUpdate()
        }
        return stats
    }

    /// 影响切片内容的配置签名。
    ///
    /// 检索阅读模式与普通 embedding / 切片参数完全解耦：该模式下只记录
    /// ColBERT 相关的模型与量化配置，普通 embedding 后端、向量元素类型、
    /// Matryoshka 维度、切片大小等变化都不会触发 ColBERT 库重建。
    /// manifest 文件名按「切片存储归属」分组：向量/决策共用 index.sqlite 的 chunks
    /// → 共用 manifest.json；极速用 colbert.db → 独立 manifest-colbert.json。
    /// 这样模式切换后各自读回自己的 manifest、签名自洽，不触发全量重建。
    static func manifestFileName(for config: AgentConfig) -> String {
        config.isColbertMode ? "manifest-colbert.json" : "manifest.json"
    }

    private func makeIngestSignature() -> String {
        // 渲染/清洗逻辑变化时递增，强制旧缓存文件重建。
        // 8：结构化清洗档（HTML/Office/EPUB 保真）+ HTML 本地框架接力 +
        //    Office 备注/列表/脚注/日期格式完善。
        // 9：语义切片改为 CJK 无空格拼接 + 弱边界短片合并。
        // 10：语义切片相似度改用内置 ONNX 模型（CPU）。
        // 11：语义切片模型更换为 potion-multilingual-128M int4（无 512 token 上限）。
        // 12：语义切片模型可配置（blink / potion）；切换必须触发逐文件重建，
        //     否则旧模型的切片会被当作「文件未变化」继续沿用。
        var fields: [(String, String)] = [
            ("pipeline_version", "12"),
            ("pdf_engine", config.ragPDFEngine.rawValue),
            ("epub_ocr_engine", config.ragEPUBOCREngine.rawValue),
            ("ocr_engine", config.ragOCREngine),
            ("ocr_model", config.ragOCRModelName),
            ("ocr_path", config.ragOCRModelPath),
            ("ocr_preprocess", String(config.ragOCRPreprocess)),
            ("ocr_binarize", String(config.ragOCRBinarize)),
        ]
        if config.colbertReaderEnabled {
            // 开关本身必须进签名：切换模式要触发全量重建，否则旧模式切片的
            // manifest 命中会让新模式无数据。
            fields.append(contentsOf: [
                ("colbert_reader", "1"),
                // 模型仓库与量化位数决定多向量语义与落盘格式，变化必须重建。
                ("colbert_model", config.colbertModel),
                ("colbert_quant_bits", String(config.colbertQuantBits)),
                // 文档侧 token 剪枝改变了 token 序列与量化残差；v1 起旧库必须
                // 重建，避免新旧编码混用导致 MaxSim 分数不可比。
                ("colbert_token_prune", "1"),
                // 极速模式同样用语义模型切大分片，模型切换必须重建。
                ("semantic_model", config.ragSemanticModel.lowercased()),
            ])
            return fields.map { "\($0.0)=\($0.1)" }.joined(separator: "\n")
        }
        let embeddingModel = config.localEmbeddingModel.isEmpty
            ? config.ragEmbeddingModel : config.localEmbeddingModel
        fields.append(contentsOf: [
            ("chunk_size", String(config.ragChunkSize)),
            ("chunk_overlap", String(config.ragChunkOverlap)),
            // 语义切片开关会改变切片边界：不进签名的话，切换后旧切片会被
            // 当作「文件未变化」继续沿用，设置等于没生效。
            ("semantic_chunking", String(config.ragSemanticChunking)),
            // 语义模型切换会改变断点：blink 与 potion 的相似度尺度不同，
            // 不进签名会让切换设置后旧切片继续沿用。
            ("semantic_model", config.ragSemanticModel.lowercased()),
            // embedding 后端 / 权重目录决定向量语义与可用窗口（切片收口上限），
            // 换后端后旧向量必须重算。
            ("embedding_backend", AgentConfig.normalizeEmbeddingBackend(
                config.localEmbeddingBackend)),
            ("embedding_path", config.localEmbeddingModelPath),
            ("embedding_model", embeddingModel),
            // 落盘元素类型与 Matryoshka 截断维都会改变向量本身（量化/截断），
            // 旧切片必须按新配置重算；未实际截断时记 0，避免无谓重建。
            ("vector_element_type", effectiveVectorElementType.rawValue),
            ("matryoshka_dim", String(effectiveMatryoshkaDimension)),
            ("colbert_reader", "0"),
        ])
        return fields.map { "\($0.0)=\($0.1)" }.joined(separator: "\n")
    }

    private var ingestSignaturePath: String {
        (ragDir as NSString).appendingPathComponent("ingest_signature.txt")
    }

    private func scanFiles() -> [ScannedFile] {
        let fm = FileManager.default
        let base = URL(fileURLWithPath: knowledgeBase)
        guard let enumerator = fm.enumerator(at: base,
                                             includingPropertiesForKeys: [.isRegularFileKey, .isDirectoryKey],
                                             options: [.skipsHiddenFiles, .skipsPackageDescendants]) else {
            return []
        }
        var output: [ScannedFile] = []
        for case let url as URL in enumerator {
            let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .isRegularFileKey])
            if values?.isDirectory == true {
                if url.lastPathComponent == ".rag" || url.lastPathComponent == "rag" {
                    enumerator.skipDescendants()
                }
                continue
            }
            guard values?.isRegularFile == true else { continue }
            let ext = url.pathExtension.lowercased()
            guard Self.supportedExtensions.contains(ext) else { continue }
            let path = url.path
            let relative = path.hasPrefix(knowledgeBase)
                ? String(path.dropFirst(knowledgeBase.count)).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
                : url.lastPathComponent
            // 跳过 sidecar 与隐藏缓存。
            if relative.hasSuffix(".meta.json") { continue }
            output.append(ScannedFile(path: path, relativePath: relative))
        }
        output.sort { $0.relativePath.localizedStandardCompare($1.relativePath) == .orderedAscending }
        return output
    }

    // MARK: - 单文件流水线

    /// 一个文件的完整处理：解析 → 清洗 → 切片 → embedding → 入库 → manifest。
    /// 多文件由 `ingest` 的 worker 池并发调用；共享的 store/manifest/scheduler
    /// 内部都有锁或串行队列。
    ///
    /// 检索阅读模式下 `store` / `embedding` 可为 nil：普通向量库与 embedding
    /// 完全不参与该模式的解析后流程。
    private static func process(
        job: IngestJob,
        force: Bool,
        config: AgentConfig,
        binarySignaturesEnabled: Bool,
        registry: DocumentParserRegistry,
        contentRegistry: ContentDedupRegistry,
        store: VectorStore?,
        embedding: AdaptiveEmbeddingScheduler?,
        colbertReader: ColBERTReaderService?,
        manifestStore: ManifestStore,
        manifestSnapshot: [String: RAGManifestEntry],
        simhashIndex: SimHashDedupe.Index,
        signatureHash: String,
        markdownDir: String,
        knowledgeBase: String,
        isCancelled: @escaping () -> Bool,
        log: @escaping (String) -> Void,
        progress: ((Int, Int, String) -> Void)?
    ) async -> IngestOutcome {
        let file = job.file
        let source = file.path
        var outcome = IngestOutcome(source: source)
        // 认领正文哈希后，无论成功、失败还是取消都要通知等待者，避免挂死。
        var contentDigest: String?
        defer {
            if let digest = contentDigest {
                if outcome.processed {
                    contentRegistry.complete(digest: digest, source: source)
                } else {
                    contentRegistry.fail(digest: digest, source: source)
                }
            }
        }

        if isCancelled() || Task.isCancelled {
            outcome.cancelled = true
            return outcome
        }

        progress?(job.index + 1, job.total, file.relativePath)
        let signature = Self.fileSignature(source)

        // 内容重复副本：文件未变化且保留来源仍完整时直接跳过，不重复解析。
        if !force, let signature, let entry = manifestSnapshot[source],
           let canonical = entry.duplicateOf, !canonical.isEmpty,
           entry.ingestSignature == signatureHash,
           abs(entry.mtime - signature.mtime) < 0.001,
           entry.size == signature.size,
           !entry.fingerprint.isEmpty,
           (!config.ragVerifyFingerprint
                || Self.sourceFingerprint(source, size: signature.size) == entry.fingerprint),
           let canonicalEntry = manifestSnapshot[canonical],
           canonicalEntry.complete == true,
           (canonicalEntry.chunkCount ?? 0) > 0,
           entry.digest.isEmpty || canonicalEntry.digest == entry.digest {
            outcome.skipped = true
            // 跳过不打逐文件日志：大库（数千文件）重启同步时逐条刷屏会造成
            // 数千次 UI 刷新风暴；跳过数量由完成汇总行统一呈现。
            return outcome
        }

        var canSkip = false
        var redoReason: String?
        if !force, let signature, let entry = manifestSnapshot[source] {
            if entry.ingestSignature != signatureHash {
                // 配置签名变化：顶部已汇总，逐文件不再刷屏。
            } else if entry.complete != true {
                redoReason = "上次未完整完成"
            } else if entry.discarded == true {
                // 正文过短、已在之前同步中整份丢弃：文件未变化就不再解析。
                if abs(entry.mtime - signature.mtime) >= 0.001 {
                    redoReason = "文件已变更"
                } else if entry.size != signature.size {
                    redoReason = "文件大小已变更"
                } else if config.ragVerifyFingerprint,
                          Self.sourceFingerprint(source, size: signature.size) != entry.fingerprint {
                    redoReason = "文件内容已变更"
                } else {
                    outcome.skipped = true
                    return outcome
                }
            } else if entry.chunkCount == nil || (entry.chunkCount ?? 0) <= 0 {
                redoReason = "缺少切片完成标记"
            } else if abs(entry.mtime - signature.mtime) >= 0.001 {
                redoReason = "文件已变更"
            } else if entry.size != signature.size {
                redoReason = "文件大小已变更"
            } else if entry.digest.isEmpty {
                redoReason = "摘要缺失"
            } else if config.ragVerifyFingerprint,
                      Self.sourceFingerprint(source, size: signature.size) != entry.fingerprint {
                // 默认信任 mtime + size；只有显式开启 verify_fingerprint 才为
                // 「保留时间戳的同尺寸改动」再读一遍采样指纹。
                redoReason = "文件内容已变更"
            } else if entry.mdPath.isEmpty
                        || !FileManager.default.fileExists(atPath: entry.mdPath) {
                redoReason = "Markdown 缓存缺失"
            } else {
                // 计数失败（如 colbert.db 瞬时打不开，-1）时保守触发重新入库：
                // 无法验证切片完整性，重做（重新 ingest 覆盖旧切片）是最终一致
                // 的选择；绝不能把错误当成 0 条或直接跳过验证。
                let actualChunks = (try? Self.chunkCount(source: source, store: store,
                                                         colbert: colbertReader)) ?? -1
                if actualChunks != entry.chunkCount {
                    // manifest 说完成，但库里没有对应切片（被删除/上次写入中断/外部改动）。
                    redoReason = actualChunks == -1
                        ? "索引切片计数失败，保守重做"
                        : "索引切片不完整（\(actualChunks)/\(entry.chunkCount ?? 0)）"
                } else {
                    canSkip = true
                }
            }
        }
        if canSkip {
            outcome.skipped = true
            return outcome
        }
        if let redoReason {
            log("RAG: \(job.label) 重新处理：\(redoReason)")
        }
        // 只有真正解析的文件才打「开始处理」日志：跳过路径静默，
        // 进度仍经 progress 回调刷新状态栏，完成汇总行呈现总账。
        let fileStarted = Date()
        log("RAG: \(job.label) 开始处理（\(Self.fileSizeText(source))）")

        do {
            let options = ParserOptions(config: config)
            guard let parser = registry.freshParser(for: URL(fileURLWithPath: source),
                                                    options: options) else {
                throw AgentError.unsupported("没有可用的解析器: \(file.relativePath)")
            }
            let parseStarted = Date()
            let parsed = try await Self.parse(file: file, parser: parser,
                                              options: options, label: job.label, log: log)
            // 解析/OCR 可能耗时很久；完成后立刻响应停止/取消。
            if isCancelled() || Task.isCancelled { throw AgentError.cancelled }

            // 标准解析器已在 finish() 中清洗；仅对自定义解析器兜底清洗一次。
            let text = parsed.metadata["cleaned"] == "1"
                ? parsed.text
                : DocumentCleaner.clean(
                    parsed.text, keepHeadersFooters: false,
                    profile: DocumentProfile.defaultProfile(
                        for: URL(fileURLWithPath: file.path)))
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw AgentError.parse("解析结果为空")
            }
            // 正文过短：多半是抽取失败遗留的书名/目录名或图片元数据，
            // 整份丢弃，不切片、不向量化，避免碎片污染检索结果。
            // 标题/目录行（DocumentOutline 能识别的行）整行不计入正文。
            let outlineNodes = DocumentOutline.extract(text, source: file.relativePath)
            let bodyCharacters = Self.bodyCharacterCount(
                text, headingStarts: Set(outlineNodes.map(\.start)))
            if bodyCharacters < Self.minBodyCharacters {
                let previous = manifestSnapshot[source]
                let marker = RAGManifestEntry(
                    mtime: signature?.mtime ?? 0,
                    size: signature?.size ?? 0,
                    fingerprint: Self.sourceFingerprint(source, size: signature?.size),
                    digest: "",
                    docName: file.relativePath,
                    mdPath: "",
                    ingestSignature: signatureHash,
                    chunkCount: 0,
                    complete: true,
                    discarded: true)
                // 该来源此前可能已入库（例如文件被改短）：旧切片、缓存 Markdown
                // 与文档记录/摘要必须一起清掉，避免继续命中旧内容。
                // 核心切片删除失败时不写 discarded 标记，保留 manifest 让下次同步重试，
                // 否则残留切片会永久留在库里参与检索。
                guard removeIndexedSource(source: source, entry: previous, store: store,
                                          colbertReader: colbertReader,
                                          markdownDir: markdownDir,
                                          knowledgeBase: knowledgeBase) else {
                    outcome.error = "\(file.relativePath): 旧切片清理失败，已保留记录待重试"
                    log("RAG: ✗ \(file.relativePath) 旧切片清理失败，保留记录待重试")
                    return outcome
                }
                // 没有切片/向量，下次同步内容不变时按 manifest 标记直接跳过。
                manifestStore.merge(updated: [source: marker], removed: [])
                outcome.discarded = true
                log("RAG: \(job.label) 丢弃（正文仅 \(bodyCharacters) 字，视为无效碎片）")
                return outcome
            }
            let parseBreakdown = Self.parseTimingText(parsed.metadata)
            let parseSeconds = Date().timeIntervalSince(parseStarted)

            // 正文去重前移到这里：同一内容无论来自不同目录还是不同格式
            // （md/html/pdf…），都只保留一份切片与向量。命中时直接写 tombstone，
            // 省掉一次切片和整篇 embedding；命中本轮在处理的文件则等它结束，
            // 避免把 tombstone 指向最终失败/取消的来源。
            let textDigest = Self.contentHash(text)
            let claim = await contentRegistry.claim(digest: textDigest, source: source)
            switch claim {
            case .duplicate(let canonical):
                let previous = manifestSnapshot[source]
                let marker = RAGManifestEntry(
                    mtime: signature?.mtime ?? 0,
                    size: signature?.size ?? 0,
                    fingerprint: Self.sourceFingerprint(source, size: signature?.size),
                    digest: textDigest,
                    docName: file.relativePath,
                    mdPath: "",
                    ingestSignature: signatureHash,
                    chunkCount: 0,
                    complete: false,
                    duplicateOf: canonical)
                // 该来源之前可能以独立文档入过库：清掉旧向量与 Markdown/摘要，
                // 避免检索同时命中两份正文。删除失败则不写 tombstone、保留 manifest
                // 待下次重试；否则 duplicateOf 会让该来源被永久跳过、残留切片无法清理。
                guard removeIndexedSource(source: source, entry: previous, store: store,
                                          colbertReader: colbertReader,
                                          markdownDir: markdownDir,
                                          knowledgeBase: knowledgeBase) else {
                    outcome.error = "\(file.relativePath): 重复来源清理失败，已保留记录待重试"
                    log("RAG: ✗ \(file.relativePath) 重复来源清理失败，保留记录待重试")
                    return outcome
                }
                manifestStore.merge(updated: [source: marker], removed: [])
                outcome.skipped = true
                outcome.deduplicated = true
                let keepName = manifestSnapshot[canonical]?.docName
                    ?? relativeSourcePath(canonical, knowledgeBase: knowledgeBase)
                log("RAG: \(job.label) 跳过（正文与 \(keepName) 相同，已写 tombstone）")
                return outcome
            case .owner:
                contentDigest = textDigest
            }
            if isCancelled() || Task.isCancelled { throw AgentError.cancelled }

            // SimHash 指纹（新文档才算）：入库前近似排重 + 写入 manifest 供后续同步复用。
            let simhashFP = contentDigest == nil ? nil : SimHashDedupe.fingerprint(text)
            // SimHash 近似副本排重（markdown 之后、切片入库之前）：
            // 与「已经入库」的文档高度相似时直接写 tombstone 跳过，不再切片/向量化。
            // 只对新文档（.owner）做；精确副本（.duplicate）上面已处理。
            if let fp = simhashFP {
                let cfg = SimHashDedupe.Config()
                if let near = simhashIndex.nearest(fp, threshold: cfg.hammingThreshold),
                   near.key != source,
                   manifestSnapshot[near.key]?.duplicateOf == nil {
                    // 内容复核：读已入库文档的 markdown 缓存算 3-gram Jaccard，
                    // 剔除「指纹碰巧接近但正文不同」的误判。
                    var isNearDuplicate = cfg.hammingThreshold == 0
                    if !isNearDuplicate, cfg.verifyContent,
                       let otherMD = manifestSnapshot[near.key]?.mdPath,
                       !otherMD.isEmpty,
                       let otherText = try? String(contentsOfFile: otherMD, encoding: .utf8) {
                        let j = SimHashDedupe.jaccard(text, otherText, config: cfg)
                        isNearDuplicate = j >= cfg.jaccardThreshold
                        log("RAG: \(job.label) SimHash 命中 \(near.key)（距离 \(near.distance)，Jaccard \(String(format: "%.2f", j))）\(isNearDuplicate ? "，判重跳过" : "，内容复核未过，保留")")
                    } else if !isNearDuplicate, cfg.verifyContent {
                        // 无 mdPath（旧条目/缓存缺失）：用指纹汉明兜底仍需谨慎，
                        // 保守起见不判重，避免误跳不同内容。
                        isNearDuplicate = false
                        log("RAG: \(job.label) SimHash 命中 \(near.key)（距离 \(near.distance)）但无 markdown 缓存可复核，保留")
                    }
                    if isNearDuplicate {
                        let previous = manifestSnapshot[source]
                        let marker = RAGManifestEntry(
                            mtime: signature?.mtime ?? 0, size: signature?.size ?? 0,
                            fingerprint: Self.sourceFingerprint(source, size: signature?.size),
                            digest: textDigest, docName: file.relativePath, mdPath: "",
                            ingestSignature: signatureHash, chunkCount: 0, complete: false,
                            duplicateOf: near.key, simhash: fp)
                        if let previous {
                            _ = removeIndexedSource(source: source, entry: previous,
                                                    store: store, colbertReader: colbertReader,
                                                    markdownDir: markdownDir,
                                                    knowledgeBase: knowledgeBase)
                        }
                        manifestStore.merge(updated: [source: marker], removed: [])
                        outcome.skipped = true
                        outcome.deduplicated = true
                        let keepName = manifestSnapshot[near.key]?.docName ?? near.key
                        log("RAG: \(job.label) 跳过（正文与 \(keepName) 近似重复，SimHash 距离 \(SimHashDedupe.hamming(fp, manifestSnapshot[near.key]?.simhash ?? fp) ?? 0)）")
                        return outcome
                    }
                }
            }

            if let colbertReader {
                // 检索阅读模式：旁路接管切片/embedding/入库/检索/精排全流程，
                // 改用 ColBERT 大分片多向量检索。top-1 分片进上下文供 LLM 总结，
                // 其余召回切片作为引用气泡附在回复后供用户点击阅读。
                let colbertStarted = Date()
                do {
                    // 正文先入库，ColBERT 编码由后台回填服务异步补齐；同步不再等待编码。
                    let count = try colbertReader.ingestTextsOnly(
                        markdown: text, source: source, title: file.relativePath,
                        sourceKey: source,
                        shouldCancel: { isCancelled() || Task.isCancelled })
                    let mdPath = Self.cacheMarkdownPath(for: source,
                                                        markdownDir: markdownDir,
                                                        knowledgeBase: knowledgeBase)
                    try AtomicFile.write(text, to: mdPath)
                    // 检索阅读模式同样登记 documents 元数据：文档列表、大纲、
                    // 章节/全书摘要都依赖这张表。store 由顶层用「仅元数据」方式打开
                    // （不依赖 embedding），保证目录与摘要稳定写入 index.sqlite；
                    // 切换回普通模式时读的就是同一份数据。
                    if let store {
                        let digestInfo = Self.buildDigest(parsed: parsed,
                                                          docName: file.relativePath,
                                                          markdown: text)
                        try store.upsertDocument(
                            docName: file.relativePath,
                            digest: digestInfo.digest,
                            chapters: digestInfo.chapters,
                            mdPath: mdPath,
                            contentHash: Self.contentHash(text))
                    }
                    let failedPages = parsed.metadata["failed_pages"].flatMap { Int($0) } ?? 0
                    let entry = RAGManifestEntry(
                        mtime: signature?.mtime ?? 0,
                        size: signature?.size ?? 0,
                        fingerprint: Self.sourceFingerprint(source, size: signature?.size),
                        digest: Self.contentHash(text),
                        docName: file.relativePath,
                        mdPath: mdPath,
                        ingestSignature: signatureHash,
                        chunkCount: count,
                        complete: failedPages == 0,
                        simhash: simhashFP)
                    manifestStore.merge(updated: [source: entry], removed: [])
                    if let simhashFP { simhashIndex.insert(key: source, fingerprintHex: simhashFP) }
                    outcome.processed = true
                    outcome.chunks = count
                    let pages = parsed.pageCount > 0 ? " / \(parsed.pageCount) 页" : ""
                    let failedPart = failedPages > 0
                        ? "，失败 \(failedPages) 页（下次同步将重试）" : ""
                    log("RAG: ✓ \(job.label) 检索阅读完成：\(text.count) 字符\(pages)，"
                        + "\(count) 分片\(failedPart)；"
                        + "ColBERT 入库 \(Self.elapsedText(colbertStarted))"
                        + "，总 \(Self.elapsedText(fileStarted))")
                    return outcome
                } catch AgentError.cancelled {
                    outcome.cancelled = true
                    return outcome
                } catch is CancellationError {
                    // 用户在文件编码中途停止同步：整文件事务已回滚，不写 manifest。
                    outcome.cancelled = true
                    return outcome
                } catch {
                    outcome.error = "\(file.relativePath): \(error.localizedDescription)"
                    log("RAG: ✗ \(file.relativePath) 检索阅读失败：\(error.localizedDescription)")
                    manifestStore.merge(updated: [:], removed: [source])
                    return outcome
                }
            }

            // 非检索阅读模式：向量库必须可用；embedding 调度器仅在向量模式必需
            // （决策判定 / wiki 模式不做 embedding，scheduler 为 nil 是合法的）。
            guard let store else {
                throw AgentError.storage("向量库不可用")
            }
            if !config.isDecisionMode && !config.isWikiMode && embedding == nil {
                throw AgentError.storage("embedding 模型不可用")
            }

            let chunkStarted = Date()
            var chunkDocument = parsed
            chunkDocument.text = text
            var lastChunkLog = Date()
            // 切片参数只有一处来源：设置面板（再按 embedding 模型窗口收口）。
            // 检索结果呈现等下游环节读同一个生效值，避免「设置了长切片、
            // 某个环节仍按短切片处理」。收口情况在同步开头统一打印一次。
            var chunkOptions = Self.resolvedChunkingOptions(config: config,
                                                            embedding: embedding).options
            // char 模式：中文 1 字约 0.65~0.8 token，把设置预算 ×1.2 作为
            // 字符数，片数与 token 模式更接近；仍按字符切、不调用 tokenizer。
            if chunkOptions.countingMode == .characters {
                chunkOptions.chunkSizeTokens = Int((Double(chunkOptions.chunkSizeTokens) * 1.2).rounded())
                chunkOptions.overlapTokens = Int((Double(chunkOptions.overlapTokens) * 1.2).rounded())
            }
            // tokens 模式：用精确 tokenizer 按真实 token 切；char 模式保持
            // 纯字符计数，不调用 tokenizer。
            if chunkOptions.countingMode == .tokens,
               let provider = embedding as? EmbeddingTokenCounting,
               let counter = await provider.makeTokenCounter() {
                chunkOptions.tokenCounter = counter
            }
            let chunks = await TextChunker(options: chunkOptions)
                .chunk(document: chunkDocument, variant: .hybrid) { done, total in
                    // 语义切片用本地词向量算相似度，大文档仍可能耗时较久——
                    // 与向量化进度同节奏（60 秒一条）输出切片进度。
                    let now = Date()
                    guard now.timeIntervalSince(lastChunkLog) >= 60 else { return }
                    lastChunkLog = now
                    log("RAG: \(job.label) 切片中 \(done)/\(total) 段"
                        + "（已用 \(Self.elapsedText(chunkStarted))）")
                }
            guard !chunks.isEmpty else {
                throw AgentError.parse("切片为空")
            }
            let chunkSeconds = Date().timeIntervalSince(chunkStarted)
            if isCancelled() || Task.isCancelled { throw AgentError.cancelled }

            // 异步向量化：切片正文先落库（FTS 立即可检索），embedding 计算转为
            // 后台任务——同步不必再等整篇切片向量化完成即可结束、软件立即可用。
            // 向量由 VectorBackfillService 按 pending 队列异步补齐；期间检索走
            // 「已回填向量 + 全部 FTS」混合，未回填切片仍可被关键词命中。
            let writeStarted = Date()
            _ = try store.addTextsOnly(chunks: chunks,
                                        enqueuePending: !config.isDecisionMode
                                            && !config.isWikiMode,
                                        ignoreRebuildReason: config.isStaticMode)
            let writeSeconds = Date().timeIntervalSince(writeStarted)
            let embedSeconds = 0.0
            if isCancelled() || Task.isCancelled { throw AgentError.cancelled }

            // 缓存 Markdown/规范化正文，供 rag_outline 与调试使用。
            let cacheStarted = Date()
            let mdPath = Self.cacheMarkdownPath(for: source,
                                                markdownDir: markdownDir,
                                                knowledgeBase: knowledgeBase)
            try AtomicFile.write(text, to: mdPath)

            let digestInfo = Self.buildDigest(parsed: parsed, docName: file.relativePath,
                                              markdown: text)
            try store.upsertDocument(docName: file.relativePath,
                                     digest: digestInfo.digest,
                                     chapters: digestInfo.chapters,
                                     mdPath: mdPath,
                                     contentHash: Self.contentHash(text),
                                     outlineSource: digestInfo.source,
                                     outlineQuality: digestInfo.quality)
            let nodeCount = OutlineResolver.outlineText(fromChaptersJSON: digestInfo.chapters)?
                .components(separatedBy: "\n").count ?? 0
            log("[outline] \(file.relativePath) source=\(digestInfo.source) "
                + "nodes=\(nodeCount) quality=\(String(format: "%.2f", digestInfo.quality)) "
                + "toc=\(parsed.tocEntries.count)")
            let cacheSeconds = Date().timeIntervalSince(cacheStarted)
            // 有页面解析/OCR 失败时仍保留已成功的内容，但标记为未完整完成：
            // 下次增量同步会重试，而不是因为 manifest 命中而永久跳过。
            let failedPages = parsed.metadata["failed_pages"].flatMap { Int($0) } ?? 0

            let entry = RAGManifestEntry(
                mtime: signature?.mtime ?? 0,
                size: signature?.size ?? 0,
                fingerprint: Self.sourceFingerprint(source, size: signature?.size),
                digest: Self.contentHash(text),
                docName: file.relativePath,
                mdPath: mdPath,
                ingestSignature: signatureHash,
                chunkCount: chunks.count,
                complete: failedPages == 0,
                simhash: simhashFP
            )
            if let simhashFP { simhashIndex.insert(key: source, fingerprintHex: simhashFP) }
            // 逐文件落盘：即使同步中途停止或进程退出，下次只重做未完成的文件。
            manifestStore.merge(updated: [source: entry], removed: [])

            outcome.processed = true
            outcome.chunks = chunks.count

            // 每个文件只输出启动和完成两条日志；完成行汇总各阶段耗时。
            let parsePart = parseBreakdown.isEmpty
                ? String(format: "%.1fs", parseSeconds)
                : String(format: "%.1fs", parseSeconds) + "（\(parseBreakdown)）"
            let pages = parsed.pageCount > 0 ? " / \(parsed.pageCount) 页" : ""
            let failedPart = failedPages > 0
                ? "，失败 \(failedPages) 页（下次同步将重试）" : ""
            log("RAG: ✓ \(job.label) 完成：\(text.count) 字符\(pages)，"
                + "\(chunks.count) 片\(failedPart)；"
                + "解析 \(parsePart)，切片 \(String(format: "%.1fs", chunkSeconds))"
                + "，embedding \(String(format: "%.1fs", embedSeconds))"
                + (embedding.map { "（子批 \($0.currentBatchSize)）" } ?? "（决策模式跳过）")
                + "，入库 \(String(format: "%.1fs", writeSeconds))"
                + "，缓存/摘要 \(String(format: "%.1fs", cacheSeconds))"
                + "，总 \(Self.elapsedText(fileStarted))"
                + "，内存 \(Int(ProcessMemory.footprintMB()))MB")
            return outcome
        } catch AgentError.cancelled {
            // 用户主动停止：不是解析失败，不能清掉该文件已有的索引。
            outcome.cancelled = true
            return outcome
        } catch {
            outcome.error = "\(file.relativePath): \(error.localizedDescription)"
            log("RAG: ✗ \(file.relativePath): \(error.localizedDescription)"
                + "（内存 \(Int(ProcessMemory.footprintMB()))MB）")
            // 文件已变更但处理失败：清掉旧索引，避免继续命中过期内容；
            // 同时移除 manifest 条目，让下次同步重试。
            if let old = manifestSnapshot[source] {
                _ = try? store?.deleteBySource(source)
                try? store?.deleteDocumentByMdPath(old.mdPath)
                try? store?.deleteDocument(docName: old.docName)
                try? FileManager.default.removeItem(atPath: old.mdPath)
            }
            manifestStore.merge(updated: [:], removed: [source])
            return outcome
        }
    }

    private static func parse(
        file: ScannedFile,
        parser: DocumentParser,
        options: ParserOptions,
        label: String,
        log: @escaping (String) -> Void
    ) async throws -> ParsedDocument {
        let url = URL(fileURLWithPath: file.path)
        // 解析器按页/章节回调进度；日志只在开始时、每分钟和结束时输出，
        // 避免逐页刷屏，又能判断长文档没有卡死。
        let parseStarted = Date()
        var lastLogAt = Date()
        var document = try await parser.parse(url: url, options: options) { event in
            switch event {
            case .page(let index, let total, let stage):
                let now = Date()
                guard now.timeIntervalSince(lastLogAt) >= 60 else { return }
                lastLogAt = now
                log("RAG: \(label) 解析中：第 \(index)/\(total) 页"
                    + " · \(Self.stageText(stage))"
                    + "（已用 \(Self.elapsedText(parseStarted))）")
            case .message(let message):
                // 解析器只保留关键消息（如首次加载 OCR 模型），直接输出。
                log("RAG: \(label) \(message)")
            }
        }
        document.source = file.path
        return document
    }

    // MARK: Digest

    /// 只统计正文文字：标题/目录行（`DocumentOutline.extract` 识别的行）整行不计，
    /// 其余行忽略空白后累加，含标点与数字。
    static func bodyCharacterCount(_ text: String, headingStarts: Set<Int>) -> Int {
        var count = 0
        var location = 0
        for raw in text.components(separatedBy: "\n") {
            let lineStart = location
            location += (raw as NSString).length + 1
            guard !headingStarts.contains(lineStart) else { continue }
            count += DocumentCleaner.effectiveCharacterCount(raw)
        }
        return count
    }

    /// 正文文字少于该值时整份丢弃（抽取失败遗留的书名/目录名/图片元数据）。
    static let minBodyCharacters = 100

    /// 入库与摘要共用 `OutlineResolver` 的择优结果，避免 `digest` 用解析器大纲、
    /// `chapters` 却用正则大纲的两套章节树。
    private static func buildDigest(parsed: ParsedDocument, docName: String,
                                    markdown: String) -> (digest: String, chapters: String,
                                                          source: String, quality: Double) {
        let resolved = OutlineResolver.resolve(
            markdown: markdown,
            parsedOutline: parsed.outline,
            docName: docName,
            preferParser: OutlineResolver.prefersParserOutline(for: docName),
            includeSections: false,
            tocEntries: parsed.tocEntries)
        return (resolved.digest, resolved.chaptersJSON, resolved.source, resolved.quality)
    }

    public func buildAndStoreDigest(docName: String, markdown: String,
                                    mdPath: String = "",
                                    tocEntries: [TOCEntry] = []) throws -> String {
        let resolved = OutlineResolver.resolve(
            markdown: markdown,
            parsedOutline: "",
            docName: docName,
            preferParser: OutlineResolver.prefersParserOutline(for: docName),
            includeSections: false,
            tocEntries: tocEntries)
        _ = try withStore { store in
            try store.upsertDocument(docName: docName, digest: resolved.digest,
                                     chapters: resolved.chaptersJSON,
                                     mdPath: mdPath,
                                     contentHash: Self.contentHash(markdown),
                                     outlineSource: resolved.source,
                                     outlineQuality: resolved.quality)
        }
        return resolved.digest
    }

    /// 重建时选目录条目：PDF 优先用缓存 Markdown 里残留的印刷目录页
    /// （旧版清洗把点线压成 `……` 但页码还在），补得回旧库缺失的章节；
    /// 其它格式沿用库里的 chapters（NCX/样式标题，本身带层级）。
    static func entriesForRebuild(chaptersJSON: String, markdown: String,
                                  docName: String) -> [TOCEntry] {
        if (docName as NSString).pathExtension.lowercased() == "pdf" {
            let recovered = TableOfContents.parseMerged(markdown)
            if !recovered.isEmpty { return recovered }
        }
        return OutlineResolver.tocEntries(fromChaptersJSON: chaptersJSON)
    }

    /// 只重建一份文档的大纲：复用已缓存的规范化 Markdown，重新跑目录页还原、
    /// 择优/去噪/去重逻辑，不动正文切片、不重跑 OCR、不失效摘要。
    /// 既修旧库的噪声目录，也能把「只识别出 2 条」的文档补全到真实印刷目录。
    /// - Returns: 找不到文档或缓存正文时返回 nil；否则返回重建摘要。
    public func rebuildDocumentOutline(docName: String) throws -> String? {
        // withStoreSafe 的泛型返回值本身是可选，需要把双层可选拍平。
        guard let record = (withStoreSafe({ store in
            store.getDocumentDigest(docName: docName)
        }) ?? nil) else { return nil }
        guard !record.mdPath.isEmpty,
              let markdown = try? String(contentsOfFile: record.mdPath,
                                         encoding: .utf8) else { return nil }
        let entries = Self.entriesForRebuild(chaptersJSON: record.chapters,
                                             markdown: markdown,
                                             docName: record.docName)
        let resolved = OutlineResolver.resolve(
            markdown: markdown,
            parsedOutline: OutlineResolver.outlineText(
                fromChaptersJSON: record.chapters) ?? "",
            docName: record.docName,
            preferParser: true,
            includeSections: false,
            tocEntries: entries)
        try withStore { store in
            try store.updateDocumentOutline(
                docID: record.docID, digest: resolved.digest,
                chapters: resolved.chaptersJSON,
                outlineSource: resolved.source, outlineQuality: resolved.quality)
        }
        let summary = "[outline] \(record.docName) source=\(resolved.source) "
            + "nodes=\(resolved.nodes.count) "
            + "quality=\(String(format: "%.2f", resolved.quality))"
        AgentLog.info("RAG: \(summary)")
        return summary
    }

    // MARK: 向量去重

    /// 扫描向量库并返回重复切片统计，不删除任何数据。
    public func previewVectorDedupe() throws -> VectorDedupPreview {
        // 极速检索模式无向量库，不能打开 index.sqlite 做向量检查
        // （否则维度占位值会被误判为配置变化而清 manifest）。
        if config.colbertReaderEnabled {
            AgentLog.info("[vector-dedupe] 极速检索模式无向量库，跳过去重扫描")
            return VectorDedupPreview(totalChunks: 0, duplicateChunks: 0, affectedSources: 0)
        }
        guard tryBeginIngest() else {
            throw AgentError.storage("另一个知识库任务正在进行，请稍后重试")
        }
        defer {
            releaseIngestFlag()
            closeIfPending()
        }
        let store = try ensureStore()
        let scan = try store.previewDuplicateTextChunks()
        return VectorDedupPreview(totalChunks: store.count,
                                  duplicateChunks: scan.duplicateRows,
                                  affectedSources: scan.removedBySource.count)
    }

    /// 手动清理向量库内重复的切片/向量，保留入库时间最早的一份。
    /// 同时更新 manifest：仍有剩余切片的来源刷新 chunkCount；被完全清空的
    /// 副本写 `duplicateOf` tombstone，避免下次同步重新解析。
    public func deduplicateVectors() throws -> VectorDedupStats {
        // 极速检索模式没有向量库：index.sqlite 只存元数据（dimension 等占位值），
        // 这里若调 ensureStore 会被误判为「维度变化」而清空 manifest、触发全量重建。
        // 直接返回空统计，绝不触碰向量库配置检查。
        if config.colbertReaderEnabled {
            AgentLog.info("[vector-dedupe] 极速检索模式无向量库，跳过向量去重")
            return VectorDedupStats()
        }
        guard tryBeginIngest() else {
            throw AgentError.storage("另一个知识库任务正在进行，请稍后重试")
        }
        defer {
            invalidateStatusCache()
            releaseIngestFlag()
            closeIfPending()
        }

        let store = try ensureStore()
        let dedupe = try store.deduplicateTextChunks()
        var stats = VectorDedupStats()
        stats.removedChunks = dedupe.removedRows
        stats.affectedSources = dedupe.removedBySource.count
        stats.remainingChunks = store.count
        guard !dedupe.removedBySource.isEmpty else { return stats }

        let manifest = manifestStore.load()
        guard !manifest.isEmpty else {
            AgentLog.info("[vector-dedupe] 移除 \(stats.removedChunks) 个重复切片（无 manifest 可更新）")
            return stats
        }

        let signatureHash = Self.contentHash(makeIngestSignature())
        var updates: [String: RAGManifestEntry] = [:]
        var removedEntries = Set<String>()

        for source in dedupe.removedBySource.keys.sorted() {
            guard var entry = manifest[source] else { continue }
            let remaining = store.chunkCount(source: source)
            if remaining == 0 {
                // 这里清理的是普通向量库的重复切片，与 colbert 库无关；
                // 不能传 colbertService()，否则会误删检索阅读模式的数据。
                Self.removeIndexedSource(source: source, entry: entry, store: store,
                                         colbertReader: nil,
                                         markdownDir: markdownDir,
                                         knowledgeBase: knowledgeBase)
                stats.emptiedSources += 1
                if let canonical = dedupe.canonicalBySource[source],
                   canonical != source,
                   manifest[canonical] != nil {
                    entry.duplicateOf = canonical
                    entry.chunkCount = 0
                    entry.complete = false
                    entry.ingestSignature = signatureHash
                    entry.mdPath = ""
                    // 按切片去重时整篇摘要可能不同，清空 digest 让副本跳过校验
                    // 依赖 canonical 的完整性，而不是整篇内容完全一致。
                    entry.digest = ""
                    updates[source] = entry
                } else {
                    removedEntries.insert(source)
                }
            } else {
                entry.chunkCount = remaining
                entry.ingestSignature = signatureHash
                updates[source] = entry
            }
        }

        manifestStore.merge(updated: updates, removed: removedEntries)
        // 手动去重是独立操作，结束后立即压实，外部读取 manifest.json 时
        // 能看到 tombstone（不必知道 journal 的存在）。
        manifestStore.compact()
        AgentLog.info("[vector-dedupe] 移除 \(stats.removedChunks) 个重复切片，"
            + "涉及 \(stats.affectedSources) 个来源，清空 \(stats.emptiedSources) 个副本来源")
        return stats
    }

    // MARK: 切片参数

    /// 实际生效的切片参数：唯一来源是设置面板的 `rag_chunk_size` /
    /// `rag_chunk_overlap`，再按 embedding 模型的输入窗口收口——超过窗口的
    /// 尾部会被模型自己的 `prefix(maxLength)` 静默截断，那才是真正的
    /// 「设了长切片、实际按短切片入库」，所以必须显式压到上限并记录。
    /// `clampedFrom` 非 nil 表示收口前用户设置的值。
    static func resolvedChunkingOptions(
        config: AgentConfig,
        embedding: EmbeddingProvider?
    ) -> (options: ChunkingOptions, clampedFrom: Int?) {
        var options = ChunkingOptions(config: config)
        let configured = options.chunkSizeTokens
        guard let provider = embedding as? EmbeddingTokenCounting else {
            return (options, nil)
        }
        let limit = max(16, provider.maxContentTokens)
        guard configured > limit else { return (options, nil) }
        options.chunkSizeTokens = limit
        // overlap 也计入模型输入预算，同步压到 5%。
        options.overlapTokens = min(options.overlapTokens, limit / 20)
        return (options, configured)
    }

    /// 当前生效的切片 token 预算（含 overlap）。检索呈现等下游环节必须用它，
    /// 不能再用与切片大小无关的固定字符数。
    var effectiveChunkSizeTokens: Int {
        Self.resolvedChunkingOptions(config: config, embedding: embedding)
            .options.chunkSizeTokens
    }

    /// 单条检索结果的字符上限：不得小于一个切片的实际长度，否则用户把切片
    /// 调大后，检索结果仍按固定的 1500 字符截短（切了长块却只看到前半段）。
    /// 按英文安全换算（1 token ≈ 4 字符）估算并留 64 字符余量：英文最坏
    /// 情况约 4 字符/token，中文按字切分时上限更宽松，不会截断。
    static func resultCharLimit(configured: Int, chunkTokens: Int) -> Int {
        let estimated = max(0, chunkTokens) * 4 + 64
        return max(200, max(configured, estimated))
    }

    /// 格式化输出的总字符上限：不得超过内核单次工具结果上限
    /// （`kernelMaxToolChars`）。否则 RAG 认为自己输出了 20000 字符，
    /// 内核拼接对话时又会静默截到 12000，用户看到的截断位置与提示不一致。
    /// `maxTotalChars` 为调用方显式指定的上限（测试/内部用途）。
    static func outputCharLimit(config: AgentConfig, maxTotalChars: Int? = nil) -> Int {
        if let maxTotalChars { return max(1_000, maxTotalChars) }
        let kernelCap = config.kernelMaxToolChars > 0 ? config.kernelMaxToolChars : 12_000
        return max(1_000, min(config.ragSearchMaxTotalChars, kernelCap))
    }

    // MARK: ANN 索引

    /// 手动/自动构建的目标：二值签名覆盖完整时建 bann，否则建主 ANN。
    public enum ANNIndexTarget: String, Sendable {
        case dense
        case binary
        /// 检索阅读模式的 ColBERT 向量索引（独立 colbert.db）。
        case colbert
    }

    /// 当前配置下应构建哪种 ANN：二值粗筛开启且签名覆盖完整 → binary。
    public func resolvedANNIndexTarget(timeout: Double? = nil) -> ANNIndexTarget {
        guard config.ragBinaryCoarseEnabled,
              effectiveVectorElementType != .bin,
              binarySignatureDimension > 0 else { return .dense }
        return (try? withStoreBounded(timeout: resolvedTimeout(timeout)) {
            annIndexTarget(for: $0)
        }) ?? .dense
    }

    private func annIndexTarget(for store: VectorStore) -> ANNIndexTarget {
        guard config.ragBinaryCoarseEnabled, store.elementType != .bin else { return .dense }
        let binary = store.binaryIndexStatus()
        return binary.isComplete && binary.dimension > 0 ? .binary : .dense
    }

    /// 当前生效的 ANN 检索参数；开关关闭时返回 nil（检索走精确路径）。
    var annQueryOptions: ANNQueryOptions? {
        guard config.ragANNEnabled else { return nil }
        return ANNQueryOptions(nprobe: max(1, config.ragANNProbe),
                               rescore: max(0, config.ragANNRescore))
    }

    /// ANN 索引状态。走带超时的只读入口：sqlite-vec 全表扫描在这类大库上
    /// 可能数分钟，状态查询超时就返回 nil，不阻塞界面。
    public func annIndexStatus(timeout: Double? = nil) -> ANNIndexStatus? {
        try? withStoreBounded(timeout: resolvedTimeout(timeout)) { $0.annIndexStatus() }
    }

    /// 二值 ANN 索引状态。与主 ANN 一样走带超时的只读入口。
    public func binaryANNIndexStatus(timeout: Double? = nil) -> ANNIndexStatus? {
        try? withStoreBounded(timeout: resolvedTimeout(timeout)) {
            $0.binaryANNIndexStatus()
        }
    }

    /// 二值粗筛状态。与 ANN 一样走带超时的只读入口。
    public func binaryIndexStatus(timeout: Double? = nil) -> BinaryIndexStatus? {
        try? withStoreBounded(timeout: resolvedTimeout(timeout)) { $0.binaryIndexStatus() }
    }

    /// 离线评测 ANN 召回质量：同一批查询分别走 ANN 与精确检索，
    /// 计算 recall@K / nDCG@K。不 hydrate 正文、不修改索引，
    /// 用于在真实知识库上验证 `ragANNProbe` / `ragANNRescore` 是否够用。
    public func evaluateANNQuality(queries: [[Float]], topK: Int = 20,
                                   nprobe: Int = 2,
                                   rescore: Int = 64) -> ANNQualityReport? {
        try? withStore { store in
            try store.evaluateANNQuality(queries: queries, topK: topK,
                                         nprobe: nprobe, rescore: rescore)
        }
    }

    /// 构建（或从断点续建）ANN 索引。与同步/清空串行，可被 `cancel()` 中断
    /// （已写完的块保留，下次接着建）。返回 nil 表示被拒绝或失败。
    ///
    /// 构建期间不持有 `searchLock`：只短暂持有 store 的写锁与 ingest 标志，
    /// 检索/状态查询可以并行执行。
    @discardableResult
    /// 构建 ANN 索引。`targets` 为空时按当前配置自动选一个；
    /// 传入多个（如 [.binary, .dense]）时依次构建全部，供「一个按钮更新所有索引」使用。
    public func buildANNIndex(progress: ((ANNBuildProgress) -> Void)? = nil,
                              log: ((String) -> Void)? = nil,
                              targets: [ANNIndexTarget] = []) -> ANNBuildResult? {
        let logFn: (String) -> Void = { message in
            if let log { log(message) } else { AgentLog.info(message) }
        }
        guard tryBeginIngest() else {
            logFn("RAG: 另一次同步/维护正在进行，已忽略本次 ANN 索引构建")
            return nil
        }
        defer {
            invalidateStatusCache()
            releaseIngestFlag()
            closeIfPending()
            annBuildLock.lock()
            annBuildActive = false
            annBuildProgress = nil
            annBuildLock.unlock()
        }
        cancelLock.lock(); cancelRequested = false; cancelLock.unlock()
        return performANNBuild(progress: progress, log: logFn, targets: targets)
    }

    /// 实际的构建流程。调用方必须已持有 ingest 标志。
    /// 不通过 `withStore` 取 `searchLock`，只依赖 store 自身的分块锁。
    @discardableResult
    private func performANNBuild(progress: ((ANNBuildProgress) -> Void)?,
                                 log logFn: @escaping (String) -> Void,
                                 targets: [ANNIndexTarget]) -> ANNBuildResult? {
        var lastLog = Date.distantPast
        let clusters = max(2, config.ragANNClusters)
        let clusterSize = max(1, config.ragANNClusterSize)
        do {
            let store = try ensureStore()
            // 未指定则按配置自动选一个（保持旧行为）；指定多个则依次全建。
            let resolved = targets.isEmpty ? [annIndexTarget(for: store)] : targets
            var combined: ANNBuildResult?
            for target in resolved {
                if Task.isCancelled || isCancelled { break }
                annBuildLock.lock(); annBuildTarget = target; annBuildLock.unlock()
                let progressHandler: (ANNBuildProgress) -> Void = { [weak self] update in
                    self?.recordANNBuildProgress(update)
                    progress?(update)
                    guard Date().timeIntervalSince(lastLog) >= 10,
                          update.stage == "blocks" else { return }
                    lastLog = Date()
                    logFn("RAG: \(update.message)")
                }
                let cancelled: () -> Bool = { [weak self] in
                    Task.isCancelled || (self?.isCancelled ?? true)
                }
                let result: ANNBuildResult
                switch target {
                case .binary:
                    result = try store.buildBinaryANNIndex(
                        clusters: clusters, clusterSize: clusterSize,
                        progress: progressHandler, isCancelled: cancelled)
                case .dense:
                    result = try store.buildANNIndex(
                        clusters: clusters, clusterSize: clusterSize,
                        progress: progressHandler, isCancelled: cancelled)
                case .colbert:
                    throw AgentError.storage("检索阅读模式请使用独立的向量索引构建")
                }
                logFn("RAG: \(result.summary)")
                // 合并多个 target 的结果：切片数取首个有效值，摘要拼接、取消状态聚合。
                if let existing = combined {
                    var merged = existing
                    merged.summary += "；" + result.summary
                    merged.cancelled = merged.cancelled || result.cancelled
                    combined = merged
                } else {
                    combined = result
                }
            }
            invalidateStatusCache()
            return combined
        } catch {
            logFn("RAG: ANN 索引构建失败：\(error.localizedDescription)")
            AgentLog.warning("RAG: ANN 索引构建失败: \(error.localizedDescription)")
            // 二值覆盖不完整是「签名缺口」而非索引算法失败：只把真实缺签名的
            // 行重新入队，已完整切片的向量绝不重算。正常路径上空闲补扫已经
            // 会审计签字覆盖；这里作为 ANN 显式构建失败时的兜底自愈。
            if error.localizedDescription.contains("二值签名覆盖不完整") {
                let enqueued = requestVectorBackfill()
                logFn("RAG: 已按真实二值行审计并补入 \(enqueued) 条缺签名切片"
                    + "（不重算已完整切片）")
            }
            return nil
        }
    }

    /// 删除 ANN 索引（回到精确检索）。与同步/清空串行，失败原样抛出。
    public func dropANNIndex() throws {
        guard tryBeginIngest() else {
            throw AgentError.storage("另一个知识库任务正在进行，请稍后重试")
        }
        defer {
            invalidateStatusCache()
            releaseIngestFlag()
            closeIfPending()
        }
        let store = try ensureStore()
        try store.dropANNIndex()
        try store.dropBinaryANNIndex()
        AgentLog.info("RAG: ANN 与二值 ANN 索引已删除，检索回退精确扫描")
    }

    // MARK: ANN 后台自动构建

    /// ANN 自动构建的实时状态（进度 / 是否在跑）。
    public struct ANNAutoBuildState: Sendable {
        public var isRunning: Bool = false
        public var progress: ANNBuildProgress?
        public init() {}
    }

    public var annAutoBuildState: ANNAutoBuildState {
        annBuildLock.lock(); defer { annBuildLock.unlock() }
        var state = ANNAutoBuildState()
        state.isRunning = annBuildScheduled || annBuildActive
        state.progress = annBuildProgress
        return state
    }

    /// 取消正在进行的（后台/手动）ANN 构建。已写完的块保留，下次可续建。
    public func cancelANNAutoBuild() {
        cancel()
        annBuildLock.lock()
        let task = annBuildTask
        annBuildLock.unlock()
        task?.cancel()
    }

    /// 等待当前后台 ANN 构建结束（测试 / 设置面板收尾用）。
    public func awaitANNAutoBuild() async {
        annBuildLock.lock()
        let task = annBuildTask
        annBuildLock.unlock()
        await task?.value
    }

    private func recordANNBuildProgress(_ update: ANNBuildProgress) {
        annBuildLock.lock()
        annBuildActive = true
        annBuildProgress = update
        annBuildLock.unlock()
    }

    /// 同步收尾后调度后台构建。真正的「是否值得建」判断放在后台任务里，
    /// 避免把状态查询重新塞回同步返回路径。
    private func scheduleANNAutoBuild(log logFn: @escaping (String) -> Void) {
        // 检索阅读模式不使用普通向量库/ANN 索引，改为续建 ColBERT 向量索引。
        if config.colbertReaderEnabled {
            scheduleColbertANNAutoBuild(log: logFn)
            return
        }
        guard config.ragANNAutoBuild,
              config.ragANNEnabled || config.ragBinaryCoarseEnabled else { return }
        annBuildLock.lock()
        guard annBuildTask == nil else {
            annBuildLock.unlock()
            return
        }
        annBuildScheduled = true
        annBuildGeneration &+= 1
        let generation = annBuildGeneration
        annBuildLock.unlock()

        let task = Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            self.runBackgroundANNAutoBuild(log: logFn)
            self.annBuildLock.lock()
            if self.annBuildGeneration == generation {
                self.annBuildScheduled = false
                self.annBuildTask = nil
                self.annBuildActive = false
                self.annBuildProgress = nil
            }
            self.annBuildLock.unlock()
        }
        annBuildLock.lock()
        // 任务可能已经完成并清掉了 scheduled：此时不再回填已结束的句柄。
        if annBuildScheduled, annBuildGeneration == generation {
            annBuildTask = task
        }
        annBuildLock.unlock()
    }

    /// 检索阅读模式的 ANN 自动续建：与普通索引共用同一个后台任务槽，
    /// 避免两套构建同时抢占模型/库连接。
    private func scheduleColbertANNAutoBuild(log logFn: @escaping (String) -> Void) {
        guard config.colbertUseANN else { return }
        annBuildLock.lock()
        guard annBuildTask == nil else {
            annBuildLock.unlock()
            return
        }
        annBuildScheduled = true
        annBuildTarget = .colbert
        annBuildActive = true
        annBuildGeneration &+= 1
        let generation = annBuildGeneration
        annBuildLock.unlock()

        let task = Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            do {
                let summary = try await self.buildColbertANN()
                logFn("RAG: ColBERT 向量索引构建完成：\(summary)")
            } catch is CancellationError {
                logFn("RAG: ColBERT 向量索引构建已取消（已写块保留，可续建）")
            } catch {
                logFn("RAG: ColBERT 向量索引构建失败：\(error.localizedDescription)")
            }
            self.annBuildLock.lock()
            if self.annBuildGeneration == generation {
                self.annBuildScheduled = false
                self.annBuildTask = nil
                self.annBuildActive = false
                self.annBuildProgress = nil
            }
            self.annBuildLock.unlock()
        }
        annBuildLock.lock()
        if annBuildScheduled, annBuildGeneration == generation {
            annBuildTask = task
        }
        annBuildLock.unlock()
    }

    /// 后台自动构建：先判断是否值得建，再短暂占用 ingest 标志执行。
    private func runBackgroundANNAutoBuild(log logFn: @escaping (String) -> Void) {
        guard config.ragANNAutoBuild,
              config.ragANNEnabled || config.ragBinaryCoarseEnabled else { return }
        let overview: (chunks: Int, target: ANNIndexTarget, status: ANNIndexStatus)?
        do {
            let store = try ensureStore()
            let target = annIndexTarget(for: store)
            let status = target == .binary
                ? store.binaryANNIndexStatus()
                : store.annIndexStatus()
            overview = (store.count, target, status)
        } catch {
            logFn("RAG: 自动构建 ANN 索引跳过：\(error.localizedDescription)")
            return
        }
        guard let overview, overview.chunks >= config.ragANNMinChunks else { return }

        let chunks = overview.chunks
        let target = overview.target
        let status = overview.status
        let clusters = max(2, config.ragANNClusters)
        let clusterSize = max(1, config.ragANNClusterSize)
        let blockRows = clusters * clusterSize
        let threshold = max(config.ragANNMinChunks / 2, blockRows / 4)
        let staleNeedsRebuild = status.indexedRows > 0
            && Double(status.staleRows)
                >= Double(status.indexedRows) * VectorStore.annStaleRebuildRatio
        let label = target == .binary ? "二值 ANN 索引" : "ANN 索引"
        if status.blocks == 0 {
            logFn("RAG: 自动构建\(label)（\(chunks) 切片，\(clusters) 簇 × \(clusterSize) 行/块）")
        } else if staleNeedsRebuild {
            logFn("RAG: 自动全量重建\(label)（陈旧 \(status.staleRows)/\(status.indexedRows) 切片）")
        } else if status.unindexedRows > 0 || status.tailRows >= threshold {
            logFn("RAG: 自动续建\(label)（尾块 \(status.tailRows) 切片）")
        } else {
            return
        }

        guard tryBeginIngest() else {
            logFn("RAG: 另一次同步/维护正在进行，跳过本次自动构建\(label)")
            return
        }
        defer {
            invalidateStatusCache()
            releaseIngestFlag()
            closeIfPending()
            onBackgroundStatusChanged?()
        }
        // 不在构建前清零 cancelRequested：用户「停止同步」的请求应能中断自动 ANN 构建。
        // performANNBuild 内部通过 self.isCancelled 在块边界检查取消。
        guard !isCancelled else {
            logFn("RAG: 已请求停止，跳过自动 ANN 构建\(label)")
            return
        }
        _ = performANNBuild(progress: nil, log: logFn, targets: [])
    }

    // MARK: Search

    /// 多来源子串一次最多定向检索的来源数；超过时回退全局召回 + 过滤。
    private static let maxSourceGroups = 8
    /// reranker 失败/超时降级时最多返回的条数：TopN 可能被调到 5+，
    /// 但降级路径没有重排分数支撑，不能把整个 RRF 候选池塞给会话。
    private static let rerankFallbackLimit = 3

    /// rerank 墙钟超时：触发后立刻回退 RRF，不让整个检索被模型拖住。
    private struct RerankTimeout: Error {}

    /// reranker 返回分数数量与候选数不符：不能静默跳过重排（旧行为会让
    /// TopN 直接沿用未过滤的 RRF 候选），必须与失败/超时走同一条降级路径。
    private struct RerankCountMismatch: Error {
        let got: Int
        let expected: Int
    }

    /// 给可取消的异步操作加墙钟超时；0 表示不限制。
    static func withTimeout<T: Sendable>(
        _ seconds: Double,
        _ operation: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        guard seconds > 0 else { return try await operation() }
        return try await withThrowingTaskGroup(of: T.self) { group in
            group.addTask { try await operation() }
            group.addTask {
                try await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
                throw RerankTimeout()
            }
            defer { group.cancelAll() }
            guard let result = try await group.next() else { throw RerankTimeout() }
            return result
        }
    }

    /// 跨来源融合：每个来源内部已经做过 RRF，这里按组内名次再做一次 RRF，
    /// 避免按来源顺序拼接导致后面的来源永远排最后。
    static func fuseSourceGroups(_ groups: [[SearchHit]], topK: Int,
                                 rrfK: Int = 60) -> [SearchHit] {
        guard topK > 0, !groups.isEmpty else { return [] }
        var scores: [Int64: Double] = [:]
        var hits: [Int64: SearchHit] = [:]
        let k = Double(max(1, rrfK))
        for group in groups {
            for (rank, hit) in group.enumerated() {
                scores[hit.rowID, default: 0] += 1.0 / (k + Double(rank + 1))
                if hits[hit.rowID] == nil { hits[hit.rowID] = hit }
            }
        }
        var output = hits.values.map { hit -> SearchHit in
            var copy = hit
            let score = scores[hit.rowID] ?? 0
            copy.rrfScore = score
            copy.score = score
            return copy
        }
        output.sort { ($0.rrfScore ?? 0) > ($1.rrfScore ?? 0) }
        return Array(output.prefix(topK))
    }

    /// 由 docID 生成跨进程稳定的 rowID（替代每进程随机化的 String.hashValue）。
    /// 取 SHA256 前 8 字节，转成非负 Int64。
    static func stableRowID(_ docID: String) -> Int64 {
        let digest = SHA256.hash(data: Data(docID.utf8))
        let value = digest.prefix(8).reduce(UInt64(0)) { ($0 << 8) | UInt64($1) }
        return Int64(value & 0x7fff_ffff_ffff_ffff)
    }

    /// 从 colbert docID（"<sourceKey>#NNNN"）解析文档内真实切片序号；
    /// 解析失败回退到调用方给的名次。
    static func colbertChunkIndex(_ docID: String, fallback: Int) -> Int {
        guard let hashIndex = docID.lastIndex(of: "#") else { return fallback }
        let suffix = docID[docID.index(after: hashIndex)...]
        return Int(suffix) ?? fallback
    }

    // MARK: - Shimmer sparse retrieval (opt-in)

    private func makeShimmerRetriever() throws -> ShimmerSparseRetriever {
        // 静态向量模式固定走 shimmer 稀疏路；分词始终使用模型自带 WordPiece。
        guard config.ragShimmerEnabled || config.isStaticMode else {
            throw AgentError.storage("shimmer 检索未启用（rag_shimmer_enabled=false）")
        }
        shimmerLock.lock()
        defer { shimmerLock.unlock() }
        if let shimmerRetriever { return shimmerRetriever }
        let retriever = try ShimmerSparseRetriever(config: config, indexPath: indexDBPath)
        shimmerRetriever = retriever
        return retriever
    }

    private func makeStaticVectorStore() throws -> StaticVectorStore {
        staticStoreLock.lock()
        defer { staticStoreLock.unlock() }
        if let staticVectorStore { return staticVectorStore }
        let store = try StaticVectorStore(dbPath: indexDBPath)
        staticVectorStore = store
        return store
    }

    private func makeBlinkEmbedding() throws -> BlinkStaticEmbedding {
        blinkLock.lock()
        defer { blinkLock.unlock() }
        if let blinkEmbedding { return blinkEmbedding }
        guard let dir = BlinkStaticEmbedding.modelDirectory() else {
            throw AgentError.storage("blink 静态向量模型未就绪")
        }
        let model = try BlinkStaticEmbedding(modelDirectory: dir)
        blinkEmbedding = model
        return model
    }

    /// blink 编码放到后台线程，避免 ONNX 同步前向阻塞协作线程。
    private func staticEncodeDocuments(_ texts: [String]) async throws -> [[Float]] {
        let model = try makeBlinkEmbedding()
        return try await Task.detached(priority: .userInitiated) {
            try model.encode(texts)
        }.value
    }

    private func staticEncodeQuery(_ text: String) async throws -> [Float] {
        try await staticEncodeDocuments([text]).first
            ?? Array(repeating: 0, count: StaticVectorStore.dimension)
    }

    /// Number of indexed shimmer document vectors for the current model.
    public func shimmerIndexedCount() throws -> Int {
        try makeShimmerRetriever().indexedCount()
    }

    /// Build/refresh the offline shimmer sparse index from the `chunks` table.
    /// Explicit call: ingestion does not silently pay this cost.
    @discardableResult
    public func rebuildShimmerIndex(
        progress: ((Int, Int) -> Bool)? = nil
    ) throws -> Int {
        try makeShimmerRetriever().rebuildIndex { done, total in
            progress?(done, total) == true
        }
    }

    /// Remove stored shimmer vectors for the current model.
    public func clearShimmerIndex() throws {
        try makeShimmerRetriever().clearIndex()
    }

    /// 静态模式后台增量补建稀疏索引：只为尚未建索引的切片编码并写入。
    private func ensureShimmerIndexForNewChunks() {
        guard let retriever = try? makeShimmerRetriever() else { return }
        // 分批补齐直到没有缺口：大库一次回填可能远超单批上限，只补一批会
        // 让低 rowid 的新切片长期缺失稀疏分，静态模式召回率被 silently 拉低。
        while !Task.isCancelled {
            guard let done = try? retriever.indexMissing(), done > 0 else { break }
        }
    }

    /// 入库收尾同步补齐 shimmer 稀疏索引：先清理被删除/去重切片的陈旧向量，
    /// 再循环补缺到无缺口。放在 ingest 返回前，保证静态模式同步返回即具备
    /// 完整的稀疏召回能力，而不必等后台 onDrained 再补建。
    /// ONNX 编码放到后台线程并在此 await，避免阻塞协作线程。
    private func syncShimmerIndexAfterIngest(
        logFn: @escaping (String) -> Void
    ) async {
        guard config.isStaticMode else { return }
        await Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            do {
                let retriever = try self.makeShimmerRetriever()
                let pruned = try retriever.pruneStale()
                var built = 0
                let started = Date()
                while !Task.isCancelled {
                    let done = try retriever.indexMissing()
                    guard done > 0 else { break }
                    built += done
                }
                if pruned > 0 || built > 0 {
                    logFn("RAG: shimmer 稀疏索引已同步就绪 — 新建 \(built) 条，"
                        + "清理 \(pruned) 条陈旧，耗时 \(Self.elapsedText(started))")
                }
            } catch {
                // 模型未就绪等异常不阻塞入库返回：稀疏路会暂时退化为纯稠密检索，
                // 后台 onDrained 仍会再尝试补建。
                logFn("RAG: shimmer 稀疏索引同步构建失败：\(error.localizedDescription)")
            }
        }.value
    }

    /// 静态向量模式：blink int8 稠密（60%）+ shimmer 稀疏（40%）加权 RRF 融合。
    private func staticHybridSearch(query: String, topK: Int,
                                    source: String?) async throws -> [SearchHit] {
        // 与向量模式一致：最终条数由工具 topK 与面板重排 TopN 取小。
        let n = max(1, min(topK, max(1, config.ragRerankTopN)))
        let dense = try await staticEncodeQuery(query)
        let denseCandidates = try makeStaticVectorStore().candidates(
            vector: dense, topK: max(n * 5, 50))
        let retriever = try makeShimmerRetriever()
        let sparseCandidates = try retriever.search(
            query: query, topK: max(n * 5, 50), sourceContains: source)
            .map { ($0.rowID, $0.score) }

        let k = Double(max(1, config.ragRRFK))
        let denseWeight = min(max(config.ragStaticDenseWeight, 0.1), 0.9)
        let sparseWeight = 1.0 - denseWeight
        var fusedScores: [Int64: Double] = [:]
        var denseScores: [Int64: Double] = [:]
        var sparseScores: [Int64: Double] = [:]
        for (rank, candidate) in denseCandidates.enumerated() {
            fusedScores[candidate.0, default: 0] += denseWeight / (k + Double(rank + 1))
            denseScores[candidate.0] = candidate.1
        }
        for (rank, candidate) in sparseCandidates.enumerated() {
            fusedScores[candidate.0, default: 0] += sparseWeight / (k + Double(rank + 1))
            sparseScores[candidate.0] = candidate.1
        }
        guard !fusedScores.isEmpty, let store = try? ensureStore() else { return [] }
        let ranked = fusedScores.sorted { $0.value > $1.value }
            .prefix(max(n * 2, 20))
        store.lock.lock()
        defer { store.lock.unlock() }
        let hits = try store.hydrate(candidates: ranked.map { ($0.key, $0.value) },
                                     sourceFilter: nil, sourceContains: source,
                                     limit: n)
        return hits.map { hit in
            var copy = hit
            copy.rrfScore = hit.score
            copy.vectorScore = denseScores[hit.rowID]
            copy.sparseScore = sparseScores[hit.rowID]
            return copy
        }
    }

    /// Offline evidence retrieval via shimmer. Returns hydrated chunks with
    /// `score` set to the sparse query/document dot product.
    public func shimmerSearch(query: String, topK: Int = 3,
                              sourceContains: String? = nil) throws -> [SearchHit] {
        try makeShimmerRetriever().search(query: query, topK: topK,
                                      sourceContains: sourceContains)
    }

    public func search(query: String, topK: Int = 3,
                       source: String? = nil,
                       timeout: Double? = nil) async throws -> [SearchHit] {
        // 静态向量模式同样由 searchWithCitations 统一组装上下文，这里映射回 SearchHit。
        if config.isStaticMode {
            let outcome = try await searchWithCitations(query: query, topK: topK,
                                                        source: source, timeout: timeout)
            return outcome.citations.prefix(topK).map { citation in
                SearchHit(rowID: Int64(citation.id) ?? Self.stableRowID(citation.id),
                          text: citation.text, source: citation.source,
                          chunkIndex: 0,
                          heading: citation.heading, score: citation.score)
            }
        }
        // 检索阅读模式：普通向量库/embedding 不参与，改走 ColBERT 多向量检索。
        // 供公开 API / benchmark / searchFormatted（MCP）使用，避免误报
        // 「embedding 模型不可用」。UI 与 RAGTool 另走 searchWithCitations。
        if config.colbertReaderEnabled {
            let outcome = try await searchWithCitations(query: query, topK: topK,
                                                        source: source, timeout: timeout)
            return outcome.citations.prefix(topK).map { citation in
                // docID 形如 "<sourceKey>#0000"，末尾是文档内真实切片序号；
                // rowID 用稳定的确定性哈希（非 String.hashValue——后者每进程随机化，
                // 且 abs(Int.min) 会溢出），保证跨进程一致、可用于定位/去重。
                let docID = citation.id
                let rowID = Self.stableRowID(docID)
                let chunkIndex = Self.colbertChunkIndex(docID, fallback: citation.rank - 1)
                return SearchHit(rowID: rowID, text: citation.text,
                                 source: citation.source, chunkIndex: chunkIndex,
                                 heading: citation.heading, score: citation.score)
            }
        }
        // wiki 模式：双轨检索（词条 + 原文切片 + 来源切片）命中后回读原文，
        // 映射为 SearchHit；citation.id 带 wiki|/chunk|/source| 轨道前缀。
        if config.isWikiMode {
            let outcome = try await searchWithCitations(query: query, topK: topK,
                                                        source: source, timeout: timeout)
            return outcome.citations.prefix(topK).map { citation in
                // id 即 wiki 词条的 file_path（相对路径），用确定性哈希当 rowID；
                // chunkIndex 固定 0——词条整页无切片概念。
                SearchHit(rowID: Self.stableRowID(citation.id), text: citation.text,
                          source: citation.source, chunkIndex: 0,
                          heading: citation.heading, score: citation.score)
            }
        }
        let limit = resolvedTimeout(timeout)
        // 端到端总预算：单段各有超时（embedding 20s、查询 5s、rerank 5s），
        // 但串起来最坏 ~150s，rag_query_timeout 根本约束不到。给整段一个
        // 墙钟上限；各段超时仍生效，总预算只防「多段依次慢慢超时」叠成长卡顿。
        let totalBudget = max(30, limit * 3)
        do {
            return try await Self.withTimeout(Double(totalBudget)) {
                try await self.searchBody(query: query, topK: topK,
                                          source: source, timeout: timeout)
            }
        } catch is RerankTimeout {
            throw AgentError.timeout("rag_tools(op=\"search\") 端到端超时（\(Int(totalBudget))s），"
                + "已放弃本次检索；可稍后重试或缩小 topK")
        }
    }

    private func searchBody(query: String, topK: Int, source: String?,
                            timeout: Double?) async throws -> [SearchHit] {
        guard let embedding else { throw AgentError.storage("embedding 模型不可用") }
        let searchStarted = Date()
        var embedSeconds = 0.0
        var retrievalSeconds = 0.0
        var rerankSeconds = 0.0
        var rerankStatus = "off"
        var rerankCandidates = 0
        var rerankKept = 0
        var finalCount = 0
        let ms: (Double) -> String = { String(format: "%.0fms", $0 * 1000) }
        defer {
            let timing = RAGSearchTiming.current
            timing?.set("query_embed", seconds: embedSeconds)
            timing?.set("retrieval", seconds: retrievalSeconds)
            timing?.set("rerank", seconds: rerankSeconds)
            AgentLog.info("[rag] search 阶段耗时: "
                + "query_embed=\(ms(embedSeconds)), "
                + "向量+FTS+RRF=\(ms(retrievalSeconds)), "
                + "rerank=\(ms(rerankSeconds))(\(rerankStatus)), "
                + "总计=\(ms(Date().timeIntervalSince(searchStarted)))；"
                + "候选=\(rerankCandidates), 返回=\(finalCount), "
                + "strategy=\(config.ragRetrievalStrategy.rawValue), "
                + "rerank=\(config.ragRerankEnabled && reranker != nil ? "on" : "off")")
        }
        let limit = resolvedTimeout(timeout)
        // topK 来自模型参数：硬性封顶，避免一次检索把 reranker 批量推到很高。
        let requested = max(1, min(topK, 20))
        // 先做耗时的 embedQuery，再取 store：避免 await 期间 close/reload
        // 把已经取到的连接关掉，导致在途检索报「数据库已关闭」。
        let queryVector: [Float]
        let binaryOptions: BinaryCoarseOptions?
        // embedding 单独给宽裕预算：正常 query 向量化远小于 1s，但主模型生成、
        // 后台摘要同抢 GPU 时可能被拖慢数秒；给足余量避免「慢」被误判成「超时」，
        // 同时保底防止 MLX 卡死导致静默挂起。
        let embedBudget = max(20, limit)
        let embedStarted = Date()
        if config.ragBinaryCoarseEnabled,
           effectiveVectorElementType != .bin,
           let signing = embedding as? EmbeddingBinarySigning,
           signing.binaryDimension > 0 {
            let signed = try await Self.withTimeout(embedBudget) {
                try await signing.embedQueryWithSignature(query)
            }
            queryVector = signed.vector
            binaryOptions = BinaryCoarseOptions(
                signature: signed.signature,
                candidateLimit: config.ragBinaryCoarseCandidates)
        } else {
            do {
                queryVector = try await Self.withTimeout(embedBudget) {
                    try await embedding.embedQuery(query)
                }
            } catch is RerankTimeout {
                throw AgentError.timeout("查询向量化超时（\(embedBudget)s），"
                    + "请稍后重试，或检查 embedding 模型是否因内存压力卡住")
            }
            binaryOptions = nil
        }
        embedSeconds = Date().timeIntervalSince(embedStarted)
        let rerankEnabled = config.ragRerankEnabled && reranker != nil
        // 开启重排序时，最终条数由设置里的 TopN 决定（候选池按它放大）；
        // 未开启时仍按调用方 top_k。两者都封顶 20。
        let resultCount = rerankEnabled
            ? max(1, min(config.ragRerankTopN, 20))
            : requested
        // 候选池 = max(调用方 top_k, TopN) × 面板里的倍数（默认 3）；
        // 倍数越大召回越稳，但送进 ONNX 的切片也越多，需要按机器延迟权衡。
        let candidateMultiplier = max(1, min(config.ragRerankCandidateMultiplier, 5))
        let candidateCount = max(requested, resultCount)
            * (rerankEnabled ? candidateMultiplier : 1)

        let retrievalStarted = Date()
        let fetched: [SearchHit]? = try withSnapshotStoreBounded(timeout: limit) {
            store, deadline in
            func run(sourceFilter: String? = nil,
                     sourceContains: String? = nil) throws -> [SearchHit] {
                try store.hybridSearch(
                    vector: queryVector, query: query, topK: candidateCount,
                    sourceFilter: sourceFilter, sourceContains: sourceContains,
                    rrfK: config.ragRRFK, vectorWeight: config.ragRRFVectorWeight,
                    overfetch: config.ragVectorOverfetch,
                    ftsOverfetch: config.ragFTSOverfetch,
                    binary: binaryOptions,
                    // ANN 索引就绪时向量通道走分块 IVF；不可用（未构建/
                    // 尾块超预算/维度不符）时内部自动回退精确路径。
                    ann: annQueryOptions,
                    deadline: deadline
                )
            }
            // source 是「来源子串」而不是 SQL 过滤条件：先解析成真实来源，
            // 再在该来源内部定向检索。直接全局召回后过滤，在大库上会因为
            // 候选池被其他来源占满而返回空。
            guard let needle = source?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !needle.isEmpty else {
                return try run()
            }
            // 来源名单优先取 manifest：千万级切片的库上
            // `SELECT DISTINCT source ... LIMIT` 实测 13.7 秒，会占住
            // searchLock；manifest 每次同步/去重后都会更新。
            // 只有旧库没有 manifest（或 manifest 为空）时才回退到索引扫描。
            let manifestSources = manifestStore.load()
                .filter { ($0.value.duplicateOf ?? "").isEmpty }
                .map(\.key)
            let knownSources = manifestSources.isEmpty ? store.listSources() : manifestSources
            let matches = knownSources.filter {
                $0.localizedCaseInsensitiveContains(needle)
            }
            switch matches.count {
            case 0:
                // 明确指定了来源却没有任何匹配：不能退化成全局检索，
                // 否则其他文件的内容会被误认为来自该来源。
                return []
            case 1:
                return try run(sourceFilter: matches[0])
            case 2...Self.maxSourceGroups:
                return Self.fuseSourceGroups(
                    try matches.map { try run(sourceFilter: $0) },
                    topK: candidateCount, rrfK: config.ragRRFK)
            default:
                // 子串过宽（命中太多来源）：保留全局召回 + 过滤，
                // 避免一次检索打开几十个来源。
                return try run(sourceContains: needle)
            }
        }
        retrievalSeconds = Date().timeIntervalSince(retrievalStarted)
        guard var hits = fetched else {
            AgentLog.info("RAG: 向量库为空，未检索")
            return []
        }
        rerankCandidates = hits.count

        // 正常返回 TopN；reranker 失败/超时降级时收紧到 3 条。
        var resultLimit = resultCount
        let rerankStarted = Date()
        if rerankEnabled, let reranker, !hits.isEmpty {
            // 先抽出纯文本：闭包要跨任务边界，避免捕获整个 SearchHit 数组。
            let documents = hits.map(\.text)
            rerankCandidates = documents.count
            do {
                let scores = try await Self.withTimeout(config.ragRerankTimeoutSeconds) {
                    try await reranker.rerank(query: query, documents: documents)
                }
                if scores.count == hits.count {
                    for index in hits.indices {
                        hits[index].score = scores[index]
                    }
                    // 重排序后丢弃阈值以下结果（默认 0.45，适配 jina ONNX 经
                    // sigmoid 后的分数分布；bge-mlx 方案可上调至 0.7）；全部
                    // 低于阈值时回退到原排序的候选，避免模型拿不到上下文。
                    let threshold = config.ragRerankThreshold
                    let filtered = hits.filter { $0.score >= threshold }
                        .sorted { $0.score > $1.score }
                    hits = filtered.isEmpty
                        ? Array(hits.sorted { $0.score > $1.score }.prefix(resultCount))
                        : filtered
                    rerankStatus = "ok"
                    rerankKept = hits.count
                } else {
                    throw RerankCountMismatch(got: scores.count, expected: hits.count)
                }
            } catch {
                // 失败或超时：明确按 RRF 分排序（hybridSearch 融合时已写入 rrfScore），
                // 保证降级结果与未开启重排序时的顺序一致。
                hits.sort { ($0.rrfScore ?? $0.score) > ($1.rrfScore ?? $1.score) }
                // 降级只用 RRF 分数，缺少 reranker 的相关性过滤；
                // 只给会话前 3 条，避免 TopN 调大后把上下文塞爆。
                resultLimit = min(resultLimit, Self.rerankFallbackLimit)
                if error is RerankTimeout {
                    rerankStatus = "timeout"
                    AgentLog.warning("RAG rerank 超时（\(config.ragRerankTimeoutSeconds)s），"
                        + "已回退 RRF 排序（最多 3 条）")
                } else if let mismatch = error as? RerankCountMismatch {
                    rerankStatus = "count-mismatch"
                    AgentLog.warning("RAG rerank 返回分数数量不符"
                        + "（\(mismatch.got)/\(mismatch.expected)），"
                        + "使用 RRF 排序（最多 3 条）")
                } else {
                    rerankStatus = "failed"
                    AgentLog.warning("RAG rerank 失败，使用 RRF 排序（最多 3 条）: "
                        + error.localizedDescription)
                }
            }
        } else {
            rerankStatus = hits.isEmpty ? "no-candidates" : "off"
        }
        rerankSeconds = Date().timeIntervalSince(rerankStarted)
        let output = Array(hits.prefix(resultLimit))
        finalCount = output.count
        rerankKept = output.count
        AgentLog.info("[rag][rerank] provider=\(reranker?.identifier ?? "none"), "
            + "候选=\(rerankCandidates), 保留=\(rerankKept), "
            + "耗时=\(ms(rerankSeconds)), 状态=\(rerankStatus)")
        return output
    }

    // MARK: 检索即展示（Retrieval-as-Presentation）/ 知识图谱检索

    /// 检索即展示入口：召回切片不再全量进模型上下文。
    ///
    /// - naive 策略：只有相关度最高的 1 条切片格式化进 `context`；
    /// - 图谱策略：实体/关系照常进 `context`，原文片段同样只留 1 条；
    /// - 全部召回切片（含 top-1）放进 `citations` 供 UI 气泡展示。
    public func searchWithCitations(query: String, topK: Int = 3,
                                    source: String? = nil,
                                    timeout: Double? = nil) async throws -> RAGRetrievalOutcome {
        // 绑定本次检索的耗时收集器：下游各阶段通过 @TaskLocal 写入，返回时统一
        // 打印一条「整体 + 各阶段」汇总，避免耗时信息散落在多行日志里。
        let timing = RAGSearchTiming()
        return try await RAGSearchTiming.$current.withValue(timing) {
            try await searchWithCitationsImpl(query: query, topK: topK,
                                              source: source, timeout: timeout, timing: timing)
        }
    }

    /// 决策判定模型路径：相对路径按 workspace 解析。
    private func resolvedDecisionModelPath() -> String {
        let p = config.decisionModelPath
        if p.hasPrefix("/") { return p }
        return (config.workspace as NSString).appendingPathComponent(p)
    }

    public func sharedDecisionScorer() throws -> any BinaryDecisionScoring {
        try ensureDecisionScorer()
    }

    private func ensureDecisionScorer() throws -> any BinaryDecisionScoring {
        decisionLock.lock(); defer { decisionLock.unlock() }
        if let scorer = decisionScorer { return scorer }
        let configuredPath = resolvedDecisionModelPath()
        let scorer: any BinaryDecisionScoring
        if config.decisionModelKind == "valen" {
            // 配置路径未指向 Valen 权重（仍是 Meteor 默认路径）时回退 Valen 默认目录。
            let valenDefault = ValenDecisionScorer.defaultModelDir
            let dir = FileManager.default.fileExists(
                atPath: (configuredPath as NSString)
                    .appendingPathComponent("decision_head.safetensors"))
                ? configuredPath : valenDefault
            scorer = ValenDecisionScorer(modelDir: dir)
        } else {
            scorer = MeteorDecisionScorer(
                modelDir: configuredPath,
                autoDownload: config.autoDownloadMissingModels,
                downloadRepo: MeteorDecisionScorer.defaultDownloadRepo,
                // 已持 decisionLock，必须读 storage 而非加锁 getter（NSLock 非递归，
                // 经 getter 会同锁自死锁——启动卡死根因，见 debug-app-startup-hang.md）。
                downloadStatusHandler: decisionModelDownloadHandlerStorage)
        }
        decisionScorer = scorer
        return scorer
    }

    /// 确保极速模式引擎已加载模型（非默认分区启动时不预加载，这里按需补加载）。
    public func ensureColbertLoaded() async {
        guard let colbert = colbertService() else { return }
        try? await colbert.preload()
    }

    /// 多库联合检索-极速模式粗筛。
    public func colbertCoarse(query: String, coarse: Int = 20, source: String? = nil) async
        -> [(docID: String, rrf: Double, content: String,
            source: String, title: String)] {
        guard let colbert = colbertService() else { return [] }
        await ensureColbertLoaded()
        return (try? colbert.coarseCandidates(query: query, coarse: coarse,
                                              rrfVectorWeight: config.ragRRFVectorWeight,
                                              source: source)) ?? []
    }

    /// 多库联合检索-极速模式按 doc_id 精排（返回与 ColBERTReaderHit 解耦的元组）。
    public func colbertRerank(query: String, docIDs: [String]) async
        -> [(docID: String, title: String, source: String, content: String, score: Double)] {
        guard let colbert = colbertService() else { return [] }
        await ensureColbertLoaded()
        let hits = (try? colbert.rerankByDocIDs(query: query, docIDs: docIDs,
                                                lengthNorm: config.colbertLengthNorm)) ?? []
        return hits.map { ($0.docID, $0.title, $0.source, $0.content, $0.score) }
    }

    /// 多库联合检索-向量模式粗筛：embed + hybridSearch，不做 reranker。
    /// 返回最多 topK 条候选（带 rrfScore/vectorScore/ftsScore），供跨库 RRF 融合。
    public func coarseSearch(query: String, topK: Int,
                             source: String? = nil) async throws -> [SearchHit] {
        guard let embedding else { throw AgentError.storage("embedding 模型不可用") }
        guard let store = try? ensureStore() else { return [] }
        let queryVector = try await embedding.embedQuery(query)
        let limit = max(1, min(topK, 20))
        return try store.hybridSearch(
            vector: queryVector, query: query, topK: limit,
            sourceFilter: nil, sourceContains: source,
            rrfK: config.ragRRFK, vectorWeight: config.ragRRFVectorWeight,
            overfetch: config.ragVectorOverfetch,
            ftsOverfetch: config.ragFTSOverfetch,
            binary: nil, ann: nil, deadline: nil)
    }

    /// 多库联合检索-向量模式精排：对融合后的候选做 reranker 打分 + 阈值过滤。
    /// reranker 共享无状态，可跨库一次性调用；失败降级按 rrfScore 排序。
    /// 返回原始索引，供调用方把结果映射回跨库候选（避免按 text 反查串台）。
    public func rerankHits(query: String, hits: [SearchHit], topK: Int) async
        -> [(originalIndex: Int, hit: SearchHit)] {
        guard !hits.isEmpty else { return [] }
        let resultCount = max(1, min(topK, 20))
        let indexed = hits.enumerated().map { (originalIndex: $0.offset, hit: $0.element) }
        guard config.ragRerankEnabled, let reranker else {
            return Array(indexed.sorted {
                ($0.hit.rrfScore ?? $0.hit.score) > ($1.hit.rrfScore ?? $1.hit.score)
            }.prefix(resultCount))
        }
        let documents = hits.map(\.text)
        do {
            let scores = try await Self.withTimeout(config.ragRerankTimeoutSeconds) {
                try await reranker.rerank(query: query, documents: documents)
            }
            guard scores.count == hits.count else {
                throw AgentError.storage("rerank 数量不符")
            }
            var scored = indexed
            for i in scored.indices { scored[i].hit.score = scores[scored[i].originalIndex] }
            let threshold = config.ragRerankThreshold
            let filtered = scored.filter { $0.hit.score >= threshold }
                .sorted { $0.hit.score > $1.hit.score }
            return Array((filtered.isEmpty
                ? scored.sorted { $0.hit.score > $1.hit.score } : filtered).prefix(resultCount))
        } catch {
            return Array(indexed.sorted {
                ($0.hit.rrfScore ?? $0.hit.score) > ($1.hit.rrfScore ?? $1.hit.score)
            }.prefix(min(resultCount, Self.rerankFallbackLimit)))
        }
    }

    /// 轻量「该库是否与问句相关」探查（不加载模型）：
    /// 极速模式查 colbert.db 的 document_fts，向量/决策模式查 index.sqlite 的 chunks_fts。
    /// 返回命中数（上限 cap）。供多库联合检索前跳过零命中的无关库。
    public func probeRelevance(query: String, cap: Int = 8) -> Int {
        if config.colbertReaderEnabled {
            return colbertService()?.ftsHitCount(query: query, cap: cap) ?? 0
        }
        guard let store = try? ensureMetadataStore() else { return 0 }
        return (try? store.searchFTS(query: query, topK: cap).count) ?? 0
    }

    /// 决策判定模式的 BM25 粗筛（供多分区联合检索复用）：只走 FTS。
    public func decisionCoarseFTS(query: String, topK: Int,
                                  source: String? = nil) throws -> [SearchHit] {
        guard let store = try? ensureMetadataStore() else { return [] }
        return try store.searchFTS(query: query, topK: max(1, topK), sourceContains: source)
    }

    /// 决策判定模式检索：BM25 粗筛 → 核心句 → 模型判定 → TopN。
    private func decisionSearch(query: String, topK: Int, source: String?,
                                timeout: Double?) async throws -> RAGRetrievalOutcome {
        let started = Date()
        // 决策模式只用 FTS 粗筛，不依赖 embedding：用「仅元数据」连接打开 index.sqlite，
        // 避免未下载 embedding 模型时决策检索整体不可用。
        guard let store = try? ensureMetadataStore() else {
            throw AgentError.storage("向量库不可用，无法执行决策判定检索")
        }
        // 1) BM25 粗筛前 N 个原文切片（只走 FTS，不依赖 embedding）。
        // 传 source 定向过滤：与向量模式一致，MCP/工具限定来源时不能搜全库。
        let coarse = try store.searchFTS(query: query,
                                         topK: max(1, config.decisionCoarseCandidates),
                                         sourceContains: source)
        guard !coarse.isEmpty else {
            return RAGRetrievalOutcome(context: "（知识库中未找到相关内容）", citations: [])
        }
        // 2) 模型判定（核心句代表切片）。
        let scorer = try ensureDecisionScorer()
        let passages = coarse.map(\.text)
        var lastProgress = 0
        // 端到端墙钟预算：与其它检索模式一致，避免模型前向卡死拖垮对话。
        let effectiveTimeout = resolvedTimeout(timeout)
        let budget = effectiveTimeout == 0 ? Double.greatestFiniteMagnitude
            : max(30, effectiveTimeout * 3)
        let scores = try await Self.withTimeout(budget) {
            try await scorer.score(
                query: query, passages: passages,
                coreSentenceCount: self.config.decisionCoreSentenceCount,
                useCoreSentences: self.config.decisionUseCoreSentences,
                progress: { done, total in
                    // 每 10 片或完成时打一条进度，避免刷屏。
                    if done - lastProgress >= 10 || done == total {
                        lastProgress = done
                        AgentLog.info("[rag] 决策判定进度 \(done)/\(total)")
                    }
                })
        }
        DecisionScoreLog.ranked(
            label: "rag_decision",
            names: coarse.map { ($0.source as NSString).lastPathComponent },
            scores: scores, question: query,
            extra: "topN=\(max(1, max(topK, config.decisionTopN))) 无及格线(按分数排序)")
        // 3) 按判定分排序，取 TopN（top_k 与配置 decisionTopN 取较大者，保证工具契约）。
        // 同分按 BM25 原始名次稳定排序，避免并列时结果抖动。
        let n = max(1, max(topK, config.decisionTopN))
        // BM25 粗筛返回顺序即初始名次，作为同分时的稳定 tie-break。
        struct DecisionPair { let hit: SearchHit; let score: Double; let bm25Rank: Int }
        let pairs: [DecisionPair] = zip(coarse.enumerated(), scores).map { enumerated, score in
            DecisionPair(hit: enumerated.element, score: score, bm25Rank: enumerated.offset)
        }
        let ranked = pairs.sorted { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.bm25Rank < b.bm25Rank
        }
        .prefix(n)
        let citations = ranked.enumerated().map { index, item in
            RAGCitation(id: String(item.hit.rowID), rank: index + 1,
                        source: (item.hit.source as NSString).lastPathComponent,
                        heading: item.hit.heading, text: item.hit.text,
                        score: item.score, isPrimary: index == 0)
        }
        let timing = RAGSearchTiming.current
        timing?.set("decision_bm25", seconds: 0.01)
        timing?.set("decision_score", seconds: Date().timeIntervalSince(started))
        AgentLog.info("[rag] 决策判定检索 \(Int(Date().timeIntervalSince(started) * 1000))ms "
            + "粗筛=\(coarse.count) 返回=\(citations.count)")
        let hits = ranked.map { item -> SearchHit in
            var h = item.hit
            h.score = item.score
            return h
        }
        // decision 的召回本身就是按判定分过滤后的结果，有命中即材料就位。
        return RAGRetrievalOutcome(context: Self.formatPrimaryContext(hits: hits),
                                   citations: citations,
                                   maxScore: citations.map(\.score).max() ?? 0,
                                   relevanceConfirmed: !citations.isEmpty)
    }

    private func searchWithCitationsImpl(query: String, topK: Int,
                                         source: String?, timeout: Double?,
                                         timing: RAGSearchTiming) async throws -> RAGRetrievalOutcome {
        // 入口总账：覆盖「召回 + condense + 上下文组装」全程。下游 [rag] search /
        // [kg] retriever / [colbert] 各打点只覆盖召回段，这里补齐端到端墙钟。
        let totalStarted = Date()
        var branch = "naive"
        var citationCount = 0
        let ms: (Double) -> String = { String(format: "%.0fms", $0 * 1000) }
        defer {
            // 每次检索返回时统一打一条：整体耗时 + 收集到的各阶段耗时。
            let stages = timing.snapshot().map { "\($0.key)=\(ms($0.seconds))" }
                .joined(separator: ", ")
            AgentLog.info("[rag] 检索汇总 总计=\(ms(Date().timeIntervalSince(totalStarted)))"
                + "；阶段: \(stages.isEmpty ? "无" : stages)"
                + "；branch=\(branch), citations=\(citationCount), "
                + "strategy=\(config.ragRetrievalStrategy.rawValue)")
        }
        // wiki 模式：知识 Wiki 词条索引检索（FTS5 BM25 加权 + 原文回读）。
        if config.isWikiMode {
            branch = "wiki"
            let outcome = try await wikiSearch(query: query, topK: topK, source: source)
            citationCount = outcome.citations.count
            return outcome
        }
        // 决策判定模式：BM25 粗筛 + 字符级核心句 + 决策模型判定 TopN。
        if config.isDecisionMode {
            branch = "decision"
            let outcome = try await decisionSearch(query: query, topK: topK,
                                                   source: source, timeout: timeout)
            let merged = await mergedWithKnowledgeGraph(outcome, query: query, source: source)
            citationCount = merged.citations.count
            return merged
        }
        // 静态向量检索模式：blink int8 稠密 + shimmer 稀疏加权 RRF，
        // top-1 原文直入上下文，其余合并后做一次核心句压缩。
        if config.isStaticMode {
            branch = "static"
            let hits = try await staticHybridSearch(query: query, topK: topK, source: source)
            guard !hits.isEmpty else {
                return RAGRetrievalOutcome(context: "（知识库中未找到相关内容）", citations: [])
            }
            let citations = hits.enumerated().map { index, hit in
                RAGCitation(id: String(hit.rowID), rank: index + 1,
                            source: (hit.source as NSString).lastPathComponent,
                            heading: hit.heading, text: hit.text,
                            score: hit.score, isPrimary: index == 0)
            }
            let outcome = RAGRetrievalOutcome(
                context: try compressedRAGContext(citations, query: query,
                                                  isCancelled: { Task.isCancelled }),
                citations: citations,
                maxScore: hits.map(\.score).max() ?? 0,
                relevanceConfirmed: !citations.isEmpty)
            citationCount = citations.count
            return await mergedWithKnowledgeGraph(outcome, query: query, source: source)
        }
        // 检索阅读模式：旁路接管检索召回 + 精排，改用 ColBERT 大分片多向量检索。
        // top-1 分片进上下文供 LLM 总结（由 ColBERTReaderService 格式化），
        // 其余召回切片作为引用气泡附在回复后。
        if let colbert = colbertService() {
            branch = "colbert"
            // 端到端墙钟预算：与普通检索同风格。防极端情况（如库锁升级、
            // 磁盘抖动）下 rag_search 无限挂起拖死对话。显式 timeout 优先，
            // 且遵守「0 = 关闭超时」契约（用极大预算替代，而非强制 30 秒）。
            let effectiveTimeout = resolvedTimeout(timeout)
            let budget = effectiveTimeout == 0 ? Double.greatestFiniteMagnitude
                : max(30, effectiveTimeout * 3)
            do {
                let outcome = try await Self.withTimeout(budget) {
                    try await colbert.search(query: query, source: source, topK: topK)
                }
                if outcome.citations.isEmpty {
                    // 本库无命中仍给图谱一次机会（实体/关系可能来自其它分区）。
                    let kgOnly = await mergedWithKnowledgeGraph(
                        RAGRetrievalOutcome(context: "（知识库中未找到相关内容）", citations: []),
                        query: query, source: source)
                    return kgOnly
                }
                // 极速检索与默认检索一致：不再做判定模型二元过滤，避免把召回的
                // 全部切片判成不相关。top-1 原文直入，其余合并后做一次核心句压缩。
                let assembled = RAGRetrievalOutcome(
                    context: try compressedRAGContext(outcome.citations, query: query,
                                                      isCancelled: { Task.isCancelled }),
                    citations: outcome.citations,
                    maxScore: outcome.citations.map(\.score).max() ?? 0,
                    // 极速模式完成度只认「确认」；二元过滤移除后，有精排命中
                    // 即视为材料已就位（与决策模式 BM25 命中口径一致）。
                    relevanceConfirmed: !outcome.citations.isEmpty)
                let merged = await mergedWithKnowledgeGraph(assembled, query: query, source: source)
                citationCount = merged.citations.count
                return merged
            } catch is RerankTimeout {
                AgentLog.error("[colbert] 检索阅读检索超时（\(Int(budget))s）")
                throw AgentError.timeout(
                    "检索阅读检索超时（\(Int(budget))s），已放弃本次检索；可稍后重试")
            } catch {
                AgentLog.error("[colbert] 检索阅读检索失败：\(error.localizedDescription)")
                throw error
            }
        }
        // 图谱策略：非 naive 且图谱已就绪时走知识图谱检索，否则回退原始实现。
        if config.ragRetrievalStrategy.usesKnowledgeGraph {
            if let outcome = try await knowledgeGraphSearchWithCitations(query: query,
                                                                         source: source) {
                branch = "kg"
                citationCount = outcome.citations.count
                let condensed = await condenseIfNeeded(outcome.context)
                return RAGRetrievalOutcome(context: condensed, citations: outcome.citations)
            }
        }
        let hits = try await search(query: query, topK: topK, source: source)
        guard !hits.isEmpty else {
            return RAGRetrievalOutcome(context: "（知识库中未找到相关内容）", citations: [])
        }
        // 不再做判定模型二元过滤：top-1 原文直入，其余合并后做一次核心句压缩。
        let citations = hits.enumerated().map { index, hit in
            RAGCitation(id: String(hit.rowID), rank: index + 1,
                        source: (hit.source as NSString).lastPathComponent,
                        heading: hit.heading, text: hit.text,
                        score: hit.score, isPrimary: index == 0)
        }
        let assembled = RAGRetrievalOutcome(
            context: try compressedRAGContext(citations, query: query,
                                              isCancelled: { Task.isCancelled }),
            citations: citations,
            maxScore: hits.map(\.score).max() ?? 0,
            // 二元过滤移除后，有召回命中即视为材料已就位（与极速模式同口径）。
            relevanceConfirmed: true)
        citationCount = assembled.citations.count
        return assembled
    }

    /// 目录/章节清单类问句：这类问题要的是「有哪些章」，不是语义内容。
    static func isOutlineQuery(_ query: String) -> Bool {
        let markers = ["目录", "章节", "有哪些章", "都有什么章", "全部章节",
                       "章节列表", "全书结构", "书的结构", "分几章", "多少章",
                       "章节目录", "各章", "树的目录", "outline"]
        return markers.contains { query.contains($0) }
    }

    /// 切片是否呈目录特征：含「第X章 / Chapter N」且带页码数字。
    /// 用轻量字符扫描，避免为一次判定引入正则编译开销。
    static func looksLikeOutlineText(_ text: String) -> Bool {
        let sample = String(text.prefix(1_200))
        let hasChapter = sample.contains("章") || sample.lowercased().contains("chapter")
        guard hasChapter else { return false }
        // 目录行常见「…… 208」「... 」「 12 」形式的页码结尾
        let hasPageNumbers = sample.contains("…") || sample.contains("..")
            || sample.contains(" 1 ") || sample.contains(" 2 ") || sample.contains(" 3 ")
        return hasPageNumbers
    }

    /// 遗留的「问句二元相关过滤 + 压缩上下文」实现，默认/极速检索主链路已不再
    /// 调用（改用 `compressedRAGContext`：top-1 原文 + 其余核心句），保留给
    /// 目录类查询回归测试使用。
    ///
    /// 1. 用决策模型对每条切片做二元相关性判定（输入是 query-aware top5 句）；
    /// 2. 判定不相关的切片不采纳，也不占用上下文；
    /// 3. 采纳切片按「问句相关 top5 句 + 核心代表句」去重压缩后提供给模型。
    ///
    /// 判定模型不可用/失败时 fail-open：保留全部切片，但仍做压缩，
    /// 避免一次模型缺失让检索完全不可用。任务取消会向上抛出，不被 fail-open 吞掉。
    func relevanceFilteredOutcome(query: String, citations: [RAGCitation],
                                  maxScore: Double, timeout: Double?,
                                  timing: RAGSearchTiming? = nil) async throws
        -> RAGRetrievalOutcome {
        let started = Date()
        defer { timing?.set("relevance", seconds: Date().timeIntervalSince(started)) }
        guard !citations.isEmpty else {
            return RAGRetrievalOutcome(context: "（知识库中未找到相关内容）",
                                       citations: [], maxScore: 0)
        }

        // 目录/章节清单类查询：候选多为「第X章……页码」列表，没有可判定的
        // 语义句——0.8B 判定模型会把它们全判为不相关，核心句提取也提不出内容，
        // 导致明明召回到了目录切片却被判「未找到」。这类查询直接走原文通道：
        // 跳过二元判定与核心句压缩，把目录原文交给模型。
        if Self.isOutlineQuery(query), citations.contains(where: { Self.looksLikeOutlineText($0.text) }) {
            let outlineCitations = citations.filter { Self.looksLikeOutlineText($0.text) }
            let blocks = outlineCitations.prefix(8).enumerated().map { index, citation in
                "### [\(index + 1)] 来源: \(citation.source) (相关度: "
                    + String(format: "%.4f", citation.score) + ")\n"
                    + String(citation.text.prefix(1_500))
            }
            AgentLog.info("[rag] 目录类查询：跳过相关度判定，返回 \(outlineCitations.count) 条目录切片原文")
            return RAGRetrievalOutcome(
                context: "已召回目录/章节结构切片（原文，供列目录与后续按章节检索）：\n\n"
                    + blocks.joined(separator: "\n\n"),
                citations: Array(outlineCitations.prefix(8)),
                maxScore: maxScore, relevanceConfirmed: true)
        }

        var scores: [Double] = []
        var judgeError: Error?
        // 本地无决策模型时直接 fail-open，不在默认检索里触发下载/加载：
        // 否则第一次 rag_search 可能被几百 MB 的模型下载拖住。
        if let scorer = try? ensureDecisionScorer(), scorer.isModelAvailable {
            // 与决策模式一致的墙钟预算：判定模型卡死时 fail-open，
            // 不能让默认检索被一次模型前向拖住整个对话。
            let effectiveTimeout = resolvedTimeout(timeout)
            let budget = effectiveTimeout == 0 ? Double.greatestFiniteMagnitude
                : max(30, effectiveTimeout * 3)
            do {
                scores = try await Self.withTimeout(budget) {
                    try await scorer.score(
                        query: query, passages: citations.map(\.text),
                        coreSentenceCount: 5, useCoreSentences: true, progress: nil)
                }
            } catch {
                // 用户取消时不要降级成「全部保留」继续组装上下文。
                if Task.isCancelled { throw CancellationError() }
                judgeError = error
            }
        }
        // 判定模型在取消时可能返回部分分数而不抛错（逐批 break），
        // 这种情况同样不能当成可用判定继续组装上下文。
        if Task.isCancelled { throw CancellationError() }
        let judged = scores.count == citations.count
        if !judged {
            AgentLog.warning("RAG 相关度判定不可用，保留全部切片: "
                + (judgeError?.localizedDescription ?? "决策模型未加载"))
        }

        // 二元判定：>= 0.4 即「相关」（0.8B 判定模型对解释型问句偏保守，
        // 0.5 容易把能拼出答案的切片全判不相关；先降到 0.4 观察）。
        let relevanceThreshold = 0.4
        let scoreList = scores.map { String(format: "%.3f", $0) }.joined(separator: ", ")
        let kept = citations.enumerated().compactMap { offset, citation -> RAGCitation? in
            if judged && scores[offset] < relevanceThreshold { return nil }
            return citation
        }
        guard !kept.isEmpty else {
            AgentLog.info("[rag] 相关度过滤：\(citations.count) 条全部不相关"
                + "（阈值 \(relevanceThreshold)，判定分数=[\(scoreList)]），返回未找到")
            // 关键：maxScore 是「过滤前」的向量/重排分数，全部被判不相关时必须
            // 归零。否则内核 Loop 读到 maxScore > 0.5 会置 ragHighConfidence，
            // 认为「检索已找到材料」而放行收尾——模型拿着"未找到"的空结果
            // 却被告知材料已足够，只能反复换词搜索直到轮次耗尽。
            return RAGRetrievalOutcome(context: "（知识库中未找到与问句相关的内容）",
                                       citations: [], maxScore: 0)
        }

        let adopted = kept.enumerated().map { index, citation -> RAGCitation in
            var copy = citation
            copy.rank = index + 1
            copy.isPrimary = index == 0
            return copy
        }
        let blocks = adopted.enumerated().map { index, citation -> String in
            let heading = citation.heading.isEmpty ? "" : "\n章节: \(citation.heading)"
            let relevant = CharacterNgramBM25.coreSentences(
                query: query, text: citation.text, count: 5)
            // 极速检索切片可达 8000 字：按句窗扫描全文（不截断头部），
            // 尾部信息同样参与核心句提取，同时避免整段 TextRank 的 O(n²) 开销。
            // 此处无取消语义（isCancelled 为 nil 不会抛错）。
            let core = (try? CoreOpinionExtractor.extractScanningAll(citation.text, topN: 5)) ?? []
            var seen = Set<String>()
            let merged = (relevant + core).filter { seen.insert($0).inserted }
            let body = merged.map { "- \($0)" }.joined(separator: "\n")
            // 用 `### [` 前缀：内核 trimRagHistory / condenseIfNeeded 按该标记
            // 分段，逐片压缩时不会把问句相关句换成通用核心句。
            return "### [\(index + 1)] 来源: \(citation.source) (相关度: "
                + String(format: "%.4f", citation.score) + ")\(heading)\n\(body)"
        }
        let header = judged
            ? "本次共召回 \(citations.count) 条切片，其中 \(kept.count) 条判定与问句相关；"
                + "每条只保留「问句相关句 + 核心代表句」，不相关切片已过滤："
            : "本次共召回 \(citations.count) 条切片，相关度判定暂不可用，已保留全部切片；"
                + "每条只保留「问句相关句 + 核心代表句」："
        return RAGRetrievalOutcome(
            context: header + "\n\n" + blocks.joined(separator: "\n\n"),
            citations: adopted, maxScore: maxScore,
            // judged && kept 非空：判定确实执行且至少一条相关，供极速检索
            // 作为「已找到匹配材料」的依据；fail-open 不算确认。
            relevanceConfirmed: judged)
    }

    /// 单条 top-1 切片的上下文格式：告诉模型其余切片去了哪里、不够时怎么办。
    static func formatPrimaryContext(hits: [SearchHit]) -> String {
        let hit = hits[0]
        let name = (hit.source as NSString).lastPathComponent
        let heading = hit.heading.isEmpty ? "" : "\n章节: \(hit.heading)"
        // RRF 分数（≈1/61）与 rerank/余弦不可比，展示时标明口径。
        let isRRF = hit.rrfScore != nil && abs((hit.rrfScore ?? 0) - hit.score) < 1e-9
        let scoreLabel = isRRF ? "RRF" : "相关度"
        let header = hits.count == 1
            ? "本次召回 1 条相关切片，已全部进入上下文："
            : "本次共召回 \(hits.count) 条相关切片。按检索即展示架构，只有相关度最高的"
                + " 1 条进入上下文，其余 \(hits.count - 1) 条已直接作为引用气泡展示给用户"
                + "（用户可自行点开查看，模型无需也无法转述）："
        let body = "### 来源: \(name) (\(scoreLabel): "
            + String(format: "%.4f", hit.score) + ")\(heading)\n\(hit.text)"
        return header + "\n" + body
    }

    /// 图谱策略的检索即展示：返回上下文文本与全部原文切片候选。nil 表示回退 naive。
    private func knowledgeGraphSearchWithCitations(query: String,
                                                   source: String?)
        async throws -> (context: String, citations: [RAGCitation])? {
        guard let (context, chunks) = try await knowledgeGraphSearch(query: query, source: source,
                                                                     chunksInContext: true) else {
            return nil
        }
        let citations = chunks.enumerated().map { index, passage in
            RAGCitation(id: passage.sourceChunkIDs.first ?? "kg:\(index + 1)",
                        rank: index + 1,
                        source: passage.label,
                        text: passage.text, score: passage.score,
                        isPrimary: index == 0)
        }
        return (context, citations)
    }

    /// 知识图谱检索 + 统一 reranker 精排 + 格式化。返回 nil 表示回退原始实现。
    /// `chunks` 是按最终分数排序的全部原文切片候选（chunksInContext 时 [0] 已进上下文）。
    /// `chunksInContext=false` 供无 UI 的消费方（MCP）沿用旧全量切片进上下文行为。
    private func knowledgeGraphSearch(query: String,
                                      source: String?,
                                      chunksInContext: Bool) async throws
        -> (context: String, chunks: [KGPassage])? {
        guard config.ragRetrievalStrategy.usesKnowledgeGraph else { return nil }
        guard let embedding else { return nil }
        let totalStarted = Date()
        var prepareSeconds = 0.0
        var retrieveSeconds = 0.0
        var outcomeCount = 0
        let ms: (Double) -> String = { String(format: "%.0fms", $0 * 1000) }
        defer {
            let timing = RAGSearchTiming.current
            timing?.set("kg_准备", seconds: prepareSeconds)
            timing?.set("kg_召回+精排格式化", seconds: retrieveSeconds)
            AgentLog.info("[kg] knowledgeGraphSearch 总计=\(ms(Date().timeIntervalSince(totalStarted)))"
                + "；准备=\(ms(prepareSeconds)), strategy=\(config.ragRetrievalStrategy.rawValue), "
                + "原文候选=\(outcomeCount)")
        }
        let (kgStore, kgGraph) = try ensureKnowledgeGraph()
        // 构建中/知识库已变化（stale）的图谱不可用于检索，避免拿旧图谱回答。
        if let state = kgStore.buildState(), state != .complete {
            AgentLog.info("[kg] 图谱状态为 \(state.rawValue)，检索回退 naive")
            return nil
        }
        guard !kgGraph.isEmpty else {
            AgentLog.info("[kg] 知识图谱未构建，检索回退 naive")
            return nil
        }
        guard let auxLLM = self.auxLLM else {
            AgentLog.info("[kg] 辅助模型不可用，检索回退 naive")
            return nil
        }
        // 新进程/未同步时切片库可能尚未打开，图谱检索需要按来源反查原文。
        // 极速/决策模式用 metadata-only 连接（与入库路径同源），避免与 colbert
        // 模式已开的 metadata store 双连接冲突；两种连接都能查 chunks 做原文反查。
        let store: VectorStore
        if config.colbertReaderEnabled || config.isDecisionMode {
            guard let s = try? ensureMetadataStore() else { return nil }
            store = s
        } else {
            guard let s = try? ensureStore() else { return nil }
            store = s
        }
        let builder = KnowledgeGraphBuilder(store: kgStore, graph: kgGraph, llm: auxLLM,
                                            limits: kgExtractionLimits,
                                            format: config.ragKGExtractionFormat,
                                            maxConcurrency: config.ragKGMaxConcurrency)
        let retriever = KnowledgeGraphRetriever(kgStore: kgStore, graph: kgGraph,
                                                builder: builder, embedding: embedding,
                                                config: config, chunkStore: store)
        prepareSeconds = Date().timeIntervalSince(totalStarted)
        let retrieveStarted = Date()
        let candidates = try await retriever.retrieve(query: query, source: source)
        guard !candidates.isEmpty else { return nil }
        let outcome = await formatKnowledgeGraph(query: query, candidates: candidates,
                                                 chunksInContext: chunksInContext)
        retrieveSeconds = Date().timeIntervalSince(retrieveStarted)
        outcomeCount = outcome.chunks.count
        return outcome
    }

    /// 三路候选统一走同一个 reranker 精排，并对实体/关系/原文统一做阈值过滤；
    /// 原文片段在 chunksInContext 时只留 top-1 进上下文（其余供 UI 气泡），
    /// false 时沿用旧全量行为（预算内尽量多放）。
    private func formatKnowledgeGraph(query: String, candidates: KGRetrievalCandidates,
                                      chunksInContext: Bool)
        async -> (context: String, chunks: [KGPassage]) {
        let totalStarted = Date()
        var rerankSeconds = 0.0
        var rerankStatus = "off"
        var rerankCandidates = 0
        var rerankKept = 0
        var entityCount = 0
        var relationCount = 0
        var chunkCount = 0
        let ms: (Double) -> String = { String(format: "%.0fms", $0 * 1000) }
        defer {
            AgentLog.info("[kg][rerank] provider=\(reranker?.identifier ?? "none"), "
                + "候选=\(rerankCandidates), 保留=\(rerankKept), "
                + "rerank=\(ms(rerankSeconds))(\(rerankStatus)), "
                + "格式化总计=\(ms(Date().timeIntervalSince(totalStarted)))；"
                + "实体=\(entityCount), 关系=\(relationCount), 原文=\(chunkCount)")
        }
        var passages = candidates.allPassages
        rerankCandidates = passages.count
        // 1) 统一 reranker 精排（失败/超时则保留图谱自身排序）。
        let rerankStarted = Date()
        if config.ragRerankEnabled, let reranker, !passages.isEmpty {
            let texts = passages.map(\.text)
            var scores: [Double] = []
            do {
                scores = try await Self.withTimeout(config.ragRerankTimeoutSeconds) {
                    try await reranker.rerank(query: query, documents: texts)
                }
            } catch {
                if error is RerankTimeout {
                    rerankStatus = "timeout"
                    AgentLog.warning("[kg] rerank 超时（\(config.ragRerankTimeoutSeconds)s），"
                        + "保留图谱自身排序")
                } else {
                    rerankStatus = "failed"
                    AgentLog.warning("[kg] rerank 失败，保留图谱自身排序: "
                        + error.localizedDescription)
                }
            }
            if scores.count == texts.count {
                let kgRanked = passages
                for i in passages.indices { passages[i].score = scores[i] }
                // 与 naive 检索一致：丢弃阈值以下的实体/关系/原文，避免低相关
                // 候选挤占上下文与引用气泡；全部低于阈值时回退图谱自身排序，
                // 避免三路候选被一次性清空。
                let filtered = passages.filter { $0.score >= config.ragRerankThreshold }
                passages = filtered.isEmpty ? kgRanked : filtered
                rerankStatus = "ok"
            } else if rerankStatus == "off" {
                rerankStatus = "count-mismatch"
                AgentLog.warning("[kg] rerank 返回分数数量不符"
                    + "（\(scores.count)/\(texts.count)），保留图谱自身排序")
            }
        } else {
            rerankStatus = passages.isEmpty ? "no-candidates" : "off"
        }
        rerankSeconds = Date().timeIntervalSince(rerankStarted)
        rerankKept = passages.count
        // 2) 分组排序：实体/关系按余弦 + 度数/权重合成，原文按相似度稳定排序。
        let entities = KGCandidateRanking.entities(passages.filter { $0.kind == .entity })
        let relations = KGCandidateRanking.relations(passages.filter { $0.kind == .relation })
        let chunks = passages.filter { $0.kind == .chunk }
            .enumerated()
            .sorted { lhs, rhs in
                if lhs.element.score != rhs.element.score {
                    return lhs.element.score > rhs.element.score
                }
                return lhs.offset < rhs.offset
            }
            .map(\.element)
        entityCount = entities.count
        relationCount = relations.count
        chunkCount = chunks.count

        // 3) 预算截断：实体 400、关系 600，原文片段只留 top-1（检索即展示），
        //    原文预算再被「总预算 − 实体实际 − 关系实际」收口，三者之和不会越顶。
        let entitySection = assembleSection("实体", passages: entities,
                                            budgetTokens: config.ragKGEntityTokenBudget)
        let relationSection = assembleSection("关系", passages: relations,
                                              budgetTokens: config.ragKGRelationTokenBudget)
        let entityTokens = TokenEstimator.estimate(entitySection)
        let relationTokens = TokenEstimator.estimate(relationSection)
        let chunkBudget = max(0, min(config.ragKGChunkTokenBudget,
                                     config.ragKGTotalTokenBudget
                                        - entityTokens - relationTokens))
        let contextChunks = chunksInContext ? Array(chunks.prefix(1)) : chunks
        let chunkSection = assembleSection("原文片段", passages: contextChunks,
                                           budgetTokens: chunkBudget)

        var lines: [String] = []
        let header = "从知识图谱检索到 \(entities.count) 个实体、\(relations.count) 条关系"
            + (chunks.isEmpty ? "" : chunksInContext
                ? "、\(chunks.count) 个原文片段（仅相关度最高的 1 条进上下文，"
                    + "其余已作为引用气泡展示给用户）"
                : "、\(chunks.count) 个原文片段")
            + "（\(config.ragRetrievalStrategy.rawValue) 策略"
            + (config.ragRerankEnabled ? " + 重排序" : "") + "）："
        lines.append(header)
        if !entitySection.isEmpty { lines.append(""); lines.append(entitySection) }
        if !relationSection.isEmpty { lines.append(""); lines.append(relationSection) }
        if !chunkSection.isEmpty { lines.append(""); lines.append(chunkSection) }
        if lines.count <= 1 {
            return ("（知识库中未找到相关内容）", [])
        }
        return (lines.joined(separator: "\n"), chunks)
    }

    /// 组装一个分组，按 token 预算截断。
    private func assembleSection(_ title: String, passages: [KGPassage],
                                 budgetTokens: Int) -> String {
        guard !passages.isEmpty else { return "" }
        var lines = ["【\(title)】"]
        var used = TokenEstimator.estimate(title)
        for p in passages {
            let item = p.text
            let tokens = TokenEstimator.estimate(item)
            if used + tokens > budgetTokens { break }
            lines.append(item)
            lines.append("")
            used += tokens + 1
        }
        guard lines.count > 1 else { return "" }
        return lines.joined(separator: "\n")
    }

    public func searchFormatted(query: String, topK: Int = 3, source: String? = nil,
                                maxCharsPerResult: Int? = nil,
                                maxTotalChars: Int? = nil) async throws -> String {
        // 图谱策略：非 naive 且图谱已就绪时走知识图谱检索，否则回退原始实现。
        // 无 UI 消费方（MCP）沿用旧全量切片进上下文行为。
        if config.ragRetrievalStrategy.usesKnowledgeGraph {
            if let kg = try await knowledgeGraphSearch(query: query, source: source,
                                                       chunksInContext: false) {
                return await condenseIfNeeded(kg.context)
            }
        }
        let hits = try await search(query: query, topK: topK, source: source)
        guard !hits.isEmpty else { return "（知识库中未找到相关内容）" }
        let perResultLimit = max(200, maxCharsPerResult ?? Self.resultCharLimit(
            configured: config.ragSearchMaxCharsPerResult,
            chunkTokens: effectiveChunkSizeTokens))
        // 总上限必须与内核的单次工具结果上限对齐：超出部分会被内核静默截掉，
        // RAG 自己的截断提示反而失真。
        let totalLimit = Self.outputCharLimit(config: config,
                                              maxTotalChars: maxTotalChars)
        var lines = ["从知识库检索到 \(hits.count) 条相关内容（混合检索 + RRF\(config.ragRerankEnabled ? " + 重排序" : "")）：", ""]
        var total = lines.joined().count
        for (index, hit) in hits.enumerated() {
            let name = (hit.source as NSString).lastPathComponent
            let heading = hit.heading.isEmpty ? "" : "\n章节: \(hit.heading)"
            // RRF 分数（≈1/61）与 rerank/余弦不可比，展示时标明口径。
            let isRRF = hit.rrfScore != nil && abs((hit.rrfScore ?? 0) - hit.score) < 1e-9
            let scoreLabel = isRRF ? "RRF" : "相关度"
            let header = "### [\(index + 1)] 来源: \(name) (\(scoreLabel): "
                + String(format: "%.4f", hit.score) + ")\(heading)"
            var text = hit.text
            if text.count > perResultLimit {
                text = String(text.prefix(perResultLimit)) + "…"
            }
            lines.append(header)
            lines.append(text)
            lines.append("")
            total += header.count + text.count + 1
            if total >= totalLimit {
                lines.append("…（结果过长，已截断）")
                break
            }
        }
        let output = lines.joined(separator: "\n")
        return await condenseIfNeeded(output, hits: hits)
    }

    // MARK: 辅助模型精简

    /// 可选的辅助模型精简器（由 Agent 注入，动态读取当前 auxLLM）。
    /// 返回 nil 表示不精简（未配置辅助模型、精简失败或结果为空）。
    public var auxCondenser: ((String, RAGCondenseStage) async -> String?)?

    /// map-reduce 分片上限：单个分片进入辅助模型的最大字符数。
    /// 4000 中文字符约 2500~4000 token，加上提示词后仍远小于常见
    /// 辅助模型（2B 级）的 8k 上下文，避免超长输入被静默截断或质量劣化。
    static let condenseChapterChars = 4_000
    /// reduce 最多递归轮数：防止「摘要不比原文短」时无限分批。
    static let condenseMaxRounds = 3

    /// 精简触发条件：
    /// - 总字数落在 [min, max] 区间；
    /// - 且（多文档 或 接近上限的超长结果）。
    ///
    /// 单文档的中等长度结果直接原样返回：调用辅助模型只会增加延迟，
    /// 摘要反而丢掉主模型需要的原文细节。
    static func shouldCondense(outputChars: Int, documentCount: Int,
                               config: AgentConfig) -> Bool {
        guard outputChars >= config.ragAuxSummarizeMinChars,
              outputChars <= config.ragAuxSummarizeMaxChars else { return false }
        return documentCount >= 2
            || outputChars >= config.ragAuxSummarizeMinChars * 3 / 2
    }

    /// 核心句模式的触发条件：只要达到下限就压缩，不区分文档数、不设上限。
    /// 本地提取成本低，5000 字以上也无需再走辅助模型。
    static func shouldCondenseByCoreSentences(outputChars: Int, documentCount: Int,
                                              config: AgentConfig) -> Bool {
        outputChars >= config.ragAuxSummarizeMinChars
    }

    /// 核心句压缩：按 `### [` 切片标题分段，逐段提取核心句并保留全部切片；
    /// 无分节标记时压缩全文。压缩后不比原文短则回退原文。
    private func coreSentenceCondense(_ output: String) -> String {
        guard CoreOpinionExtractor.splitSentences(output).count > 1 else { return output }
        let topN = CoreOpinionExtractor.perMethodTopN

        var sections: [(header: String, body: String)] = []
        var header = ""
        var lines: [String] = []
        func flush() {
            if header.isEmpty && lines.isEmpty { return }
            sections.append((header, lines.joined(separator: "\n")))
            header = ""
            lines = []
        }
        for line in output.split(separator: "\n", omittingEmptySubsequences: false) {
            let text = String(line)
            if text.hasPrefix("### [") {
                flush()
                header = text
            } else {
                lines.append(text)
            }
        }
        flush()

        if sections.isEmpty || (sections.count == 1 && sections[0].header.isEmpty) {
            let core = CoreOpinionExtractor.compressed(output, topN: topN)
            guard !core.isEmpty, core.count < output.count else { return output }
            return core
                + "\n[RAG 结果已提取核心句（每路 top\(topN)），原始 \(output.count) 字符]"
        }

        var parts: [String] = []
        for section in sections {
            parts.append(section.header)
            let core = CoreOpinionExtractor.compressed(section.body, topN: topN)
            parts.append(core.isEmpty ? section.body : core)
        }
        let compressed = parts.joined(separator: "\n")
        guard compressed.count < output.count else { return output }
        return compressed
            + "\n[RAG 全部切片已提取核心句（共 \(sections.count) 段，每路 top\(topN)），"
            + "原始 \(output.count) 字符]"
    }

    /// 精简失败或输出为空时回退原文，绝不让检索结果变空。
    ///
    /// 采用 map-reduce（章节摘要）：
    /// 1. map：按「文档 / 章节标题」分组，超长章节再按行切成 ≤4000 字符的分片，
    ///    逐片交给辅助模型做局部摘要 —— 每片都短，prefill 稳定、质量聚焦；
    /// 2. reduce：把各分片摘要合并；合并后仍超 4000 字符则继续分批整合，
    ///    最多 3 轮，保证任何一次辅助模型调用的输入都不超上下文。
    ///
    /// 分片按顺序串行调用：本地辅助模型（尤其 MLX）并发推理曾出现
    /// 断言崩溃，串行 + 稳定前缀复用比并发更稳，整体 prefill 也更短。
    private func condenseIfNeeded(_ output: String, hits: [SearchHit]) async -> String {
        let documentCount = Set(hits.map(\.source)).count
        if config.ragCondenseMode == .coreSentences {
            guard Self.shouldCondenseByCoreSentences(outputChars: output.count,
                                                     documentCount: documentCount,
                                                     config: config) else { return output }
            let compressed = coreSentenceCondense(output)
            AgentLog.info("[rag][condense] 核心句压缩 输入=\(output.count) 输出=\(compressed.count) 字符")
            return compressed
        }
        guard Self.shouldCondense(outputChars: output.count,
                                  documentCount: documentCount,
                                  config: config) else { return output }
        let chunks = Self.condenseSections(hits: hits,
                                           limit: Self.condenseChapterChars,
                                           maxTotal: config.ragAuxSummarizeMaxChars)
        return await runCondense(output, chunks: chunks)
    }

    /// 知识图谱路径：输出形如 `【实体】…【关系】…【原文片段】…`，天然是多源
    /// 汇总，按长度触发；直接按标题分节后走同一套 map-reduce。
    /// 这里**不再按 `ragAuxSummarizeMaxChars` 截断**：图谱总输出已由
    /// `ragKGTotalTokenBudget` 控制，map-reduce 本身按 4000 字符分片，
    /// 任何一次模型调用都不会超上下文，截断只会白白丢信息。
    private func condenseIfNeeded(_ output: String) async -> String {
        guard output.count >= config.ragAuxSummarizeMinChars else { return output }
        if config.ragCondenseMode == .coreSentences {
            let compressed = coreSentenceCondense(output)
            AgentLog.info("[rag][condense] 核心句压缩(KG) 输入=\(output.count) 输出=\(compressed.count) 字符")
            return compressed
        }
        let chunks = Self.sectionsFromHeadings(output, limit: Self.condenseChapterChars)
        return await runCondense(output, chunks: chunks)
    }

    /// 共用编排：单块直接整理，多块先逐片摘要（map）再合并去重（reduce）。
    private func runCondense(_ output: String,
                             chunks: [(title: String, text: String)]) async -> String {
        guard let condenser = auxCondenser else { return output }
        let condenseStarted = Date()
        var mapSeconds = 0.0
        var reduceSeconds = 0.0
        let ms: (Double) -> String = { String(format: "%.0fms", $0 * 1000) }
        defer {
            let timing = RAGSearchTiming.current
            timing?.set("condense_map", seconds: mapSeconds)
            timing?.set("condense_reduce", seconds: reduceSeconds)
            AgentLog.info("[rag][condense] 耗时="
                + ms(Date().timeIntervalSince(condenseStarted))
                + "；map=\(ms(mapSeconds)), reduce=\(ms(reduceSeconds)), "
                + "分片=\(chunks.count), 输入=\(output.count) 字符")
        }
        guard chunks.count > 1 else {
            // 单块：只有一次 merge（reduce），无 map。
            let single = output.count <= Self.condenseChapterChars
                ? output : (chunks.first?.text ?? output)
            let mergeStarted = Date()
            defer { reduceSeconds = Date().timeIntervalSince(mergeStarted) }
            if let condensed = await condenser(single, .merge), !condensed.isEmpty {
                return condensed
            }
            return single
        }

        // map：逐章节分片摘要；单片失败时保留该片原文，不让结果凭空缺失。
        // 输出硬截断到 600 字：小模型常无视提示词把原文整段抄回，
        // 一旦 map 输出不比输入短，reduce 会多轮膨胀、检索耗时失控。
        var parts: [String] = []
        parts.reserveCapacity(chunks.count)
        let mapStarted = Date()
        for chunk in chunks {
            let input = "【\(chunk.title)】\n\(chunk.text)"
            // 过短碎片摘要没有压缩价值，还多付一次模型调用，直接保留原文。
            if chunk.text.count < 200 {
                parts.append(input)
                continue
            }
            if let condensed = await condenser(input, .chapter), !condensed.isEmpty {
                let clipped = condensed.count > 600
                    ? String(condensed.prefix(600)) + "…" : condensed
                parts.append("【\(chunk.title)】\n\(clipped)")
            } else {
                parts.append(input)
            }
        }
        mapSeconds = Date().timeIntervalSince(mapStarted)

        // reduce：合并去重，必要时多轮分批压缩。用局部 async 闭包包住主体，
        // 这样 defer 能统一覆盖内部所有 return 点，不必逐个埋点。
        let reduceStarted = Date()
        defer { reduceSeconds = Date().timeIntervalSince(reduceStarted) }
        return await {
            var current = parts
            guard current.count > 1 else { return current[0] }
            for _ in 0..<Self.condenseMaxRounds {
                let joined = current.joined(separator: "\n\n")
                if joined.count <= Self.condenseChapterChars {
                    if let merged = await condenser(joined, .merge), !merged.isEmpty {
                        return merged
                    }
                    return joined
                }
                var next: [String] = []
                for batch in Self.splitByLines(joined, limit: Self.condenseChapterChars) {
                    if let merged = await condenser(batch, .merge), !merged.isEmpty {
                        next.append(merged)
                    } else {
                        next.append(batch)
                    }
                }
                // 没有变得更短就停止，避免无效轮次。
                guard next.count < current.count else { return joined }
                current = next
                if current.count == 1 {
                    if let merged = await condenser(current[0], .merge), !merged.isEmpty {
                        return merged
                    }
                    return current[0]
                }
            }
            return current.joined(separator: "\n\n")
        }()
    }

    /// 把命中结果按「文档 / 章节标题」聚成章节，超长章节按行切成 ≤limit 的片。
    /// 保持命中顺序（相关度从高到低），让最重要的内容先进入摘要；
    /// 累计字符数达到 `maxTotal` 后停止，保证总处理量与配置上限一致。
    static func condenseSections(hits: [SearchHit], limit: Int,
                                 maxTotal: Int = .max)
        -> [(title: String, text: String)] {
        var order: [String] = []
        var grouped: [String: [String]] = [:]
        for hit in hits {
            let doc = (hit.source as NSString).lastPathComponent
            let title = hit.heading.isEmpty ? doc : "\(doc) / \(hit.heading)"
            if grouped[title] == nil {
                order.append(title)
                grouped[title] = []
            }
            grouped[title]?.append(hit.text)
        }
        var sections: [(title: String, text: String)] = []
        var used = 0
        for title in order {
            guard used < maxTotal else { break }
            let body = (grouped[title] ?? []).joined(separator: "\n")
            for piece in splitByLines(body, limit: limit) {
                guard used < maxTotal else { break }
                let remaining = maxTotal - used
                let text = piece.count > remaining ? String(piece.prefix(remaining)) : piece
                sections.append((title, text))
                used += text.count
            }
        }
        return sections
    }

    /// 按 `【标题】` 行把文本分节（知识图谱输出：实体 / 关系 / 原文片段），
    /// 每节超 limit 时按行再切；首个标题之前的内容归入「概览」。
    static func sectionsFromHeadings(_ text: String, limit: Int)
        -> [(title: String, text: String)] {
        var ordered: [(String, String)] = []
        var title = "概览"
        var body = ""
        func flush() {
            let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { ordered.append((title, trimmed)) }
            body = ""
        }
        for line in text.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("【"), let close = trimmed.range(of: "】") {
                flush()
                title = String(trimmed[trimmed.index(after: trimmed.startIndex)..<close.lowerBound])
                body = String(trimmed[close.upperBound...]).trimmingCharacters(in: .whitespaces)
            } else {
                body += (body.isEmpty ? "" : "\n") + line
            }
        }
        flush()

        var sections: [(title: String, text: String)] = []
        for section in ordered {
            for piece in splitByLines(section.1, limit: limit) {
                sections.append((section.0, piece))
            }
        }
        return sections
    }

    /// 按行切分到不超过 limit 字符；单行本身超限时按字符硬切。
    static func splitByLines(_ text: String, limit: Int) -> [String] {
        guard limit > 0 else { return [text] }
        guard text.count > limit else { return [text] }
        var chunks: [String] = []
        var current = ""
        for rawLine in text.components(separatedBy: "\n") {
            var line = rawLine
            while line.count > limit {
                if !current.isEmpty { chunks.append(current); current = "" }
                let cut = line.index(line.startIndex, offsetBy: limit)
                chunks.append(String(line[line.startIndex..<cut]))
                line = String(line[cut...])
            }
            if current.count + line.count + 1 > limit, !current.isEmpty {
                chunks.append(current)
                current = ""
            }
            current += (current.isEmpty ? "" : "\n") + line
        }
        if !current.isEmpty { chunks.append(current) }
        return chunks
    }

    // MARK: Meta

    public func getDocumentOutline(docName: String) -> DocumentRecord? {
        if let fromStore = withMetadataStoreSafe({ $0.getDocumentDigest(docName: docName) }) {
            return fromStore
        }
        // 检索阅读模式下普通向量库可能未登记 documents，用 manifest 兜底目录。
        if config.colbertReaderEnabled {
            if case .found(let record) = lookupDocument(docName) { return record }
        }
        return nil
    }

    /// SQL 限量列表：返回前 `limit` 个文档名与总条数。
    /// 检索阅读模式下 documents 表可能尚未登记（旧库或普通向量库不可用），
    /// 用 manifest 的已入库文档兜底，保证大纲工具能看到文档。
    public func listDocuments(limit: Int) -> (names: [String], total: Int) {
        let result = withMetadataStoreSafe { store -> ([String], Int) in
            (try store.documentNames(limit: limit), try store.documentCount())
        }
        if let result, result.1 > 0 { return result }
        if config.colbertReaderEnabled {
            let docs = listIngestedDocuments(limit: limit)
            return (docs.map(\.docName), manifestStore.load().count)
        }
        return result ?? ([], 0)
    }

    /// 文档查找：精确完整路径/名称 > basename 精确 > 唯一模糊；多候选返回歧义。
    public func lookupDocument(_ query: String) -> DocumentLookupResult {
        let target = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else { return .notFound }
        let result = withMetadataStoreSafe { store -> DocumentLookupResult in
            let candidates = try store.lookupDocuments(query: target, limit: 50)
            let lower = target.lowercased()
            let standardized = (target as NSString).standardizingPath
            let exact = candidates.filter { record in
                record.docName.lowercased() == lower
                    || record.mdPath.lowercased() == lower
                    || (!standardized.isEmpty
                        && (record.mdPath as NSString).standardizingPath == standardized)
            }
            if exact.count == 1 { return .found(exact[0]) }
            if exact.count > 1 { return .ambiguous(exact) }

            let basename = (target as NSString).lastPathComponent.lowercased()
            let sameBasename = candidates.filter { record in
                (record.docName as NSString).lastPathComponent.lowercased() == basename
                    || (record.mdPath as NSString).lastPathComponent.lowercased() == basename
            }
            if sameBasename.count == 1 { return .found(sameBasename[0]) }
            if sameBasename.count > 1 { return .ambiguous(sameBasename) }

            if candidates.count == 1 { return .found(candidates[0]) }
            if candidates.count > 1 { return .ambiguous(candidates) }

            // SQL 的 instr 子串匹配对空格/连字符/全半角敏感：query 里的
            // "46 亿年的地球物语 - ..." 命中不了库里的 "46亿年的地球物语-..."。
            // 候选为空时做一次归一化全表兜底（精确 > 包含），唯一命中才放行。
            let normalizedTarget = Self.normalizedDocumentKey(target)
            let all = (try? store.allDocumentRows()) ?? []
            let exactNormalized = all.filter { record in
                Self.normalizedDocumentKey(record.docName) == normalizedTarget
                    || (!record.mdPath.isEmpty
                        && Self.normalizedDocumentKey(record.mdPath) == normalizedTarget)
            }
            if exactNormalized.count == 1 { return .found(exactNormalized[0]) }
            if exactNormalized.count > 1 { return .ambiguous(exactNormalized) }
            let containsNormalized = all.filter {
                Self.normalizedDocumentKey($0.docName).contains(normalizedTarget)
            }
            if containsNormalized.count == 1 { return .found(containsNormalized[0]) }
            if containsNormalized.count > 1 { return .ambiguous(containsNormalized) }
            return .notFound
        }
        if let result {
            switch result {
            case .found, .ambiguous: return result
            case .notFound: break
            }
        }
        // 检索阅读模式的旧库/普通向量库不可用：documents 表没有登记，
        // 退回 manifest 匹配，保证 get_document / 遗忘文档仍可用。
        if config.colbertReaderEnabled { return lookupColbertDocument(target) }
        return result ?? .notFound
    }

    /// 用 manifest 的 docName / mdPath / 来源路径匹配文档（检索阅读模式兜底）。
    private func lookupColbertDocument(_ target: String) -> DocumentLookupResult {
        let manifest = manifestStore.load()
        let lower = target.lowercased()
        let standardized = (target as NSString).standardizingPath
        let basename = (target as NSString).lastPathComponent.lowercased()
        var exact: [(source: String, entry: RAGManifestEntry)] = []
        var sameName: [(source: String, entry: RAGManifestEntry)] = []
        for (source, entry) in manifest where !entry.docName.isEmpty {
            let docName = entry.docName.lowercased()
            let mdPath = entry.mdPath.lowercased()
            if docName == lower
                || (!mdPath.isEmpty && mdPath == lower)
                || (!standardized.isEmpty
                    && (entry.mdPath as NSString).standardizingPath == standardized) {
                exact.append((source, entry))
            } else if (entry.docName as NSString).lastPathComponent.lowercased() == basename
                        || source.lowercased() == lower
                        || (!mdPath.isEmpty
                            && (entry.mdPath as NSString).lastPathComponent.lowercased() == basename) {
                sameName.append((source, entry))
            }
        }
        func records(_ matches: [(source: String, entry: RAGManifestEntry)]) -> [DocumentRecord] {
            matches.map { Self.colbertDocumentRecord($0.entry) }
        }
        if exact.count == 1 { return .found(records(exact)[0]) }
        if exact.count > 1 { return .ambiguous(records(exact)) }
        if sameName.count == 1 { return .found(records(sameName)[0]) }
        if sameName.count > 1 { return .ambiguous(records(sameName)) }

        // 与 documents 表一致的全半角/空白/连字符容错。
        let normalizedTarget = Self.normalizedDocumentKey(target)
        let normalizedEntries: [(source: String, entry: RAGManifestEntry)] = manifest.compactMap {
            (source: $0.key, entry: $0.value)
        }
        let normExact = normalizedEntries.filter {
            Self.normalizedDocumentKey($0.entry.docName) == normalizedTarget
        }
        if normExact.count == 1 { return .found(records(normExact)[0]) }
        if normExact.count > 1 { return .ambiguous(records(normExact)) }
        let normContains = normalizedEntries.filter {
            Self.normalizedDocumentKey($0.entry.docName).contains(normalizedTarget)
        }
        if normContains.count == 1 { return .found(records(normContains)[0]) }
        if normContains.count > 1 { return .ambiguous(records(normContains)) }
        return .notFound
    }

    /// 用 manifest 条目构造文档记录：从 Markdown 缓存重建目录，
    /// 让旧 colbert 库（documents 表尚未登记）也能使用大纲与 get_document。
    private static func colbertDocumentRecord(_ entry: RAGManifestEntry) -> DocumentRecord {
        var digest = entry.digest
        var chapters = ""
        if !entry.mdPath.isEmpty,
           let markdown = try? String(contentsOfFile: entry.mdPath, encoding: .utf8) {
            let resolved = OutlineResolver.resolve(
                markdown: markdown, parsedOutline: "", docName: entry.docName,
                preferParser: OutlineResolver.prefersParserOutline(for: entry.docName),
                includeSections: false)
            digest = resolved.digest
            chapters = resolved.chaptersJSON
        }
        return DocumentRecord(docID: "", docName: entry.docName, digest: digest,
                              chapters: chapters, mdPath: entry.mdPath,
                              contentHash: entry.digest)
    }

    /// 增强目录：修复后的 TOC + 已完成的章节/全书摘要。
    public func getEnrichedOutline(docName: String) -> EnrichedDocumentOutline? {
        guard case .found(let record) = lookupDocument(docName) else { return nil }
        return getEnrichedOutline(for: record)
    }

    /// 按已解析的记录读取增强目录：用 `doc_id` 直接命中，避免同名文档二次查找
    /// 产生歧义，也不会在两次查询之间被路径变化影响。
    public func getEnrichedOutline(for record: DocumentRecord) -> EnrichedDocumentOutline? {
        // manifest 兜底记录没有 documents 表 doc_id：直接返回由 Markdown 重建的
        // 目录（无摘要），大纲工具仍可展示章节结构。
        if record.docID.isEmpty {
            return EnrichedDocumentOutline(
                record: record, chapterSummaries: [], bookSummary: nil,
                jobProgress: DocumentSummaryProgress(docID: ""),
                repairedTOC: record.digest)
        }
        return withMetadataStoreSafe { store in
            // 以库内当前行为准；记录可能来自较早的查询。
            let current = try store.document(docID: record.docID) ?? record
            let chapters = try store.chapterSummaries(docID: current.docID)
            let book = try store.bookSummary(docID: current.docID)
            let progress = try store.summaryProgress(docID: current.docID)
            let outline = book?.outline.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return EnrichedDocumentOutline(
                record: current,
                chapterSummaries: chapters,
                bookSummary: book,
                jobProgress: progress,
                repairedTOC: outline.isEmpty ? current.digest : outline)
        }
    }

    public func listDocuments() -> [String] {
        let names = (withMetadataStoreSafe { $0.listDocuments() }) ?? []
        if !names.isEmpty { return names }
        // 检索阅读模式或普通库不可用：documents 表可能未登记，退回 manifest。
        if config.colbertReaderEnabled {
            return listIngestedDocuments(limit: 1000).map(\.docName)
        }
        return names
    }

    // MARK: - MCP 服务薄层 API（RAGMCPServer 使用，不影响既有入库/检索流程）

    /// 已入库文档清单（manifest 视角）：含切片数、文件大小、重复副本标记。
    /// 与 `listDocuments(limit:)`（documents 表视角）互补，供外部 MCP 客户端浏览。
    public func listIngestedDocuments(limit: Int = 500) -> [RAGDocumentSummary] {
        let manifest = manifestStore.load()
        let entries = manifest
            .sorted { $0.key < $1.key }
            .prefix(max(1, limit))
        return entries.map { source, entry in
            RAGDocumentSummary(
                docName: entry.docName,
                source: source,
                mdPath: entry.mdPath,
                chunkCount: entry.chunkCount,
                sizeBytes: entry.size,
                modifiedAt: entry.mtime,
                duplicateOf: entry.duplicateOf,
                discarded: entry.discarded)
        }
    }

    /// 知识遗忘/删除：清掉文档对应切片向量、documents 表记录与 markdown 缓存。
    /// 多候选同名时拒绝猜测性删除（返回 `ambiguous`），绝不静默删错文件。
    /// 存储层错误向上抛出，由调用方（MCP/工具层）转成可读提示。
    public func deleteDocument(_ name: String) throws -> RAGDeleteOutcome {
        let target = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else { return .notFound }
        switch lookupDocument(target) {
        case .notFound:
            return .notFound
        case .ambiguous(let records):
            return .ambiguous(records.map(\.docName))
        case .found(let record):
            // manifest key = 完整来源路径；删除逻辑与 ingest 清理共用同一条
            // `removeIndexedSource` 路径，保证向量/记录/缓存清理行为一致。
            let manifest = manifestStore.load()
            let entry = manifest.first { $0.value.docName == record.docName }
                ?? manifest.first { $0.value.mdPath == record.mdPath && !record.mdPath.isEmpty }
            let source = entry?.key
                ?? record.mdPath
                ?? ((knowledgeBase as NSString)
                    .appendingPathComponent((record.docName as NSString).lastPathComponent))
            // 检索阅读模式：切片只在 colbert.db，且删除不依赖普通向量库
            // （embedding 缺失时 withStore 会直接失败）。
            let colbert = colbertService()
            let chunksRemoved: Int
            if let colbert {
                do {
                    chunksRemoved = try colbert.delete(source: source)
                } catch {
                    // colbert 删除失败（如 DB busy）：保留 manifest 条目让下次
                    // 同步/删除重试。若此时仍移除来源，残留切片会永久留在
                    // colbert.db 中且继续参与检索，再也无法被清理。
                    throw error
                }
                Self.removeIndexedSource(source: source, entry: entry?.value,
                                         store: try? ensureStore(),
                                         colbertReader: colbert,
                                         markdownDir: markdownDir,
                                         knowledgeBase: knowledgeBase)
            } else {
                chunksRemoved = try withStore { store -> Int in
                    let chunks = try store.deleteBySource(source)
                    Self.removeIndexedSource(
                        source: source, entry: entry?.value, store: store,
                        colbertReader: nil,
                        markdownDir: markdownDir, knowledgeBase: knowledgeBase)
                    return chunks
                }
            }
            invalidateStatusCache()
            invalidateKnowledgeGraph(reason: "文档已删除")
            return .deleted(chunksRemoved: chunksRemoved, docName: record.docName)
        }
    }

    /// 读取文档解析后的 markdown 缓存原文（`get_document` 透传用）。
    /// 未命中或缓存文件缺失返回 nil。
    public func readMarkdown(for docName: String) -> String? {
        guard case .found(let record) = lookupDocument(docName) else { return nil }
        let path = record.mdPath
        guard !path.isEmpty, FileManager.default.fileExists(atPath: path) else { return nil }
        return try? String(contentsOfFile: path, encoding: .utf8)
    }

    /// 创建闲时章节摘要协调器：与检索复用同一个 `VectorStore` 实例。
    ///
    /// 调用方必须在 `close()` / `reload()` 之前结束协调器会话，否则连接会在
    /// 摘要任务使用期间被关闭。打开大库可能耗时（遗留 WAL 恢复），调用方应
    /// 在后台线程创建，避免阻塞启动/UI。
    public func makeBookSummaryCoordinator(
        residentAuxProvider: @escaping @Sendable () -> LLMService?,
        transientAuxFactory: (@Sendable (AgentConfig) -> LLMService)? = nil,
        log: @escaping @Sendable (String) -> Void = { _ in }
    ) throws -> BookSummaryCoordinator {
        // 检索阅读模式下普通 embedding 常未就绪，ensureStore 会抛错导致摘要任务
        // 根本无法启动；目录/摘要与向量模型无关，改用仅元数据 store，两种模式
        // 共用 index.sqlite 的 documents/summary 表，切换模式时读同一份数据。
        let store = (config.colbertReaderEnabled || config.isDecisionMode)
            ? try ensureMetadataStore()
            : try ensureStore()
        let config = self.config
        return BookSummaryCoordinator(
            engine: BookSummaryEngine(store: store,
                                      summaryMode: config.bookSummaryMode),
            store: store,
            configProvider: { config },
            residentAuxProvider: residentAuxProvider,
            transientAuxFactory: transientAuxFactory,
            log: log)
    }

    /// 从 manifest 统计「文档数」与「切片数」，不打开向量库、不取 searchLock。
    /// 供多分区概览在 status 超时（大库被回填持续占用锁）时兜底：manifest
    /// 记录每个文件的完整入库切片数，是文档数/切片数的可靠来源。
    /// 只计完整入库（complete != false）且非重复副本、非丢弃的来源。
    public func manifestCounts() -> (documents: Int, chunks: Int) {
        let manifest = manifestStore.load()
        var docs = 0
        var chunks = 0
        for entry in manifest.values {
            guard entry.complete != false,
                  (entry.duplicateOf ?? "").isEmpty,
                  entry.discarded != true else { continue }
            docs += 1
            chunks += max(0, entry.chunkCount ?? 0)
        }
        return (docs, chunks)
    }

    /// 知识库状态。默认复用最近一次快照，避免在轮次/检索热路径上做全表扫描。
    ///
    /// `sourceLimit` 只返回前 N 个来源名，避免 7 万本书时把全部路径读进内存。
    /// 大库上 `COUNT(*)` / `COUNT(DISTINCT source)` / `DISTINCT ... LIMIT`
    /// 都是秒级到分钟级（56GB、2100 万切片实测约 6 分钟），因此：
    /// - 切片数直接用 `VectorStore` 维护的计数器（O(1)）；
    /// - 来源数用 manifest 条目数（同步/去重后都会更新），不再 COUNT DISTINCT；
    /// - 结果缓存 `maxAge` 秒，写操作会主动失效；
    /// - `timeout` 秒内没拿到结果就返回带 `error` 的提示快照（默认取配置
    ///   `rag_query_timeout_seconds`，0 = 不设超时），调用方照常展示，
    ///   不会因为这个查询把启动/对话卡住。
    public func status(sourceLimit: Int = 256,
                       maxAge: TimeInterval = 600,
                       timeout: Double? = nil) -> [String: JSONValue] {
        // wiki 模式：普通向量库不参与，切片/来源从元数据库读取；另报词条数。
        if config.isWikiMode {
            let docResult = listDocuments(limit: sourceLimit > 0 ? sourceLimit : 1000)
            let manifest = manifestStore.load()
            let entries = manifest.filter { ($0.value.duplicateOf ?? "").isEmpty }
            let sourceCount = docResult.total > 0 ? docResult.total : entries.count
            let snapshot: [String: JSONValue] = [
                "knowledge_base": .string(knowledgeBase),
                "rag_dir": .string(ragDir),
                "chunks_stored": .int(docResult.total),
                "source_count": .int(sourceCount),
                "sources": .array(docResult.names.map { .string($0) }),
                "vector_backend": .string("wiki-bm25"),
                "rag_mode": .string("wiki"),
                "wiki_pages": .int(wikiPageCount()),
                "ann_index": .string(""),
                "ann_usable": .bool(false),
                "ann_needs_rebuild": .bool(false),
                "ann_bypassed": .bool(true),
                "binary_coarse": .string("off"),
                "vector_rebuild_required": .bool(false),
                "rebuild_reason": .null,
            ]
            statusLock.lock()
            statusSnapshot = snapshot
            statusSnapshotTime = Date().timeIntervalSince1970
            statusLock.unlock()
            return snapshot
        }
        // 检索阅读模式：普通向量库不参与，单独从 colbert.db 取切片数/来源数，
        // 否则 withStoreBounded 会尝试打开不存在的 index.sqlite 并返回 error 快照，
        // 状态栏误报「向量库不可用」、切片数恒为 0。
        if config.colbertReaderEnabled {
            let snapshot = colbertStatusSnapshot(sourceLimit: sourceLimit)
            // 与普通分支一致写入缓存：Agent.dynamicContextPrompt() 的
            // 「# Knowledge base」段读 cachedStatus()，不写缓存会导致极速模式
            // 永远拿不到文档列表、退化成「Indexed locally」无列表文案。
            statusLock.lock()
            statusSnapshot = snapshot
            statusSnapshotTime = Date().timeIntervalSince1970
            statusLock.unlock()
            return mergingANNBuildState(snapshot)
        }
        // provider/存储层明确不支持的元素类型：打开库会直接失败，优先给出配置
        // 原因，否则调用方只能看到笼统的「向量库不可用」。当前四种类型均可用。
        if let unsupported = effectiveVectorElementType.unsupportedReason {
            return unsupportedVectorTypeSnapshot(unsupported)
        }
        if let cached = cachedStatus(maxAge: maxAge) {
            return mergingANNBuildState(cached)
        }
        // `maxAge <= 0` 表示调用方要绕过缓存（诊断/刚同步完），此时也不复用
        // 「上次超时」的跳过快照，直接重试。
        if maxAge > 0, let skipped = cachedSkipSnapshot() {
            return mergingANNBuildState(skipped)
        }
        let limit = resolvedTimeout(timeout)
        statusLock.lock()
        let generation = statusGeneration
        statusLock.unlock()
        let manifest = manifestStore.load()
        let indexedEntries = manifest.filter { ($0.value.duplicateOf ?? "").isEmpty }
        let indexedSources = indexedEntries.count
        // 来源名单直接来自 manifest（同步/去重后都会更新）：千万级切片的库上
        // `SELECT DISTINCT source ... LIMIT` 实测 13.7 秒，会长期占住 searchLock，
        // 把并发的 rag_search 卡住。只有旧库没有 manifest 时才回退到索引扫描。
        let sortedSources = indexedEntries.keys.sorted()
        let manifestSources = sourceLimit > 0
            ? Array(sortedSources.prefix(sourceLimit))
            : sortedSources
        let snapshot = try? withStoreBounded(timeout: limit) { store -> [String: JSONValue] in
            let sources = manifestSources.isEmpty
                ? store.listSources(limit: sourceLimit)
                : manifestSources
            let ann = store.annIndexStatus()
            let binary = store.binaryIndexStatus()
            let binaryANN = store.binaryANNIndexStatus()
            let binaryState: String
            let binaryNote: String
            if !config.ragBinaryCoarseEnabled {
                binaryState = "off"
                binaryNote = "已关闭"
            } else if store.elementType == .bin {
                binaryState = "bypassed_bin"
                binaryNote = "bin 主存储仅支持单阶段检索"
            } else if binarySignatureDimension == 0 || !binary.storageEnabled {
                binaryState = "unsupported"
                binaryNote = binary.reason ?? "embedding 不支持二值签名"
            } else if !binary.isComplete {
                binaryState = "incomplete"
                let percent = Int((binary.coverage * 100).rounded())
                binaryNote = "覆盖 \(percent)%，请重新同步"
            } else {
                binaryState = "ready"
                binaryNote = ""
            }
            // 二值 ANN 只覆盖「签名完整」这一条路径；其余状态交给回退链。
            let binaryANNState: String
            let binaryANNNote: String
            if !config.ragBinaryCoarseEnabled {
                binaryANNState = "off"
                binaryANNNote = "已关闭"
            } else if store.elementType == .bin {
                binaryANNState = "bypassed_bin"
                binaryANNNote = "bin 主存储仅支持单阶段检索"
            } else if binaryState == "unsupported" || binaryState == "incomplete" {
                binaryANNState = "incomplete"
                binaryANNNote = binaryNote
            } else if binaryANN.blocks == 0 {
                binaryANNState = "not_built"
                binaryANNNote = "本次回退 bin 表暴力汉明"
            } else if !binaryANN.isUsable {
                binaryANNState = "unusable"
                binaryANNNote = binaryANN.summary
            } else if binaryANN.needsRebuild {
                binaryANNState = "needs_rebuild"
                binaryANNNote = binaryANN.summary
            } else if binaryANN.tailRows > 0 {
                binaryANNState = "tail"
                binaryANNNote = binaryANN.summary
            } else {
                binaryANNState = "ready"
                binaryANNNote = ""
            }
            let binaryBackend: String
            if binaryANNState == "ready" || binaryANNState == "tail" {
                binaryBackend = "bann"
            } else if binary.storageEnabled {
                binaryBackend = "sqlite-vec"
            } else {
                binaryBackend = "none"
            }
            return [
                "knowledge_base": .string(knowledgeBase),
                "rag_dir": .string(ragDir),
                // 旧库的 MAX(rowid) 基线在“删光但自增序列残留”时会虚高；
                // 先用 O(1) 的 LIMIT 1 判断是否真的有切片。
                "chunks_stored": .int(store.hasChunks ? store.count : 0),
                "source_count": .int(indexedSources > 0 ? indexedSources : sources.count),
                "sources": .array(sources.map { .string($0) }),
                "vector_backend": .string(config.isStaticMode
                    ? "blink-int8+shimmer"
                    : (store.vectorEnabled ? "sqlite-vec" : "sqlite-exact")),
                "rag_mode": .string(config.isStaticMode ? "static" : "vector"),
                // ANN 索引：检索是否走索引、能否用、是否该重建。
                "ann_index": .string(ann.summary),
                "ann_usable": .bool(ann.isUsable),
                "ann_needs_rebuild": .bool(ann.needsRebuild || ann.unindexedRows > 0),
                // 陈旧行与实际有效覆盖率（删除/更新留下的旧 rowid）。
                "ann_stale_rows": .int(ann.staleRows),
                "ann_effective_coverage": .double(ann.effectiveCoverage),
                // 二值粗筛：ready 时检索走「汉明粗筛 → 余弦精排」，
                // ANN 查询被整体旁路（ann_bypassed）。
                "binary_coarse": .string(binaryState),
                "binary_dimension": .int(binary.dimension),
                "binary_coverage": .double(binary.coverage),
                "binary_rows": .int(binary.rows),
                "binary_backend": .string(binaryBackend),
                "binary_note": .string(binaryNote),
                "ann_bypassed": .bool(binaryState == "ready"),
                // 二值 ANN（自研分块 IVF）：未构建时回退 bin 表暴力汉明。
                "binary_ann": .string(binaryANNState),
                "binary_ann_index": .string(binaryANN.summary),
                "binary_ann_note": .string(binaryANNNote),
                // stage 2 主向量读取路径：rerank 镜像 / 部分镜像 / vec0 点查。
                "rerank_rows": .int(binary.rerankRows),
                "stage2_backend": .string(binary.stage2Backend),
                // 向量落盘类型 / Matryoshka 截断维 / 待重建闸门。
                "vector_element_type": .string(store.elementType.rawValue),
                "matryoshka_dim": .int(effectiveMatryoshkaDimension),
                "vector_index_fingerprint": .string(store.indexFingerprint),
                "vector_rebuild_required": .bool(store.requiresRebuild),
                "rebuild_reason": store.rebuildReason.map { .string($0) } ?? .null,
            ]
        }
        guard var snapshot else {
            // 超时/库不可用：返回「跳过」快照，保留上一次已知统计。
            return skipSnapshot(limit: limit)
        }
        let result = snapshot
        statusLock.lock()
        // 统计期间若有同步/去重/清空完成，本次结果已过期，不写回缓存。
        if statusGeneration == generation {
            statusSnapshot = result
            statusSnapshotTime = Date().timeIntervalSince1970
        }
        statusLock.unlock()
        return mergingANNBuildState(result)
    }

    /// 把实时 ANN 构建状态合并进状态快照。构建进度变化频繁，不进缓存，
    /// 每次读取时叠加，保证 `rag_status` 能看到进度。
    private func mergingANNBuildState(_ snapshot: [String: JSONValue]) -> [String: JSONValue] {
        annBuildLock.lock()
        let running = annBuildScheduled || annBuildActive
        let progress = annBuildProgress
        let target = annBuildTarget
        annBuildLock.unlock()
        var output = snapshot
        output["ann_building"] = .bool(running)
        output["ann_build_progress"] = .double(progress?.fraction ?? 0)
        output["ann_build_message"] = .string(progress?.message ?? "")
        output["ann_build_target"] = .string(running ? target.rawValue : "")
        output["binary_ann_building"] = .bool(running && target == .binary)
        if running && target == .binary {
            output["binary_ann"] = .string("building")
        }
        // 后台向量回填状态：变化频繁，同样每次叠加实时值、不进缓存。
        // backfillStatus 只读 service 的内存快照，不触发任何 DB IO。
        let backfill = self.backfillStatus()
        output["backfill_pending"] = .int(backfill.pending)
        output["backfill_running"] = .bool(backfill.running)
        output["backfill_processed"] = .int(backfill.processed)
        return output
    }

    /// 只读最近一次 `status()` 快照，不打开数据库、不扫描任何表。
    /// 首轮 `dynamicContextPrompt` 用它，避免把数分钟的 COUNT 放在模型调用之前。
    public func cachedStatus(maxAge: TimeInterval = 600) -> [String: JSONValue]? {
        statusLock.lock(); defer { statusLock.unlock() }
        guard let statusSnapshot else { return nil }
        if maxAge > 0,
           Date().timeIntervalSince1970 - statusSnapshotTime > maxAge {
            return nil
        }
        return statusSnapshot
    }

    /// 短时间内已超时过就不再重试：状态栏每 30 秒刷新一次，
    /// 每次都白等满超时是没意义的。
    private func cachedSkipSnapshot() -> [String: JSONValue]? {
        statusLock.lock(); defer { statusLock.unlock() }
        guard let statusSkipSnapshot,
              Date().timeIntervalSince1970 < statusSkipUntil else { return nil }
        return statusSkipSnapshot
    }

    /// 极速检索模式的状态快照：文档名单/目录/摘要统一存主库 index.sqlite 的
    /// documents 表（与 rag_outline 同源），这里复用 listDocuments(limit:)；
    /// 实际检索用的 colbert.db 只提供切片数。manifest 仅在主库 documents 空时兜底。
    private func colbertStatusSnapshot(sourceLimit: Int) -> [String: JSONValue] {
        let colbert = colbertService()
        let docResult = listDocuments(limit: sourceLimit > 0 ? sourceLimit : 1000)
        let sources = docResult.names
        let manifest = manifestStore.load()
        let entries = manifest.filter { ($0.value.duplicateOf ?? "").isEmpty }
        let sourceCount = docResult.total > 0 ? docResult.total : entries.count
        let count: Int? = try? colbert?.totalChunkCount()
        // ANN 真实状态：忙碌（构建/入库持 opLock）时 detail 为 nil，保持「未知」而非
        // 误报不可用；未加载时同样 nil。用摘要字符串填 ann_index，布尔项从结构化状态取。
        let ann = colbert?.annStatusDetail()
        var snapshot: [String: JSONValue] = [
            "knowledge_base": .string(knowledgeBase),
            "rag_dir": .string(ragDir),
            "chunks_stored": .int(count ?? 0),
            "source_count": .int(sourceCount),
            "sources": .array(sources.map { .string($0) }),
            "vector_backend": .string("colbert"),
            "rag_mode": .string("colbert"),
            "ann_index": .string(ann?.summary ?? ""),
            "ann_usable": .bool(ann?.usable ?? false),
            "ann_needs_rebuild": .bool(ann.map { $0.needsRebuild || $0.tailRows > 0 } ?? false),
            "ann_bypassed": .bool(false),
            "binary_coarse": .string("off"),
            "vector_rebuild_required": .bool(false),
            "rebuild_reason": .null,
        ]
        if count == nil {
            snapshot["error"] = .string("检索阅读索引库暂不可用")
        }
        return snapshot
    }

    /// sqlite-vec 不支持当前元素类型时的状态快照：保留上次统计，
    /// 但明确标出配置错误与待重建原因，供设置面板直接展示。
    private func unsupportedVectorTypeSnapshot(_ reason: String) -> [String: JSONValue] {
        statusLock.lock(); defer { statusLock.unlock() }
        var snapshot = statusSnapshot ?? [
            "knowledge_base": .string(knowledgeBase),
            "rag_dir": .string(ragDir),
            "chunks_stored": .int(0),
            "source_count": .int(0),
            "sources": .array([]),
        ]
        snapshot["vector_element_type"] = .string(effectiveVectorElementType.rawValue)
        snapshot["matryoshka_dim"] = .int(effectiveMatryoshkaDimension)
        snapshot["vector_rebuild_required"] = .bool(true)
        snapshot["rebuild_reason"] = .string(reason)
        snapshot["error"] = .string(reason)
        return snapshot
    }

    /// 超时/不可用时给出的提示快照：保留上一次已知统计，附加可读原因。
    private func skipSnapshot(limit: Double) -> [String: JSONValue] {
        let reason = limit > 0
            ? "查询超时（\(Self.timeoutLabel(limit))），已跳过"
            : "向量库暂时不可用，已跳过"
        logTimeout(AgentError.timeout(reason))
        statusLock.lock()
        var snapshot = statusSnapshot ?? [
            "knowledge_base": .string(knowledgeBase),
            "rag_dir": .string(ragDir),
            "chunks_stored": .int(0),
            "source_count": .int(0),
            "sources": .array([]),
            "vector_element_type": .string(effectiveVectorElementType.rawValue),
            "matryoshka_dim": .int(effectiveMatryoshkaDimension),
            "vector_rebuild_required": .bool(false),
        ]
        snapshot["error"] = .string(reason)
        statusSkipSnapshot = snapshot
        statusSkipUntil = Date().timeIntervalSince1970 + Self.statusSkipCacheSeconds
        statusLock.unlock()
        return snapshot
    }

    private static func timeoutLabel(_ seconds: Double) -> String {
        seconds >= 1
            ? "\(Int(seconds.rounded()))s 未响应"
            : "\(Int((seconds * 1000).rounded()))ms 未响应"
    }

    /// 数据变化（同步/删除/去重/清空/重载）后丢弃快照，下次展示重新统计。
    public func invalidateStatusCache() {
        statusLock.lock()
        statusSnapshot = nil
        statusSnapshotTime = 0
        statusSkipSnapshot = nil
        statusSkipUntil = 0
        statusGeneration &+= 1
        statusLock.unlock()
    }

    // MARK: 显式重建

    /// 显式重建向量库的结果。
    public struct VectorRebuildResult: Sendable {
        /// 被清空的旧切片数。
        public var removedChunks: Int = 0
        /// 重建后的全量同步统计；未要求重同步时为 nil。
        public var ingest: IngestStats?

        public init(removedChunks: Int = 0, ingest: IngestStats? = nil) {
            self.removedChunks = removedChunks
            self.ingest = ingest
        }

        public var summary: String {
            var text = "已清空 \(removedChunks) 个旧切片并按当前配置重建向量表"
            if let ingest { text += "；\(ingest.summary)" }
            return text
        }
    }

    /// 按当前配置显式重建向量库：重建向量表（新维度/元素类型/指纹），
    /// 清空旧切片、文档缓存、ANN 索引、manifest 与 markdown 缓存；
    /// 默认随后立即执行一次全量同步。
    ///
    /// 返回 nil 表示被拒绝（另一个同步/维护正在进行）或重建失败，原因已写入日志。
    @discardableResult
    public func rebuildVectorIndex(resync: Bool = true,
                                   progress: ((Int, Int, String) -> Void)? = nil,
                                   log: ((String) -> Void)? = nil) async -> VectorRebuildResult? {
        let logFn: (String) -> Void = { message in
            if let log { log(message) } else { AgentLog.info(message) }
        }
        guard tryBeginIngest() else {
            logFn("RAG: 另一次同步/维护正在进行，已忽略本次向量库重建")
            return nil
        }
        var removed = 0
        var failure: Error?
        do {
            if config.isColbertMode {
                // 极速模式的切片在 colbert.db：必须清对库，否则清了 index.sqlite
                // 却留下 ColBERT 旧切片，manifest 清空后变成永远清不掉的孤儿。
                if let colbert = colbertService() {
                    removed = try colbert.rebuildDatabase()
                } else {
                    throw AgentError.storage("检索阅读库不可用，无法重建")
                }
            } else {
                // 向量/决策共用 index.sqlite chunks：重建共用库。
                try withStore { store in
                    removed = try store.rebuildForCurrentConfiguration()
                }
            }
        } catch {
            failure = error
        }
        invalidateStatusCache()
        releaseIngestFlag()
        closeIfPending()
        if let failure {
            logFn("RAG: 重建向量库失败：\(failure.localizedDescription)")
            AgentLog.warning("RAG: 重建向量库失败: \(failure.localizedDescription)")
            return nil
        }
        // 旧向量已全部失效：manifest 与 markdown 缓存一并清掉，强制全量重算。
        // 不删知识库原始文件；之后仍可中断续跑。
        manifestStore.clear()
        try? FileManager.default.removeItem(atPath: markdownDir)
        try? FileManager.default.createDirectory(atPath: markdownDir,
                                                 withIntermediateDirectories: true)
        logFn("RAG: 向量库已按当前配置重建（清空 \(removed) 个切片）"
            + (resync ? "，开始全量重新同步…" : "，请手动执行同步"))

        // 用户可能在清空旧表期间点了「停止同步」：Task 取消或引擎取消标志
        // 任一成立都不再启动全量同步，避免停止请求被 ingest 的初始化重置。
        let shouldResync = resync && !Task.isCancelled && !isCancelled
        let ingestStats = shouldResync
            ? await ingest(force: true, progress: progress, log: log)
            : nil
        return VectorRebuildResult(removedChunks: removed, ingest: ingestStats)
    }

    public func clear() throws {
        // 与同步串行：否则同步结束时会把 manifest 重新写回来。
        guard tryBeginIngest() else {
            throw AgentError.storage("同步进行中，无法清空知识库")
        }
        defer { releaseIngestFlag() }
        try withStore { store in
            try store.clear()
        }
        try? FileManager.default.removeItem(atPath: markdownDir)
        try? FileManager.default.createDirectory(atPath: markdownDir, withIntermediateDirectories: true)
        manifestStore.clear()
        invalidateStatusCache()
    }

    // MARK: Cache paths

    private static func cacheMarkdownPath(for source: String,
                                          markdownDir: String,
                                          knowledgeBase: String) -> String {
        var relative = source
        if source.hasPrefix(knowledgeBase) {
            relative = String(source.dropFirst(knowledgeBase.count))
                .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        }
        return (markdownDir as NSString).appendingPathComponent(Self.safeFilename(relative) + ".md")
    }

    static func safeFilename(_ path: String) -> String {
        let h = Insecure.MD5.hash(data: Data(path.utf8)).prefix(6)
            .map { String(format: "%02x", $0) }.joined()
        let base = (path as NSString).lastPathComponent
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
        let prefix = String(base.unicodeScalars.filter { allowed.contains($0) }.prefix(32))
        let safe = prefix.isEmpty ? "document" : prefix
        return "\(safe)_\(h)"
    }

    // MARK: Fingerprints

    // MARK: 重复文件 / 副本清理

    /// 用「文件大小 + 采样指纹」把同一本书的不同目录副本分组。
    /// 每组只保留一个代表文件参与解析；优先已有 manifest 的完整条目。
    static func groupDuplicateFiles(
        _ files: [ScannedFile],
        manifest: [String: RAGManifestEntry],
        force: Bool,
        verifyFingerprint: Bool
    ) -> (unique: [ScannedFile], groups: [DuplicateFileGroup]) {
        struct FingerprintKey: Hashable {
            let size: Int64
            let fingerprint: String
        }

        var grouped: [FingerprintKey: [ScannedFile]] = [:]
        var unique: [ScannedFile] = []
        // 先按文件大小分组：只有大小相同的文件才可能是副本，绝大多数文件
        // 不必读取头部/尾部采样，增量同步时能省掉大量磁盘 IO。
        var sameSizeGroups: [Int64: [ScannedFile]] = [:]

        for file in files {
            guard let signature = fileSignature(file.path) else {
                unique.append(file)
                continue
            }
            sameSizeGroups[signature.size, default: []].append(file)
        }

        for (size, sameSize) in sameSizeGroups {
            if sameSize.count == 1 {
                unique.append(sameSize[0])
                continue
            }
            for file in sameSize {
                // 默认复用 manifest 指纹（mtime + size 已匹配，说明文件未变化）；
                // force / verify_fingerprint 或文件变化时才重新采样，避免每次
                // 增量同步都对同尺寸文件做头部/尾部读取。
                let fingerprint: String
                if !force, !verifyFingerprint,
                   let entry = manifest[file.path],
                   !entry.fingerprint.isEmpty,
                   abs(entry.mtime - (fileSignature(file.path)?.mtime ?? -1)) < 0.001,
                   entry.size == size {
                    fingerprint = entry.fingerprint
                } else {
                    fingerprint = sourceFingerprint(file.path, size: size)
                }
                guard !fingerprint.isEmpty else {
                    unique.append(file)
                    continue
                }
                grouped[FingerprintKey(size: size, fingerprint: fingerprint),
                        default: []].append(file)
            }
        }

        var groups: [DuplicateFileGroup] = []
        for group in grouped.values {
            guard group.count > 1 else {
                if let only = group.first { unique.append(only) }
                continue
            }
            // 采样指纹对 >4MB 文件只读头/中/尾各 64KB：两个不同文件完全可能
            // 在这三段里一致。直接据此判重复会把整本书的向量清掉、内容永久丢失。
            // 只对候选组做全量哈希二次校验（比解析整本 PDF 便宜得多）。
            var verified: [String: [ScannedFile]] = [:]
            var unreadable: [ScannedFile] = []
            for file in group {
                let digest = fullContentHash(file.path)
                if digest.isEmpty {
                    unreadable.append(file)
                } else {
                    verified[digest, default: []].append(file)
                }
            }
            for bucket in verified.values {
                guard bucket.count > 1,
                      let representative = bucket.min(by: {
                          duplicateRank($0, manifest) < duplicateRank($1, manifest)
                      }) else {
                    unique.append(contentsOf: bucket)
                    continue
                }
                unique.append(representative)
                groups.append(DuplicateFileGroup(
                    representative: representative,
                    duplicates: bucket.filter { $0.path != representative.path }))
            }
            // 无法读取的一律当作独立文件：不能因「无法证明相同」而删内容。
            unique.append(contentsOf: unreadable)
        }

        unique.sort {
            $0.relativePath.localizedStandardCompare($1.relativePath) == .orderedAscending
        }
        groups.sort {
            $0.representative.relativePath.localizedStandardCompare(
                $1.representative.relativePath) == .orderedAscending
        }
        return (unique, groups)
    }

    /// 代表文件优先：完整完成 > 已有 manifest > 路径字典序。
    private static func duplicateRank(
        _ file: ScannedFile,
        _ manifest: [String: RAGManifestEntry]
    ) -> (Int, Int, String) {
        let entry = manifest[file.path]
        return (entry?.complete == true ? 0 : 1,
                entry == nil ? 1 : 0,
                file.relativePath)
    }

    /// 同步完成后清理重复来源：
    /// - 原始指纹相同且代表文件完整成功时，清掉其它副本；
    /// - 正文 content hash 相同的来源只保留一个，删除其余向量/摘要缓存。
    private static func deduplicateByContentHash(
        manifestStore: ManifestStore,
        duplicateGroups: [DuplicateFileGroup],
        existingSources: Set<String>,
        signatureHash: String,
        store: VectorStore?,
        colbertReader: ColBERTReaderService?,
        markdownDir: String,
        knowledgeBase: String,
        log: @escaping (String) -> Void
    ) -> Int {
        let finalManifest = manifestStore.load()
        var removeSet = Set<String>()
        var tombstoneCanonical: [String: String] = [:]

        // 原始指纹相同的副本：代表文件完整成功时，清掉其它副本已入库的旧向量。
        for group in duplicateGroups {
            guard let representative = finalManifest[group.representative.path],
                  representative.complete == true,
                  (representative.chunkCount ?? 0) > 0 else { continue }
            for file in group.duplicates
            where finalManifest[file.path] != nil
                || (try? Self.chunkCount(source: file.path, store: store,
                                         colbert: colbertReader)) ?? 0 > 0 {
                removeSet.insert(file.path)
            }
        }

        // 正文 content hash 相同的来源只保留一个；其余来源写 tombstone，
        // 下次增量同步直接跳过，不再重复解析。
        var byDigest: [String: [(source: String, entry: RAGManifestEntry)]] = [:]
        for (source, entry) in finalManifest
        where !entry.digest.isEmpty && entry.duplicateOf == nil && !removeSet.contains(source) {
            byDigest[entry.digest, default: []].append((source, entry))
        }
        for group in byDigest.values where group.count > 1 {
            let ordered = group.sorted { lhs, rhs in
                let leftComplete = lhs.entry.complete == true
                let rightComplete = rhs.entry.complete == true
                if leftComplete != rightComplete { return leftComplete }
                let leftExisting = existingSources.contains(lhs.source)
                let rightExisting = existingSources.contains(rhs.source)
                if leftExisting != rightExisting { return leftExisting }
                return lhs.source.localizedStandardCompare(rhs.source) == .orderedAscending
            }
            let canonical = ordered[0].source
            for item in ordered.dropFirst() {
                tombstoneCanonical[item.source] = canonical
            }
        }

        guard !removeSet.isEmpty || !tombstoneCanonical.isEmpty else { return 0 }

        // 核心切片删除失败的来源不从 manifest 移除/写 tombstone，留待下次同步重试；
        // 否则残留切片会永久留在库里，且因 tombstone 跳过再无清理机会。
        var removedOK = Set<String>()
        for source in removeSet.sorted() {
            let entry = finalManifest[source]
            guard removeIndexedSource(source: source, entry: entry, store: store,
                                      colbertReader: colbertReader,
                                      markdownDir: markdownDir,
                                      knowledgeBase: knowledgeBase) else { continue }
            removedOK.insert(source)
            let name = entry?.docName
                ?? relativeSourcePath(source, knowledgeBase: knowledgeBase)
            log("RAG: 去重移除副本 \(name)")
        }

        var tombstones: [String: RAGManifestEntry] = [:]
        for (source, canonical) in tombstoneCanonical {
            guard let entry = finalManifest[source] else { continue }
            guard removeIndexedSource(source: source, entry: entry, store: store,
                                      colbertReader: colbertReader,
                                      markdownDir: markdownDir,
                                      knowledgeBase: knowledgeBase) else { continue }
            var marker = entry
            marker.duplicateOf = canonical
            marker.chunkCount = 0
            marker.complete = false
            marker.ingestSignature = signatureHash
            marker.mdPath = ""
            tombstones[source] = marker
            let keepName = finalManifest[canonical]?.docName ?? canonical
            log("RAG: 去重移除副本 \(entry.docName)，保留 \(keepName)")
        }
        manifestStore.merge(updated: tombstones, removed: removedOK)
        return removedOK.count + tombstones.count
    }

    /// 清理一个来源的切片与附属记录。返回「核心切片是否删除成功」：
    /// colbert/向量切片删除失败时不能写 tombstone 或从 manifest 移除，否则下次同步
    /// 会跳过该来源，残留切片永久留在库里继续参与检索且再无机会清理。
    /// documents 记录与 md 缓存属附属数据，失败可容忍（下次 upsertDocument 覆盖）。
    @discardableResult
    private static func removeIndexedSource(
        source: String,
        entry: RAGManifestEntry?,
        store: VectorStore?,
        colbertReader: ColBERTReaderService?,
        markdownDir: String,
        knowledgeBase: String
    ) -> Bool {
        let coreDeleted: Bool
        if let colbertReader {
            do {
                _ = try colbertReader.delete(source: source)
                coreDeleted = true
            } catch {
                AgentLog.warning("RAG: 清理 colbert 切片失败（\(source)）："
                    + error.localizedDescription)
                coreDeleted = false
            }
        } else if let store {
            do {
                _ = try store.deleteBySource(source)
                coreDeleted = true
            } catch {
                AgentLog.warning("RAG: 清理向量切片失败（\(source)）："
                    + error.localizedDescription)
                coreDeleted = false
            }
        } else {
            // 没有核心存储可删（不应发生）；视作成功，避免误留孤儿 manifest。
            coreDeleted = true
        }
        let mdPath = entry?.mdPath
            ?? cacheMarkdownPath(for: source, markdownDir: markdownDir,
                                knowledgeBase: knowledgeBase)
        let docName = entry?.docName
            ?? relativeSourcePath(source, knowledgeBase: knowledgeBase)
        try? store?.deleteDocumentByMdPath(mdPath)
        try? store?.deleteDocument(docName: docName)
        if !mdPath.isEmpty {
            try? FileManager.default.removeItem(atPath: mdPath)
        }
        return coreDeleted
    }

    /// 检索阅读模式用 colbert 库计数，普通模式用向量库计数。
    /// colbert 分支失败上抛：调用方必须区分「真 0 条」与「库读取失败」，
    /// 否则瞬时错误会被当成 0 条，触发误清理/误重建/误重做。
    private static func chunkCount(source: String, store: VectorStore?,
                                   colbert: ColBERTReaderService?) throws -> Int {
        if let colbert { return try colbert.chunkCount(source: source) }
        return store?.chunkCount(source: source) ?? 0
    }

    private static func relativeSourcePath(_ source: String,
                                           knowledgeBase: String) -> String {
        source.hasPrefix(knowledgeBase)
            ? String(source.dropFirst(knowledgeBase.count))
                .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            : (source as NSString).lastPathComponent
    }

    struct FileSignature {
        var mtime: Double
        var size: Int64
    }

    static func fileSignature(_ path: String) -> FileSignature? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
              let size = attrs[.size] as? NSNumber else { return nil }
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        return FileSignature(mtime: mtime, size: size.int64Value)
    }

    /// 正文内容哈希：128 位（SHA256 前 16 字节）。正文去重用它分组，32 位时
    /// 约 6.5 万篇即有 3% 碰撞概率、会误删不同文档；扩到 128 位后碰撞可忽略。
    /// 兼容旧库：旧记录存 8 位短哈希，长度不同只会被当成新内容触发一次重算，
    /// 不会误判为相同（去重分组按完整字符串精确匹配）。
    static func contentHash(_ text: String) -> String {
        let digest = SHA256.hash(data: Data(text.utf8))
        return digest.prefix(16).map { String(format: "%02x", $0) }.joined()
    }

    static func fileSizeText(_ path: String) -> String {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
              let size = attrs[.size] as? NSNumber else { return "大小未知" }
        return ByteCountFormatter.string(fromByteCount: size.int64Value, countStyle: .file)
    }

    static func elapsedText(_ start: Date) -> String {
        String(format: "%.1fs", Date().timeIntervalSince(start))
    }

    static func stageText(_ stage: String) -> String {
        switch stage {
        case "text": return "文本层"
        case "render": return "页面渲染"
        case "ocr": return "OCR"
        default: return stage
        }
    }

    /// 解析器写入的分阶段耗时：文本层 / 渲染 / Vision OCR / Ovis OCR。
    static func parseTimingText(_ metadata: [String: String]) -> String {
        let fields: [(key: String, name: String)] = [
            ("timing_text", "文本层"),
            ("timing_render", "渲染"),
            ("timing_vision", "Vision"),
            ("timing_ocr", "OCR"),
        ]
        var parts: [String] = []
        for field in fields {
            guard let raw = metadata[field.key],
                  let value = Double(raw), value >= 0.05 else { continue }
            parts.append("\(field.name) \(String(format: "%.1fs", value))")
        }
        return parts.joined(separator: " / ")
    }

    /// 原始文件指纹：≤4MB 全量；大文件取头/中/尾各 64KB。
    static func sourceFingerprint(_ path: String, size: Int64? = nil) -> String {
        let fm = FileManager.default
        let total: Int64
        if let size {
            total = size
        } else if let attrs = try? fm.attributesOfItem(atPath: path),
                  let number = attrs[.size] as? NSNumber {
            total = number.int64Value
        } else {
            return ""
        }
        guard let handle = FileHandle(forReadingAtPath: path) else { return "" }
        defer { try? handle.close() }
        var hasher = SHA256()
        hasher.update(data: Data(String(total).utf8))
        let sample = 64 * 1024
        do {
            if total <= 4 * 1024 * 1024 {
                while let data = try handle.read(upToCount: 1 << 20), !data.isEmpty {
                    hasher.update(data: data)
                }
            } else {
                hasher.update(data: try handle.read(upToCount: sample) ?? Data())
                try handle.seek(toOffset: UInt64(max(0, total / 2 - Int64(sample / 2))))
                hasher.update(data: try handle.read(upToCount: sample) ?? Data())
                try handle.seek(toOffset: UInt64(max(0, total - Int64(sample))))
                hasher.update(data: try handle.read(upToCount: sample) ?? Data())
            }
        } catch {
            return ""
        }
        return hasher.finalize().prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    /// 全量内容哈希：只用于重复文件候选组的二次校验（见 `groupDuplicateFiles`）。
    /// 流式读取，失败返回空串，调用方必须按「无法证明相同」保守处理。
    static func fullContentHash(_ path: String) -> String {
        guard let handle = FileHandle(forReadingAtPath: path) else { return "" }
        defer { try? handle.close() }
        var hasher = SHA256()
        do {
            while let data = try handle.read(upToCount: 1 << 20), !data.isEmpty {
                hasher.update(data: data)
            }
        } catch {
            return ""
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
