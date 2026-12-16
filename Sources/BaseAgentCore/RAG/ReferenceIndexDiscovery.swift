import Foundation

/// 自动发现的附加参考索引分区。
///
/// 与配置里的 KnowledgeZone 不同：它不由源目录派生路径，而是直接指向
/// `<workspace>/rag_data/` 下已经存在的索引文件夹（例如从其它机器拷贝过来的）。
/// 只参与检索，不参与同步、回填、图谱/维基构建，也不写入用户配置。
public struct ReferenceIndexDescriptor: Sendable, Equatable {
    /// 联合检索里的分区标识，固定 `ref:` 前缀，避免与用户分区 id 冲突。
    public let id: String
    /// 展示名：文件夹名（保留原机器上的源目录名与路径哈希，便于辨认来源）。
    public let name: String
    public let ragDir: String
    public let isColbert: Bool
    public let chunkCount: Int

    public init(id: String, name: String, ragDir: String, isColbert: Bool, chunkCount: Int) {
        self.id = id
        self.name = name
        self.ragDir = ragDir
        self.isColbert = isColbert
        self.chunkCount = chunkCount
    }
}

/// 扫描工作目录的 rag_data 子目录，识别其中可直接用于检索的完整索引分区。
public enum ReferenceIndexDiscovery {
    /// - Parameters:
    ///   - workspace: 当前工作目录（索引根目录为 `<workspace>/rag_data`）。
    ///   - excluding: 当前应用已在使用的 ragDir，避免把自有分区当成附加分区导入。
    public static func scan(workspace: String, excluding: Set<String>) -> [ReferenceIndexDescriptor] {
        let root = (workspace as NSString).appendingPathComponent("rag_data")
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: root) else {
            return []
        }
        let normalizedExcluded = Set(excluding.map {
            URL(fileURLWithPath: $0).standardizedFileURL.path
        })
        var result: [ReferenceIndexDescriptor] = []
        for name in names.sorted() {
            guard !name.hasPrefix(".") else { continue }
            let path = (root as NSString).appendingPathComponent(name)
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory),
                  isDirectory.boolValue else { continue }
            let standardized = URL(fileURLWithPath: path).standardizedFileURL.path
            guard !normalizedExcluded.contains(standardized),
                  let descriptor = inspect(directory: standardized) else { continue }
            result.append(descriptor)
        }
        return result
    }

    /// 只读校验；全程不创建表、不写 meta，避免「探测」本身改动被导入的库。
    private static func inspect(directory: String) -> ReferenceIndexDescriptor? {
        let fm = FileManager.default
        let indexDB = (directory as NSString).appendingPathComponent("index.sqlite")
        let vectorManifest = (directory as NSString).appendingPathComponent("manifest.json")
        let colbertManifest = (directory as NSString).appendingPathComponent("manifest-colbert.json")

        let isColbert: Bool
        if fm.fileExists(atPath: vectorManifest) {
            isColbert = false
        } else if fm.fileExists(atPath: colbertManifest),
                  fm.fileExists(atPath: (directory as NSString).appendingPathComponent("colbert.db")) {
            isColbert = true
        } else {
            // 没有 manifest 的目录（临时目录、模型目录、旧版残留）不当作分区。
            return nil
        }
        guard fm.fileExists(atPath: indexDB),
              let db = try? SQLiteDatabase(path: indexDB, readOnly: true) else { return nil }
        defer { db.close() }

        func hasTable(_ name: String) -> Bool {
            guard let rows = try? db.query(
                "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name = ?",
                [.text(name)]) else { return false }
            return !rows.isEmpty
        }
        guard hasTable("meta"), hasTable("chunks"), hasTable("chunks_fts"),
              hasTable(VectorStore.pendingTable) else { return nil }
        // 极速模式的主向量表可能为空（只用 colbert.db）；向量模式必须能查到向量。
        if !isColbert,
           !hasTable(VectorStore.vectorTable),
           !hasTable("\(VectorStore.vectorTable)_rowids") { return nil }
        guard (try? db.scalar("SELECT 1 FROM chunks LIMIT 1").intValue) != nil else {
            return nil
        }
        if isColbert {
            guard let cdb = try? SQLiteDatabase(
                path: (directory as NSString).appendingPathComponent("colbert.db"),
                readOnly: true) else { return nil }
            defer { cdb.close() }
            guard let rows = try? cdb.query(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'document'"),
                  !rows.isEmpty,
                  (try? cdb.scalar("SELECT 1 FROM document LIMIT 1").intValue) != nil else {
                return nil
            }
        } else {
            // 指纹元数据缺失的库无法判定 embedding 是否匹配，导入后检索会失败。
            guard (try? db.scalar(
                "SELECT value FROM meta WHERE key = ?",
                [.text(VectorStore.fingerprintKey)]).stringValue) != nil,
                  (try? db.scalar(
                    "SELECT value FROM meta WHERE key = ?",
                    [.text(VectorStore.dimensionKey)]).stringValue) != nil else {
                return nil
            }
        }
        let chunks = VectorStore.readStoredCount(db, key: VectorStore.chunkCountKey) ?? 0
        return ReferenceIndexDescriptor(
            id: "ref:" + (directory as NSString).lastPathComponent,
            name: (directory as NSString).lastPathComponent,
            ragDir: directory,
            isColbert: isColbert,
            chunkCount: chunks)
    }
}

/// 线程安全地持有当前已导入的参考引擎。Agent 在检索路径上读快照，
/// App 侧在后台扫描到目录变化时整体替换；被移除的引擎在锁外关闭。
public final class ReferenceIndexRegistry: @unchecked Sendable {
    public struct Entry: Sendable {
        public let zone: KnowledgeZone
        public let engine: RAGEngine
        public init(zone: KnowledgeZone, engine: RAGEngine) {
            self.zone = zone
            self.engine = engine
        }
    }

    private let lock = NSLock()
    private var entries: [String: Entry] = [:]

    public init() {}

    deinit {
        lock.lock()
        let all = Array(entries.values)
        entries.removeAll()
        lock.unlock()
        for entry in all { entry.engine.close() }
    }

    public func snapshot() -> [Entry] {
        lock.lock(); defer { lock.unlock() }
        return Array(entries.values)
    }

    public func zones() -> [KnowledgeZone] {
        snapshot().map(\.zone)
    }

    public func engine(for zoneID: String) -> RAGEngine? {
        lock.lock(); defer { lock.unlock() }
        return entries[zoneID]?.engine
    }

    /// 已被参考分区占用的 ragDir，供下一次扫描做排除。
    public func ragDirs() -> Set<String> {
        Set(snapshot().map(\.engine.ragDir))
    }

    /// 整体替换；未变化的引擎（按 ragDir 判定）保留，避免目录轮询期间
    /// 反复关闭正在被检索使用的实例。
    public func replace(with newEntries: [Entry]) {
        let map = Dictionary(uniqueKeysWithValues: newEntries.map { ($0.zone.id, $0) })
        lock.lock()
        let old = entries
        entries = map
        lock.unlock()
        let retained = Set(newEntries.map(\.engine.ragDir))
        for entry in old.values where !retained.contains(entry.engine.ragDir) {
            entry.engine.close()
        }
    }

    public func closeAll() {
        lock.lock()
        let all = Array(entries.values)
        entries.removeAll()
        lock.unlock()
        for entry in all { entry.engine.close() }
    }
}
