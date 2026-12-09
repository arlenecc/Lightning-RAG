import Foundation

// MARK: - 版本谱系（只追加、可回退）
// 每次合并/回滚/晋升都落一个 LineageNode。current 指针指向最新节点；
// 回滚 = 追加一个 decision=rolled_back 的新节点并把指针指向父版本。

public final class Lineage: Sendable {
    private let root: URL
    private let fileManager: FileManager
    private let anchorGuard: FrozenAnchorGuard

    private var lineageFile: URL {
        root.appendingPathComponent("lineage/history.jsonl")
    }

    private var currentFile: URL {
        root.appendingPathComponent("lineage/current")
    }

    public init(root: URL = RSIWorkspace.root, anchorGuard: FrozenAnchorGuard? = nil) {
        self.root = root
        self.fileManager = FileManager.default
        self.anchorGuard = anchorGuard ?? FrozenAnchorGuard(root: root)
    }

    // MARK: 读取

    /// 全部节点（旧→新）。
    public func history() throws -> [LineageNode] {
        guard fileManager.fileExists(atPath: lineageFile.path),
              let data = try? Data(contentsOf: lineageFile) else {
            return []
        }
        let lines = String(decoding: data, as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: true)
        let decoder = JSONDecoder()
        return lines.compactMap { try? decoder.decode(LineageNode.self, from: Data($0.utf8)) }
    }

    /// 当前节点；空谱系返回 nil。
    public func current() throws -> LineageNode? {
        guard let version = try? String(contentsOf: currentFile, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines),
              !version.isEmpty else {
            return nil
        }
        return try history().last { $0.version == version }
    }

    /// 当前版本号；空谱系返回 nil。
    public func currentVersion() -> String? {
        try? String(contentsOf: currentFile, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: 追加

    /// 追加节点并更新 current 指针（原子写 + 串行队列防并发交错）。
    public func append(_ node: LineageNode) throws {
        // 谱系自身是 lineage/ 的受信任所有者：只放行这两个固定文件，
        // 其它受保护路径仍由冻结锚守卫拒绝。
        try anchorGuard.assertSanctionedWrite("lineage/history.jsonl",
                                               sanctioned: ["lineage/history.jsonl"])
        try anchorGuard.assertSanctionedWrite("lineage/current",
                                               sanctioned: ["lineage/current"])
        try Self.queue.sync {
            try self.fileManager.createDirectory(at: self.lineageFile.deletingLastPathComponent(),
                                                 withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            let line = try encoder.encode(node)
            var data = line
            data.append(0x0A)
            let handle: FileHandle
            if self.fileManager.fileExists(atPath: self.lineageFile.path) {
                handle = try FileHandle(forWritingTo: self.lineageFile)
            } else {
                self.fileManager.createFile(atPath: self.lineageFile.path, contents: nil)
                handle = try FileHandle(forWritingTo: self.lineageFile)
            }
            try handle.seekToEnd()
            try handle.write(contentsOf: data)
            try handle.close()
            try node.version.data(using: .utf8)!.write(to: self.currentFile,
                                                       options: .atomic)
        }
    }

    private static let queue = DispatchQueue(label: "base-agent.rsi.lineage")

    // MARK: 回滚

    /// 回滚到指定版本：追加 rolled_back 节点，current 指回目标版本。
    @discardableResult
    public func rollback(to version: String, cycle: Int,
                         reason: String) throws -> LineageNode {
        guard let target = try history().first(where: { $0.version == version }) else {
            throw LineageError.versionNotFound(version)
        }
        let node = LineageNode(
            version: version,
            parent: try currentVersion(),
            cycle: cycle,
            appliedProposals: [],
            deltaIn: 0, deltaOut: 0,
            decision: "rolled_back",
            timestamp: Self.timestamp())
        try append(node)
        return node
    }

    /// 启动一致性校验：current 必须指向历史中的节点；除首节点外 parent 必须存在。
    /// append 与 current 链接分两步落盘，进程中断后由本校验暴露不一致。
    public func validateIntegrity() throws {
        let all = try history()
        guard !all.isEmpty else { return }
        guard let current = try currentVersion(), !current.isEmpty else {
            throw LineageError.inconsistent("历史非空但 current 指针缺失")
        }
        var seen: Set<String> = []
        for (index, node) in all.enumerated() {
            if index > 0 {
                guard let parent = node.parent, seen.contains(parent) else {
                    throw LineageError.inconsistent("节点 \(node.version) 的父节点缺失")
                }
            }
            seen.insert(node.version)
        }
        if !seen.contains(current) {
            throw LineageError.inconsistent("current 指向未知版本 \(current)")
        }
    }

    /// 指定版本及其祖先链。
    public func ancestry(of version: String) throws -> [LineageNode] {
        let all = try history()
        guard let start = all.first(where: { $0.version == version }) else { return [] }
        var chain: [LineageNode] = [start]
        var parent = start.parent
        var guardCount = 0
        while let p = parent, guardCount < all.count {
            guard let node = all.first(where: { $0.version == p }) else { break }
            chain.append(node)
            parent = node.parent
            guardCount += 1
        }
        return chain.reversed()
    }

    private static func timestamp() -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: Date())
    }
}

public enum LineageError: Error, CustomStringConvertible {
    case versionNotFound(String)
    case inconsistent(String)

    public var description: String {
        switch self {
        case .versionNotFound(let v): return "LineageError: 版本 v\(v) 不存在"
        case .inconsistent(let m): return "LineageError: 谱系不一致：\(m)"
        }
    }
}
