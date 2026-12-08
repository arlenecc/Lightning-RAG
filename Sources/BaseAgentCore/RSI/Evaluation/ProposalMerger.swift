import Foundation

// MARK: - 提案合并器（SPAR 九阶段⑧ 合并/落版本）
// 把本周期验收通过的提案合并为单一新版本：
// ① 文件级冲突检测（同一路径被多个提案编辑即拒绝，不做顺序覆盖语义）；
// ② HarnessComponents.applyEdits 落不可变版本目录（先校验 staging 再落盘）；
// ③ lineage 追加 accepted 节点 + 更新 components current 链接；
// ④ 落合并记录（含合并 manifest 预测并集，供下一周期 PredictionBackchecker 回验）。
// dryRun 时只生成版本目录（内容寻址，天然去重），不落链接/谱系/记录。

public enum MergeError: Error, CustomStringConvertible {
    case emptyProposals
    case conflict(String)

    public var description: String {
        switch self {
        case .emptyProposals: return "MergeError: 无提案可合并"
        case .conflict(let m): return "MergeError: \(m)"
        }
    }
}

public final class ProposalMerger: Sendable {

    /// 合并记录（落 proposals/merge_cycle_%04d.json，供回验与审计）。
    public struct MergeRecord: Codable, Sendable {
        public var cycle: Int
        public var version: String
        public var parent: String
        public var proposalIds: [String]
        /// 合并 manifest：各提案预测的并集（下一周期回验契约）。
        public var manifest: Manifest

        public init(cycle: Int, version: String, parent: String,
                    proposalIds: [String], manifest: Manifest) {
            self.cycle = cycle
            self.version = version
            self.parent = parent
            self.proposalIds = proposalIds
            self.manifest = manifest
        }
    }

    private let components: HarnessComponents
    private let lineage: Lineage
    private let root: URL

    public init(components: HarnessComponents, lineage: Lineage,
                root: URL = RSIWorkspace.root) {
        self.components = components
        self.lineage = lineage
        self.root = root
    }

    private var proposalsDir: URL {
        root.appendingPathComponent("proposals", isDirectory: true)
    }

    @discardableResult
    public func merge(_ proposals: [Proposal],
                      decisions: [String: AcceptanceDecision],
                      cycle: Int,
                      surface: EditableSurface = .phaseOne,
                      dryRun: Bool = false) throws -> MergeRecord {
        guard !proposals.isEmpty else { throw MergeError.emptyProposals }

        // ① 文件级冲突检测。
        var owners: [String: String] = [:]
        for proposal in proposals {
            for edit in proposal.edits {
                if let owner = owners[edit.filePath], owner != proposal.proposalId {
                    throw MergeError.conflict(
                        "\(edit.filePath) 同时被 \(owner) 与 \(proposal.proposalId) 编辑")
                }
                owners[edit.filePath] = proposal.proposalId
            }
        }

        // ② 应用编辑：从当前版本复制出新版本目录，校验后落盘。
        let parent = try components.currentVersion()
        let edits = proposals.flatMap(\.edits)
        let newVersion = try components.applyEdits(edits, from: parent, surface: surface)

        // 合并 manifest（预测并集；去重排序保证确定性）。
        let merged = Manifest(
            failurePattern: proposals.map { $0.manifest.failurePattern }
                .filter { !$0.isEmpty }.joined(separator: "；"),
            predictedFixes: Array(Set(proposals.flatMap { $0.manifest.predictedFixes })).sorted(),
            predictedRegressions: Array(Set(proposals.flatMap { $0.manifest.predictedRegressions })).sorted())

        let record = MergeRecord(cycle: cycle, version: newVersion, parent: parent,
                                 proposalIds: proposals.map(\.proposalId),
                                 manifest: merged)

        guard !dryRun else { return record }

        // ③ 谱系节点：合并版本未整体评测，delta 取各提案验收决策的均值（诚实近似）。
        let ds = record.proposalIds.compactMap { decisions[$0] }
        let deltaIn = ds.isEmpty ? 0 : ds.map(\.deltaIn).reduce(0, +) / Double(ds.count)
        let deltaOut = ds.isEmpty ? 0 : ds.map(\.deltaOut).reduce(0, +) / Double(ds.count)
        try lineage.append(LineageNode(version: newVersion, parent: parent, cycle: cycle,
                                       appliedProposals: record.proposalIds,
                                       deltaIn: deltaIn, deltaOut: deltaOut,
                                       decision: "accepted",
                                       timestamp: Self.timestamp()))
        try components.updateCurrentLink(to: newVersion)

        // ④ 合并记录。
        try persist(record)
        return record
    }

    private func persist(_ record: MergeRecord) throws {
        try FileManager.default.createDirectory(at: proposalsDir,
                                                withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let name = String(format: "merge_cycle_%04d.json", record.cycle)
        try encoder.encode(record).write(to: proposalsDir.appendingPathComponent(name),
                                         options: .atomic)
    }

    private static func timestamp() -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: Date())
    }
}
