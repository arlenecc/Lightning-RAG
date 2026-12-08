import Foundation

// MARK: - 探针注册表（held-in / held-out 分账 + 饱和退役）
// 固定探针的规格与 fixtures 冻结在 probes_fixed/（FrozenAnchorGuard 保护）；
// 本注册表只保存「动态状态」：层级、holdout 标记、饱和连胜、退役、创建周期。
// held-out 探针对提案者永不可见，只作纵向基线与回归哨兵。

public struct ProbeStatus: Codable, Sendable, Equatable {
    public var probeId: String
    public var tier: ProbeTier
    public var holdout: Bool
    /// 连续 100% 通过的周期数；≥ saturationCycles 且非 held-out ⇒ 退役。
    public var saturationStreak: Int
    public var retired: Bool
    public var createdCycle: Int

    public init(probeId: String, tier: ProbeTier, holdout: Bool = false,
                saturationStreak: Int = 0, retired: Bool = false,
                createdCycle: Int = 0) {
        self.probeId = probeId
        self.tier = tier
        self.holdout = holdout
        self.saturationStreak = saturationStreak
        self.retired = retired
        self.createdCycle = createdCycle
    }
}

public final class ProbeRegistry: Sendable {
    private let root: URL
    private let fileManager: FileManager

    private var registryFile: URL {
        root.appendingPathComponent("ledger/probe_registry.json")
    }

    public init(root: URL = RSIWorkspace.root) {
        self.root = root
        self.fileManager = FileManager.default
    }

    // MARK: 读取

    public func all() throws -> [ProbeStatus] {
        guard fileManager.fileExists(atPath: registryFile.path),
              let data = try? Data(contentsOf: registryFile) else {
            return []
        }
        return (try? JSONDecoder().decode([ProbeStatus].self, from: data)) ?? []
    }

    /// 活跃探针（未退役）。
    public func active() throws -> [ProbeStatus] {
        try all().filter { !$0.retired }
    }

    /// 对提案者可见的探针（活跃且非 held-out）。
    public func visible() throws -> [ProbeStatus] {
        try active().filter { !$0.holdout }
    }

    /// held-out 探针（回归哨兵）。
    public func heldOut() throws -> [ProbeStatus] {
        try active().filter(\.holdout)
    }

    public func status(of probeId: String) throws -> ProbeStatus? {
        try all().first { $0.probeId == probeId }
    }

    // MARK: 写入

    public func register(_ status: ProbeStatus) throws {
        var list = try all()
        list.removeAll { $0.probeId == status.probeId }
        list.append(status)
        try persist(list)
    }

    public func register(_ spec: ProbeSpec) throws {
        try register(ProbeStatus(probeId: spec.probeId, tier: spec.tier,
                                 holdout: spec.holdout,
                                 createdCycle: spec.createdCycle))
    }

    /// 更新一轮评测后的饱和状态：通过 ⇒ 连胜+1；否则清零。
    /// 返回是否触发退役（需由上层从 active 探针集中移除参与评测）。
    public func recordOutcome(probeId: String, passed: Bool,
                              saturationCycles: Int) throws -> Bool {
        guard var status = try status(of: probeId) else { return false }
        status.saturationStreak = passed ? status.saturationStreak + 1 : 0
        if !status.holdout, status.saturationStreak >= max(saturationCycles, 1) {
            status.retired = true
        }
        try register(status)
        return status.retired
    }

    private func persist(_ list: [ProbeStatus]) throws {
        try fileManager.createDirectory(at: registryFile.deletingLastPathComponent(),
                                        withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        try encoder.encode(list.sorted { $0.probeId < $1.probeId })
            .write(to: registryFile, options: .atomic)
    }
}
