import Foundation

// MARK: - 经验库（SPAR §9 reflection/library.py，九阶段⑧）
// 存储与检索跨周期经验：upsert / 按 cue 形状检索 / 触发记账 / GC / 晋升进基座。
// 落盘：library/index.json（结构化条目）+ library/EXPERIENCE.md（人读汇总）。
// 检索用确定性字符 bigram 重叠评分（纯 Swift，无外部依赖）；
// GC 按「未触发天数」折算（天 → 周期：minCycleIntervalMinutes）。

public final class ExperienceLibrary: Sendable {
    private let root: URL
    private let gcUnusedDays: Int
    private let minCycleIntervalMinutes: Int
    private let components: HarnessComponents?
    private let lineage: Lineage?

    public init(root: URL = RSIWorkspace.root,
                config: SPARConfig = .default,
                components: HarnessComponents? = nil,
                lineage: Lineage? = nil) {
        self.root = root
        self.gcUnusedDays = config.library.gcUnusedDays
        self.minCycleIntervalMinutes = max(config.idle.minCycleIntervalMinutes, 1)
        self.components = components
        self.lineage = lineage
    }

    private var indexFile: URL {
        root.appendingPathComponent("library/index.json")
    }

    private var experienceFile: URL {
        root.appendingPathComponent("library/EXPERIENCE.md")
    }

    // MARK: 读取

    public func all() throws -> [ExperienceEntry] {
        guard FileManager.default.fileExists(atPath: indexFile.path),
              let data = try? Data(contentsOf: indexFile) else {
            return []
        }
        return (try? JSONDecoder().decode([ExperienceEntry].self, from: data)) ?? []
    }

    /// 按 cue 形状检索 top-k（字符 bigram 重叠评分，确定性）。
    public func query(cue: String, topK: Int = 3) throws -> [ExperienceEntry] {
        let cueGrams = Self.bigrams(of: cue)
        guard !cueGrams.isEmpty else { return [] }
        return try all()
            .map { entry -> (ExperienceEntry, Double) in
                let entryGrams = Self.bigrams(of: entry.cue)
                let overlap = entryGrams.intersection(cueGrams).count
                let union = entryGrams.union(cueGrams).count
                let score = union > 0 ? Double(overlap) / Double(union) : 0
                return (entry, score)
            }
            .filter { $0.1 > 0 }
            .sorted { $0.1 > $1.1 }
            .prefix(max(topK, 0))
            .map(\.0)
    }

    // MARK: 写入

    public func upsert(_ entry: ExperienceEntry) throws {
        var list = try all()
        if let idx = list.firstIndex(where: { $0.entryId == entry.entryId }) {
            list[idx] = entry
        } else {
            list.append(entry)
        }
        try persist(list)
    }

    /// 触发记账：gain 为本次触发带来的净收益增量（可为负）。
    public func recordTrigger(entryId: String, cycle: Int, gain: Double) throws {
        var list = try all()
        guard let idx = list.firstIndex(where: { $0.entryId == entryId }) else { return }
        list[idx].lastTriggeredCycle = cycle
        list[idx].netGain += gain
        try persist(list)
    }

    /// GC：未触发天数超过 gcUnusedDays 且 netGain ≤ 0 的条目删除，返回删除 id 列表。
    @discardableResult
    public func gc(currentCycle: Int) throws -> [String] {
        var list = try all()
        let removed = list.filter { entry in
            let idleCycles = max(currentCycle - entry.lastTriggeredCycle, 0)
            let idleDays = Double(idleCycles) * Double(minCycleIntervalMinutes) / (24.0 * 60.0)
            return idleDays > Double(gcUnusedDays) && entry.netGain <= 0
        }.map(\.entryId)
        list.removeAll { removed.contains($0.entryId) }
        try persist(list)
        return removed
    }

    /// 晋升进基座：INV 类组件（C1–C5、C7）且净收益 ≥ threshold 的经验
    /// 写入 C3 LongTermMEMORY.md（新版本 + 谱系节点 + current 链接）。
    /// 返回是否晋升。DOM/情境类（C6/C8）保持按需组件，不晋升。
    @discardableResult
    public func promoteToBase(_ entry: ExperienceEntry, threshold: Double,
                              cycle: Int) throws -> Bool {
        guard entry.netGain >= threshold, Self.isINVComponent(entry.component) else {
            return false
        }
        guard let components, let lineage else { return false }

        let parent = try components.currentVersion()
        var memory = try components.readFile("LongTermMEMORY.md", version: parent)
        if !memory.hasSuffix("\n") { memory += "\n" }
        memory += """
        \n## RSI 经验（周期 \(cycle) 晋升，\(entry.confidence.rawValue) 置信度）
        - 触发情境：\(entry.cue)
        - 操作：\(entry.lesson)
        - 证据：\(entry.evidence.joined(separator: "；"))
        """
        let edit = HarnessEdit(component: .c3Memory,
                               filePath: "LongTermMEMORY.md", op: .modify,
                               diff: "晋升经验 \(entry.entryId)",
                               content: memory)
        let newVersion = try components.applyEdits([edit], from: parent)
        try lineage.append(LineageNode(version: newVersion, parent: parent, cycle: cycle,
                                       appliedProposals: [],
                                       deltaIn: entry.netGain, deltaOut: 0,
                                       decision: "promoted",
                                       timestamp: Self.timestamp()))
        try components.updateCurrentLink(to: newVersion)
        return true
    }

    /// INV 组件 = agent 如何工作（流程/工具/完成度）；C6 skills / C8 plugin 为 DOM。
    static func isINVComponent(_ component: String) -> Bool {
        let dom: Set<String> = ["skills", "plugin"]
        let first = component.split(separator: "/").first.map(String.init) ?? component
        return !dom.contains(first)
    }

    // MARK: 持久化

    private func persist(_ list: [ExperienceEntry]) throws {
        let dir = indexFile.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(list.sorted { $0.entryId < $1.entryId })
            .write(to: indexFile, options: .atomic)
        try rebuildMarkdown(list)
    }

    /// EXPERIENCE.md：人读汇总（cue → lesson）。
    private func rebuildMarkdown(_ list: [ExperienceEntry]) throws {
        var md = "# RSI 经验库\n\n"
        if list.isEmpty {
            md += "（空）\n"
        }
        for entry in list.sorted(by: { $0.entryId < $1.entryId }) {
            md += """
            ## \(entry.entryId)（\(entry.confidence.rawValue)，净收益 \(String(format: "%.3f", entry.netGain))）

            - 触发：\(entry.cue)
            - 操作：\(entry.lesson)
            - 组件：\(entry.component)

            """
        }
        try md.data(using: .utf8)!.write(to: experienceFile, options: .atomic)
    }

    // MARK: 工具

    /// 字符 bigram 集合（中英文皆可用；跨空白不连缀）。
    static func bigrams(of text: String) -> Set<String> {
        let chars = Array(text.lowercased())
        var grams: Set<String> = []
        guard chars.count >= 2 else { return grams }
        for i in 0..<(chars.count - 1) {
            let a = chars[i], b = chars[i + 1]
            if a.isWhitespace || b.isWhitespace { continue }
            grams.insert("\(a)\(b)")
        }
        return grams
    }

    private static func timestamp() -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: Date())
    }
}
