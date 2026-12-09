import Foundation

// MARK: - 预测回验门（SPAR §8 evaluation/backcheck.py，九阶段⑥）
// 用下一周期的独立评测证据回验上一周期已验收提案的自我预测（可证伪契约）：
//   predictedFixVerified  ⇔ manifest.predictedFixes 中出现在本周期评测里的
//                           探针全部通过（严格：所有重复执行均通过）；
//   predictedRegressionHit ⇔ manifest.predictedRegressions 中出现在本周期
//                           评测里的探针任一失败；
//   action = rollback ⇔ 回滚开关开启 ∧（回归命中 ∨ 修复未兑现）；
//   action = undetermined ⇔ 本周期没有任何 predictedFixes 证据（空集不得自动 keep）；
//   否则 keep。未出现在本周期评测中的探针（如已饱和退役）视为中性证据。

public final class PredictionBackchecker: Sendable {
    private let components: HarnessComponents
    private let rollbackEnabled: Bool

    public init(components: HarnessComponents, rollbackEnabled: Bool = true) {
        self.components = components
        self.rollbackEnabled = rollbackEnabled
    }

    /// 对上一周期的 (proposalId, manifest) 列表逐一回验。
    public func backcheck(_ manifests: [(proposalId: String, manifest: Manifest)],
                          current: SuiteResult) -> [BackcheckResult] {
        manifests.map { item in
            let m = item.manifest
            let present = { (probeId: String) in
                current.trajectories.contains { $0.probeId == probeId }
            }
            let fixProbes = m.predictedFixes.filter(present)
            let regressionProbes = m.predictedRegressions.filter(present)
            // 空集合不再 vacuously true：没有任何本周期证据时判 undetermined，
            // 既不宣称已兑现，也不自动 keep。
            let fixStatus: BackcheckFixStatus = fixProbes.isEmpty
                ? .undetermined
                : (fixProbes.allSatisfy { current.probePassed($0) } ? .verified : .unfulfilled)
            let fixVerified = fixStatus == .verified
            let regressionHit = regressionProbes.contains { current.probeFailed($0) }
            let definiteFailure = regressionHit || fixStatus == .unfulfilled
            let action = definiteFailure
                ? (rollbackEnabled ? "rollback" : "keep")
                : (fixStatus == .undetermined ? "undetermined" : "keep")
            return BackcheckResult(proposalId: item.proposalId,
                                   predictedFixVerified: fixVerified,
                                   predictedRegressionHit: regressionHit,
                                   action: action, fixStatus: fixStatus)
        }
    }

    /// 回滚：找到最近一个包含任一指定提案的已验收谱系节点，
    /// current 指回其父版本（Lineage.rollback 追加 rolled_back 节点 + 更新
    /// components current 链接）。返回回滚后的当前版本号；
    /// 无匹配节点或开关关闭时返回 nil（不动作）。
    @discardableResult
    public func rollback(proposalIds: [String], cycle: Int,
                         lineage: Lineage) throws -> String? {
        guard rollbackEnabled, !proposalIds.isEmpty else { return nil }
        let history = try lineage.history()
        let target = Set(proposalIds)
        guard let node = history.last(where: {
            $0.decision == "accepted"
                && !Set($0.appliedProposals).isDisjoint(with: target)
        }), let parent = node.parent else {
            return nil
        }
        try lineage.rollback(to: parent, cycle: cycle,
                             reason: "回验失败：提案 \(proposalIds.joined(separator: ",")) 预测未兑现")
        try components.updateCurrentLink(to: parent)
        return parent
    }
}
