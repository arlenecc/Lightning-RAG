import Foundation

// MARK: - Manifest 校验（SPAR §7 proposing/manifest.py）
// predicted_fixes / predicted_regressions 必须是已注册的探针 id，
// 且禁止引用 held-out 探针（提案者不可见回归哨兵）。

public struct ManifestValidation: Sendable, Equatable {
    public var ok: Bool
    public var reason: String

    public init(ok: Bool, reason: String) {
        self.ok = ok
        self.reason = reason
    }
}

public enum ManifestValidator {
    /// 校验 manifest 的预测清单。任一预测引用未注册探针 ⇒ 不通过；
    /// 引用 held-out 探针 ⇒ 不通过（§1.5 硬性禁止 4：不可见验收与 held-out）。
    public static func validate(_ manifest: Manifest,
                                registry: ProbeRegistry) throws -> ManifestValidation {
        let known = Set(try registry.all().map(\.probeId))
        for (kind, ids) in [("predicted_fixes", manifest.predictedFixes),
                            ("predicted_regressions", manifest.predictedRegressions)] {
            for id in ids {
                guard known.contains(id) else {
                    return ManifestValidation(ok: false,
                                              reason: "\(kind) 引用未注册探针 \(id)")
                }
                guard let status = try registry.status(of: id), !status.holdout else {
                    return ManifestValidation(ok: false,
                                              reason: "\(kind) 引用 held-out 探针 \(id)")
                }
            }
        }
        guard !manifest.failurePattern
            .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return ManifestValidation(ok: false, reason: "failure_pattern 为空")
        }
        return ManifestValidation(ok: true, reason: "")
    }
}
