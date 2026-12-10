import Foundation

// MARK: - Manifest 校验（SPAR §7 proposing/manifest.py）
// predicted_fixes / predicted_regressions 必须是已注册的探针 id，
// 且禁止引用 held-out 探针（提案者不可见回归哨兵）。
//
// 归一化而非整份拒绝：本地小模型经常把预测写成「p-001: 修改检查逻辑」这类
// 带说明的条目，或干脆写成中文动作描述。9 轮实测里 8 个提案全部因
// 「predicted_fixes 引用未注册探针」被整份丢弃，评测阶段一次都没跑过 ——
// 格式瑕疵把真实证据与编辑一起枪毙了。现在改为：
//   ① 从条目里抽出已注册的探针 id（"p-001: xxx" → "p-001"）；
//   ② 完全无法定位的条目剔除并记入 dropped（审计留痕），不否决提案；
//   ③ 引用 held-out 探针仍然硬拒绝（§1.5 硬性禁止 4，不可让步）。
// 预测清单变弱的后果由回验承担：predictedFixes 为空 ⇒ undetermined，
// 既不宣称已兑现，也不自动 keep。

public struct ManifestValidation: Sendable, Equatable {
    public var ok: Bool
    public var reason: String
    /// 归一化后的 manifest（无法定位的预测已剔除）；不通过时为 nil。
    public var normalized: Manifest?
    /// 被剔除的原始预测条目（"predicted_fixes: 添加目录存在检查"）。
    public var dropped: [String]

    public init(ok: Bool, reason: String, normalized: Manifest? = nil,
                dropped: [String] = []) {
        self.ok = ok
        self.reason = reason
        self.normalized = normalized
        self.dropped = dropped
    }
}

public enum ManifestValidator {
    /// 校验 manifest 的预测清单。
    /// - 引用 held-out 探针 ⇒ 不通过（硬性禁止）；
    /// - failure_pattern 为空 ⇒ 不通过（预测契约不成立）；
    /// - 无法定位到已注册探针的预测条目 ⇒ 剔除并记入 dropped，提案照常通过。
    public static func validate(_ manifest: Manifest,
                                registry: ProbeRegistry) throws -> ManifestValidation {
        let known = Set(try registry.all().map(\.probeId))
        var dropped: [String] = []
        var fixes: [String] = []
        var regressions: [String] = []

        for (kind, ids) in [("predicted_fixes", manifest.predictedFixes),
                            ("predicted_regressions", manifest.predictedRegressions)] {
            for raw in ids {
                let resolved = resolve(raw, known: known)
                guard !resolved.isEmpty else {
                    dropped.append("\(kind): \(raw)")
                    continue
                }
                for id in resolved {
                    guard let status = try registry.status(of: id), !status.holdout else {
                        return ManifestValidation(
                            ok: false,
                            reason: "\(kind) 引用 held-out 探针 \(id)")
                    }
                }
                var sink = kind == "predicted_fixes" ? fixes : regressions
                for id in resolved where !sink.contains(id) { sink.append(id) }
                if kind == "predicted_fixes" { fixes = sink } else { regressions = sink }
            }
        }
        guard !manifest.failurePattern
            .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return ManifestValidation(ok: false, reason: "failure_pattern 为空")
        }
        let normalized = Manifest(failurePattern: manifest.failurePattern,
                                  predictedFixes: fixes,
                                  predictedRegressions: regressions)
        let reason = dropped.isEmpty
            ? ""
            : "已剔除无法定位的预测 \(dropped.count) 条（\(dropped.joined(separator: "；"))）"
        return ManifestValidation(ok: true, reason: reason,
                                  normalized: normalized, dropped: dropped)
    }

    /// 从一条预测文本里抽出已注册的探针 id。
    /// 整条恰好是已知 id ⇒ 原样返回；否则按「字母数字/连字符/下划线/点」切词，
    /// 只保留命中注册表的词（"p-001: 修改检查逻辑" → ["p-001"]）。
    static func resolve(_ raw: String, known: Set<String>) -> [String] {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        if known.contains(trimmed) { return [trimmed] }
        var out: [String] = []
        var token = ""
        func flush() {
            defer { token = "" }
            guard !token.isEmpty else { return }
            // 容忍句末标点：p-001. / p-001: / (p-001)
            var candidate = token
            while let last = candidate.last, ".:,;)（(、".contains(last) {
                candidate.removeLast()
            }
            if known.contains(candidate), !out.contains(candidate) {
                out.append(candidate)
            }
        }
        for ch in trimmed {
            if ch.isLetter || ch.isNumber || ch == "-" || ch == "_" || ch == "." {
                token.append(ch)
            } else {
                flush()
            }
        }
        flush()
        return out
    }
}
