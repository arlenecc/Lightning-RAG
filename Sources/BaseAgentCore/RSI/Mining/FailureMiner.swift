import Foundation

// MARK: - 失败挖掘者（角色 D）
// 对应 SPAR §6：失败轨迹 → 会话 D 聚类 → (c, q, m) 失败签名。
// LLM 只做聚类；本层做确定性后置校验：support≥2、三元组非空、去重合并、
// representative_moments 必须可定位到真实轨迹（§1.4 硬性禁止 2 的机器执行）。
// 结果落 signatures/（每周期一个 JSON），供提案者与周期报告审计。

public final class FailureMiner: Sendable {
    /// 单次挖掘送入角色会话的硬预算。每侧最多 16 条轨迹，
    /// 失败侧 18k 字符 / 通过侧 6k 字符，超出即按确定性顺序丢弃末尾轨迹。
    public static let maxTrajectoriesPerSide = 16
    public static let maxFailedDigestChars = 18_000
    public static let maxPassingDigestChars = 6_000

    private let session: RoleSession
    private let signaturesRoot: URL

    public init(session: RoleSession, root: URL = RSIWorkspace.root) {
        self.session = session
        self.signaturesRoot = root.appendingPathComponent("signatures", isDirectory: true)
    }

    // MARK: 挖掘

    /// 挖掘失败签名：取失败轨迹 → 会话 D 聚类 → 确定性过滤与排序 → 落盘。
    /// 无失败轨迹时直接返回空（不调用 LLM）。
    public func mine(_ trajectories: [Trajectory], cycle: Int) async throws -> [FailureSignature] {
        let orderedFailed = trajectories.filter { !$0.passed }.sorted { lhs, rhs in
            if lhs.check.score != rhs.check.score { return lhs.check.score < rhs.check.score }
            if lhs.probeId != rhs.probeId { return lhs.probeId < rhs.probeId }
            return lhs.rep < rhs.rep
        }
        let failed = Array(orderedFailed.prefix(Self.maxTrajectoriesPerSide))
        guard !failed.isEmpty else { return [] }
        let orderedPassing = trajectories.filter(\.passed).sorted { lhs, rhs in
            if lhs.check.score != rhs.check.score { return lhs.check.score > rhs.check.score }
            if lhs.probeId != rhs.probeId { return lhs.probeId < rhs.probeId }
            return lhs.rep < rhs.rep
        }
        let passing = Array(orderedPassing.prefix(Self.maxTrajectoriesPerSide))

        let context = ContextBundle(items: [
            "failed_trajectories": try Self.digestJSON(
                failed, maxChars: Self.maxFailedDigestChars),
            "passing_trajectories": try Self.digestJSON(
                passing, maxChars: Self.maxPassingDigestChars),
        ])
        let raw = try await session.run(template: RolePrompts.miner, context: context)

        let signatures = try Self.parse(raw).validated(against: failed)
        if !signatures.isEmpty {
            try persist(signatures, cycle: cycle)
        }
        return signatures
    }

    /// 组装证据包：只含证据（模式 + 轨迹时刻 + 通过行为），不含任何修复指示。
    public func buildEvidenceBundle(signatures: [FailureSignature],
                                    harnessVersion: String,
                                    passingBehaviors: [String] = []) -> EvidenceBundle {
        EvidenceBundle(harnessVersion: harnessVersion,
                       signatures: signatures,
                       passingBehaviors: passingBehaviors)
    }

    // MARK: 确定性后置校验

    private static func parse(_ raw: String) throws -> [FailureSignature] {
        guard let data = SessionOutput.jsonArrayData(from: raw) else {
            return []
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let wire = try decoder.decode([WireSignature].self, from: data)
        return wire.compactMap(Self.toDomain)
    }

    /// 线格式 → 域类型；三元组任一为空、support<2、scope 非法 ⇒ 丢弃。
    private static func toDomain(_ w: WireSignature) -> FailureSignature? {
        let c = w.c.trimmingCharacters(in: .whitespacesAndNewlines)
        let q = w.q.trimmingCharacters(in: .whitespacesAndNewlines)
        let m = w.m.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !c.isEmpty, !q.isEmpty, !m.isEmpty, w.support >= 2,
              let scope = Scope(rawValue: w.suggestedScope.uppercased()) else {
            return nil
        }
        return FailureSignature(
            signatureId: w.signatureId,
            c: c, q: q, m: m,
            support: w.support,
            representativeMoments: w.representativeMoments.compactMap(WireMoment.toDomain),
            actionable: w.actionable,
            suggestedScope: scope)
    }

    // MARK: 落盘

    private func persist(_ signatures: [FailureSignature], cycle: Int) throws {
        try FileManager.default.createDirectory(at: signaturesRoot,
                                                withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(signatures)
        let file = signaturesRoot.appendingPathComponent(
            String(format: "signatures_cycle_%04d.json", cycle))
        try data.write(to: file, options: .atomic)
    }
}

// MARK: - 轨迹摘要（挖掘输入的紧凑投影）

private struct ToolCallDigest: Codable {
    var step: Int
    var name: String
    var success: Bool
    var error: String
    var output: String
}

private struct TrajectoryDigest: Codable {
    var probeId: String
    var harnessVersion: String
    var rep: Int
    var exit: String
    var steps: Int
    var elapsedSec: Double
    var failedAssertions: [String]
    var score: Double
    var toolCalls: [ToolCallDigest]

    init(_ t: Trajectory) {
        self.probeId = t.probeId
        self.harnessVersion = t.harnessVersion
        self.rep = t.rep
        self.exit = t.terminalState.exit
        self.steps = t.terminalState.steps
        self.elapsedSec = t.terminalState.elapsedSec
        self.failedAssertions = t.check.reasons
        self.score = t.check.score
        self.toolCalls = t.toolCalls.prefix(12).enumerated().map { index, call in
            ToolCallDigest(step: index,
                           name: call.name,
                           success: call.success,
                           error: String(call.error.prefix(160)),
                           output: String(call.output.prefix(240)))
        }
    }

    init(probeId: String, harnessVersion: String, rep: Int, exit: String,
         steps: Int, elapsedSec: Double, failedAssertions: [String], score: Double,
         toolCalls: [ToolCallDigest]) {
        self.probeId = probeId
        self.harnessVersion = harnessVersion
        self.rep = rep
        self.exit = exit
        self.steps = steps
        self.elapsedSec = elapsedSec
        self.failedAssertions = failedAssertions
        self.score = score
        self.toolCalls = toolCalls
    }

    /// 超出总预算时作为最后一条写入，保证 JSON 仍可解析且截断可见。
    static func truncationMarker(dropped: Int) -> TrajectoryDigest {
        TrajectoryDigest(
            probeId: "__rsi_digest_truncated__",
            harnessVersion: "budget",
            rep: 0,
            exit: "truncated",
            steps: dropped,
            elapsedSec: 0,
            failedAssertions: ["已按确定性顺序丢弃 \(dropped) 条轨迹以控制挖掘 prompt 预算"],
            score: 0,
            toolCalls: [])
    }
}

// MARK: - 线格式 DTO（LLM 输出）

private struct WireSignature: Codable {
    var signatureId: String
    var c: String
    var q: String
    var m: String
    var support: Int
    var representativeMoments: [WireMoment]
    var actionable: Bool
    var suggestedScope: String
}

/// 兼容两种时刻格式：{probe_id, step, description} 与
/// {probe_id, moment: "step N: 具体描述"}（§1.4 输出示例）。
private struct WireMoment: Codable {
    var probeId: String
    var step: Int?
    var description: String?
    var moment: String?

    static func toDomain(_ w: WireMoment) -> TraceMoment? {
        guard !w.probeId.isEmpty else { return nil }
        if let step = w.step {
            return TraceMoment(probeId: w.probeId, step: step,
                               description: w.description ?? "")
        }
        if let moment = w.moment {
            return parseMoment(probeId: w.probeId, text: moment)
        }
        return nil
    }

    /// 解析 "step N: 具体描述"（大小写不敏感；无 step 前缀则 step=0）。
    private static func parseMoment(probeId: String, text: String) -> TraceMoment {
        let lowered = text.lowercased()
        if let range = lowered.range(of: "step"),
           let colon = lowered[range.upperBound...].firstIndex(of: ":") {
            let numberText = lowered[range.upperBound..<colon]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if let step = Int(numberText) {
                let descStart = text.index(after: colon)
                let desc = text[descStart...].trimmingCharacters(in: .whitespacesAndNewlines)
                return TraceMoment(probeId: probeId, step: step, description: desc)
            }
        }
        return TraceMoment(probeId: probeId, step: 0,
                           description: text.trimmingCharacters(in: .whitespacesAndNewlines))
    }
}

// MARK: - 聚类结果校验（machine-enforced 的 §1.4 规则）

private struct ValidatedSignatures {
    let list: [FailureSignature]
}

extension FailureMiner {
    /// 逐条累加并在超预算时丢弃末尾轨迹，避免 60 条轨迹 × 多条工具输出
    /// 组合成 80k+ token 的挖掘 prompt。输出始终是合法 JSON 数组。
    static func digestJSON(_ trajectories: [Trajectory], maxChars: Int) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var selected: [TrajectoryDigest] = []
        var dropped = 0
        // 为截断标记预留空间，保证追加标记后仍不越界。
        let reserve = String(decoding: try encoder.encode(
            [TrajectoryDigest.truncationMarker(dropped: 0)]), as: UTF8.self).count
        let effectiveMax = max(1_000, maxChars - reserve)
        for trajectory in trajectories {
            selected.append(TrajectoryDigest(trajectory))
            let text = String(decoding: try encoder.encode(selected), as: UTF8.self)
            if text.count > effectiveMax {
                selected.removeLast()
                dropped += 1
            }
        }
        if dropped > 0 { selected.append(.truncationMarker(dropped: dropped)) }
        return String(decoding: try encoder.encode(selected), as: UTF8.self)
    }
}

private extension Array where Element == FailureSignature {
    /// 确定性后置校验：support 上界、去重合并（同 (c,q,m) 归并）、
    /// representative_moments 可定位过滤、排序（actionable 优先，support 次之）。
    func validated(against failed: [Trajectory]) -> [FailureSignature] {
        let locatable = Set(failed.map(\.probeId))
        var merged: [String: FailureSignature] = [:]
        for sig in self {
            let moments = sig.representativeMoments.filter { locatable.contains($0.probeId) }
            let key = [sig.c, sig.q, sig.m].joined(separator: "\u{1F}")
            if var existing = merged[key] {
                existing.support = Swift.max(existing.support,
                                             Swift.min(sig.support, failed.count))
                existing.actionable = existing.actionable || sig.actionable
                existing.representativeMoments.append(contentsOf: moments)
                merged[key] = existing
            } else {
                var s = sig
                s.support = Swift.min(s.support, failed.count)
                s.representativeMoments = moments
                merged[key] = s
            }
        }
        return merged.values
            .filter { $0.support >= 2 }
            .sorted {
                if $0.actionable != $1.actionable { return $0.actionable }
                return $0.support > $1.support
            }
    }
}
