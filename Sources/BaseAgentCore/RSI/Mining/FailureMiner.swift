import Foundation

// MARK: - 失败挖掘者（角色 D）
// 对应 SPAR §6：失败轨迹 → 会话 D 聚类 → (c, q, m) 失败签名。
// LLM 只做聚类；本层做确定性后置校验：support≥2、三元组非空、去重合并、
// representative_moments 必须可定位到真实轨迹（§1.4 硬性禁止 2 的机器执行）。
// 结果落 signatures/（每周期一个 JSON），供提案者与周期报告审计。

public final class FailureMiner: Sendable {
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
        let failed = trajectories.filter { !$0.passed }
        guard !failed.isEmpty else { return [] }
        let passing = trajectories.filter(\.passed)

        let context = ContextBundle(items: [
            "failed_trajectories": try Self.digestJSON(failed),
            "passing_trajectories": try Self.digestJSON(passing),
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
        self.toolCalls = t.toolCalls.prefix(60).enumerated().map { index, call in
            ToolCallDigest(step: index,
                           name: call.name,
                           success: call.success,
                           error: String(call.error.prefix(200)),
                           output: String(call.output.prefix(300)))
        }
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

private extension FailureMiner {
    static func digestJSON(_ trajectories: [Trajectory]) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let digests = trajectories.map(TrajectoryDigest.init)
        return String(decoding: try encoder.encode(digests), as: UTF8.self)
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
