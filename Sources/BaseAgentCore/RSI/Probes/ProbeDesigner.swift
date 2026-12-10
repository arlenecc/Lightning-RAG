import Foundation

// MARK: - 探针设计师（SPAR §1.1 / §7 probe_designer，九阶段①，角色 A）
// 依据上一周期失败签名（定向）与领域简报（新颖）设计探针任务规格。
// 产出自包含任务规格（不含解法与检查方式），经确定性后置校验后注册。
// 新颖探针按 novelHoldoutRatio 确定性划入 held-out（前 floor(n×ratio) 个）。

public final class ProbeDesigner: Sendable {
    private let session: RoleSession

    public init(session: RoleSession) {
        self.session = session
    }

    // MARK: Wire DTO

    struct WireProbe: Decodable {
        var probeId: String
        var tier: String
        var domain: String
        var taskSpec: String
        var successCriteria: [String]
        var expectedArtifacts: [String]
        var targetSignature: String?
    }

    /// 设计探针：nTargeted 个定向（绑定已有签名）+ nNovel 个新颖。
    /// 新颖探针以 historyThemes（用户真实历史主题）为选题锚点，素材为空时
    /// 才回落到领域简报自由覆盖。两者合计为 0 时不调用 LLM。
    public func design(signatures: [FailureSignature], existing: [ProbeStatus],
                       domainBrief: String, nTargeted: Int, nNovel: Int,
                       budget: ProbeBudget, cycle: Int,
                       novelHoldoutRatio: Double = 0.5,
                       historyThemes: [String] = []) async throws -> [ProbeSpec] {
        let nT = max(nTargeted, 0)
        let nN = max(nNovel, 0)
        guard nT + nN > 0 else { return [] }

        let weakness = signatures.isEmpty ? "（无）"
            : signatures.map {
                "[\($0.signatureId)] \($0.m)（\($0.c)；建议 \($0.suggestedScope.rawValue)）"
            }.joined(separator: "\n")
        let existingNames = existing.isEmpty ? "（无）"
            : existing.map { "\($0.probeId)（\($0.tier.rawValue)）" }
                .joined(separator: ", ")
        let themes = historyThemes.isEmpty ? "（无）"
            : historyThemes.enumerated().map { "\($0.offset + 1). \($0.element)" }
                .joined(separator: "\n")

        let context = ContextBundle(items: [
            "domain_brief": domainBrief.isEmpty ? "通用自主 agent 办公/工程任务" : domainBrief,
            "history_themes": themes,
            "weakness_summaries": weakness,
            "existing_probe_names": existingNames,
            "max_turns": "\(budget.maxTurns)",
            "max_seconds": "\(budget.maxSeconds)",
            "max_tool_calls": "\(budget.maxToolCalls)",
            "n_targeted": "\(nT)",
            "n_novel": "\(nN)",
        ])
        let raw = try await session.run(template: RolePrompts.probeDesigner,
                                        context: context)
        guard let data = SessionOutput.jsonArrayData(from: raw) else {
            throw ProbeDesignError.unparseable
        }
        // 逐元素宽松解码：整批解码是「一个元素字段缺失/类型不符 ⇒ 整批归零」。
        // 实测 9 轮里有 3 轮（cycle 5/6/7）因单个坏元素导致整周期无新探针，
        // 定向探针（复现已知弱点的唯一来源）从此缺席，提案只能靠固定探针的
        // 失败硬猜。坏元素跳过即可，好元素照常落账。
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let elements = (try? JSONSerialization.jsonObject(with: data)) as? [[String: Any]] ?? []
        var wire: [WireProbe] = []
        for element in elements {
            guard let elementData = try? JSONSerialization.data(withJSONObject: element),
                  let probe = try? decoder.decode(WireProbe.self, from: elementData) else {
                continue
            }
            wire.append(probe)
        }
        return Self.validate(wire, signatures: signatures, existing: existing,
                             nTargeted: nT, nNovel: nN, budget: budget,
                             cycle: cycle, novelHoldoutRatio: novelHoldoutRatio)
    }

    // MARK: 确定性后置校验

    static func validate(_ wire: [WireProbe], signatures: [FailureSignature],
                         existing: [ProbeStatus], nTargeted: Int, nNovel: Int,
                         budget: ProbeBudget, cycle: Int,
                         novelHoldoutRatio: Double) -> [ProbeSpec] {
        let signatureIds = Set(signatures.map(\.signatureId))
        let existingIds = Set(existing.map(\.probeId))
        var seen = Set<String>()
        var targeted: [ProbeSpec] = []
        var novel: [ProbeSpec] = []

        for w in wire {
            guard let tier = ProbeTier(rawValue: w.tier) else { continue }
            guard seen.insert(w.probeId).inserted, !existingIds.contains(w.probeId) else {
                continue   // 重复 id（本次或已注册）丢弃
            }
            let task = w.taskSpec.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !task.isEmpty, !w.successCriteria.isEmpty,
                  !w.expectedArtifacts.isEmpty else { continue }
            guard w.expectedArtifacts.allSatisfy({ Self.validArtifactPath($0) }) else {
                continue
            }
            switch tier {
            case .targeted:
                // 定向探针必须绑定一个已存在的失败签名。
                guard let sig = w.targetSignature, signatureIds.contains(sig) else {
                    continue
                }
                targeted.append(ProbeSpec(
                    probeId: w.probeId, tier: tier, domain: w.domain,
                    taskSpec: task, successCriteria: w.successCriteria,
                    expectedArtifacts: w.expectedArtifacts, budget: budget,
                    targetSignature: sig, createdCycle: cycle))
            case .novel:
                // 新颖探针不得绑定签名。
                guard w.targetSignature == nil else { continue }
                novel.append(ProbeSpec(
                    probeId: w.probeId, tier: tier, domain: w.domain,
                    taskSpec: task, successCriteria: w.successCriteria,
                    expectedArtifacts: w.expectedArtifacts, budget: budget,
                    createdCycle: cycle))
            case .fixed:
                continue   // 设计师不得产 fixed（冻结探针由固定库维护）
            }
        }
        // 截断到请求数量（LLM 可能多产）。
        let limitedTargeted = Array(targeted.prefix(nTargeted))
        var limitedNovel = Array(novel.prefix(nNovel))
        // 新颖探针 holdout 分配：前 floor(n×ratio) 个确定性划入 held-out。
        let holdoutCount = Int(Double(limitedNovel.count) * novelHoldoutRatio)
        for i in limitedNovel.indices where i < holdoutCount {
            limitedNovel[i].holdout = true
        }
        return limitedTargeted + limitedNovel
    }

    private static func validArtifactPath(_ path: String) -> Bool {
        !path.isEmpty && !path.hasPrefix("/") && !path.contains("..")
    }
}

public enum ProbeDesignError: Error, CustomStringConvertible {
    case unparseable

    public var description: String {
        switch self {
        case .unparseable: return "ProbeDesignError: 探针设计输出无法解析为 JSON 数组"
        }
    }
}
