import Foundation

// MARK: - 经验反思者（SPAR §9 reflection/reflector.py，九阶段⑧，角色 F）
// 阅读一个改进周期的完整记录（基线 harness、被验收编辑、基线与候选的执行
// 轨迹对比），产出两类结果：
// ① 逐编辑归因 verdicts（helped / hurt / no_observed_effect / confounded）；
// ② 至多一条可迁移经验（cue/lesson/component/evidence/confidence），
//    无可靠对比则返回 nil（NO_ENTRY）。
// 隔离策略：reflector 看不到动机/预测/评分；只看组件文本、编辑 diff 与
// 通过/失败布尔结果。输出解析后做确定性后置校验（同 miner/proposer 模式）。

public final class ExperienceReflector: Sendable {
    private let session: RoleSession
    private let components: HarnessComponents
    private let maxTrajectoryChars: Int

    public init(session: RoleSession, components: HarnessComponents,
                maxTrajectoryChars: Int = 4000) {
        self.session = session
        self.components = components
        self.maxTrajectoryChars = maxTrajectoryChars
    }

    // MARK: Wire DTO

    private struct WireVerdict: Decodable {
        var component: String
        var proposal: String
        var change: String
        var observed: String
        var verdict: String
    }

    private struct WireExperience: Decodable {
        var cue: String
        var lesson: String
        var component: String
        var evidence: [String]
        var confidence: String
    }

    private struct WireOutput: Decodable {
        var edits: [WireVerdict]
        var experience: WireExperience?
    }

    // MARK: 反思

    /// 反思一个周期的验收结果。
    /// - Parameters:
    ///   - baseVersion: 基线版本号。
    ///   - accepted: 本周期验收通过的提案。
    ///   - baseSuite: 基线评测套件（本周期第②阶段前对当前版本的评测）。
    ///   - candSuites: proposalId -> 该提案候选版本的评测套件。
    ///   - priorVerdicts: 上一周期相关 verdict（可选，模板要求注入）。
    ///   - cycle: 当前周期号（经验条目的 createdCycle）。
    public func reflect(baseVersion: String, accepted: [Proposal],
                        baseSuite: SuiteResult,
                        candSuites: [String: SuiteResult],
                        priorVerdicts: [Verdict] = [],
                        cycle: Int) async throws
        -> (verdicts: [Verdict], experience: ExperienceEntry?) {
        guard !accepted.isEmpty else { return ([], nil) }

        let context = try buildContext(baseVersion: baseVersion, accepted: accepted,
                                       baseSuite: baseSuite, candSuites: candSuites,
                                       priorVerdicts: priorVerdicts)
        let template = RolePrompts.reflector + Self.outputFormat
        let raw = try await session.run(template: template, context: context)

        // NO_ENTRY：无经验可沉淀（verdicts 仍可解析）。
        if SessionOutput.stripFences(raw).contains("NO_ENTRY") {
            guard let data = SessionOutput.jsonObjectData(from: raw),
                  let wire = try? JSONDecoder().decode(WireOutput.self, from: data) else {
                return ([], nil)
            }
            let verdicts = Self.validate(wire.edits, accepted: accepted)
            return (verdicts, nil)
        }

        guard let data = SessionOutput.jsonObjectData(from: raw),
              let wire = try? JSONDecoder().decode(WireOutput.self, from: data) else {
            throw ReflectionError.unparseable
        }

        let verdicts = Self.validate(wire.edits, accepted: accepted)
        guard let exp = wire.experience,
              let entry = Self.makeEntry(exp, cycle: cycle) else {
            return (verdicts, nil)
        }
        return (verdicts, entry)
    }

    // MARK: 上下文渲染（隔离键：base_harness / candidate_diffs / candidate_results / prior_verdicts）

    private func buildContext(baseVersion: String, accepted: [Proposal],
                              baseSuite: SuiteResult,
                              candSuites: [String: SuiteResult],
                              priorVerdicts: [Verdict]) throws -> ContextBundle {
        var base = "harness 版本 v\(baseVersion) 组件树：\n"
        for file in try components.listFiles(version: baseVersion) {
            let content = (try? components.readFile(file, version: baseVersion)) ?? ""
            let trimmed = content.count > maxTrajectoryChars
                ? String(content.prefix(maxTrajectoryChars)) + "…" : content
            base += "\n### \(file)\n\(trimmed)\n"
        }

        var diffs = ""
        for p in accepted {
            for e in p.edits {
                diffs += "- [\(p.proposalId)] \(e.component.rawValue)/\(e.filePath) "
                    + "\(e.op.rawValue)：\(e.diff)\n"
                    + "  内容：\((e.content ?? "").prefix(maxTrajectoryChars))\n"
            }
        }

        // 只给布尔通过/失败与行为分叉，不给分数（隔离策略 forbidden: scores）。
        var results = ""
        for p in accepted {
            results += "\n## 提案 \(p.proposalId)\n"
            results += outcomeLines(base: baseSuite, cand: candSuites[p.proposalId])
        }

        var prior = "（无）"
        if !priorVerdicts.isEmpty {
            prior = priorVerdicts.map {
                "[\($0.proposalId)] \($0.component) \($0.verdict.rawValue)：\($0.observed)"
            }.joined(separator: "\n")
        }

        return ContextBundle(items: [
            "base_harness": base,
            "candidate_diffs": diffs.isEmpty ? "（无）" : diffs,
            "candidate_results": results.isEmpty ? "（无）" : results,
            "prior_verdicts": prior,
        ])
    }

    private func outcomeLines(base: SuiteResult, cand: SuiteResult?) -> String {
        guard let cand else { return "- 候选未评测（异常）\n" }
        var lines = ""
        for probeId in Set(base.trajectories.map(\.probeId)).sorted() {
            let basePass = base.probePassed(probeId)
            let candPass = cand.probePassed(probeId)
            if basePass == candPass { continue }   // 只列行为分叉
            lines += "- 探针 \(probeId)：基线 \(basePass ? "过" : "挂")"
                + " → 候选 \(candPass ? "过" : "挂")\n"
        }
        return lines.isEmpty ? "- 无行为分叉（探针结果与基线一致）\n" : lines
    }

    // MARK: 确定性后置校验

    private static func validate(_ wire: [WireVerdict],
                                 accepted: [Proposal]) -> [Verdict] {
        let proposalIds = Set(accepted.map(\.proposalId))
        let validKinds = Set(VerdictKind.allCases.map(\.rawValue))
        var seen = Set<String>()
        var verdicts: [Verdict] = []
        for w in wire {
            guard let kind = VerdictKind(rawValue: w.verdict), validKinds.contains(w.verdict) else {
                continue
            }
            guard proposalIds.contains(w.proposal), !w.change.isEmpty, !w.observed.isEmpty else {
                continue
            }
            let key = "\(w.proposal)|\(w.component)"
            guard seen.insert(key).inserted else { continue }   // 同组件同提案去重
            verdicts.append(Verdict(proposalId: w.proposal, component: w.component,
                                    change: w.change, observed: w.observed,
                                    verdict: kind))
        }
        return verdicts
    }

    private static func makeEntry(_ exp: WireExperience, cycle: Int) -> ExperienceEntry? {
        guard !exp.cue.trimmingCharacters(in: .whitespaces).isEmpty,
              !exp.lesson.trimmingCharacters(in: .whitespaces).isEmpty,
              !exp.component.trimmingCharacters(in: .whitespaces).isEmpty,
              let confidence = Confidence(rawValue: exp.confidence) else {
            return nil
        }
        return ExperienceEntry(
            entryId: "exp-\(UUID().uuidString.prefix(8))",
            cue: exp.cue, lesson: exp.lesson, component: exp.component,
            evidence: exp.evidence.filter { !$0.isEmpty },
            confidence: confidence, createdCycle: cycle)
    }

    /// 模板原文之外追加的输出格式（与 checkerWriter 的适配说明同做法）。
    private static let outputFormat = """

    # 输出格式（必须遵守）
    输出一个 JSON 对象（不要用代码围栏之外的内容）：
    {
      "edits": [
        {"component": "C1..C8", "proposal": "ep-xxxx", "change": "该编辑实际改了什么",
         "observed": "执行中产生的可观察差异及在何处看到", "verdict": "helped|hurt|no_observed_effect|confounded"}
      ],
      "experience": {"cue": "...", "lesson": "...", "component": "...",
                     "evidence": ["..."], "confidence": "high|medium|low"}
    }
    若 <edits> 不足以支撑任何经验，experience 填 null 并在输出末尾单独写一行 NO_ENTRY。
    """
}

public enum ReflectionError: Error, CustomStringConvertible {
    case unparseable

    public var description: String {
        switch self {
        case .unparseable: return "ReflectionError: 反思输出无法解析为 JSON"
        }
    }
}
