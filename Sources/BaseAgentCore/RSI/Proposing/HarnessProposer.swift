import Foundation

// MARK: - Harness 提案者（角色 E）
// 对应 SPAR §7 proposing/proposer.py：INV / DOM 两个隔离会话各产 K/2 个提案，
// 每个提案 = 编辑集合 + manifest 预测 + 轨迹引用。提案只落在可编辑面上；
// 三条作废规则（skill 触发句 / always-on 模板花括号 / 引用脚本必须随提案给出）
// 与硬性禁止（轨迹引用、机制导向）在本层确定性机器执行。
// KEEP_BASE 是合法且被鼓励的答案：证据不足时本层返回空列表。

public final class HarnessProposer: Sendable {
    private let invSession: RoleSession
    private let domSession: RoleSession

    public init(invSession: RoleSession, domSession: RoleSession) {
        self.invSession = invSession
        self.domSession = domSession
    }

    // MARK: 提案入口

    /// INV/DOM 各产 K/2 个提案（奇数 K 时 INV 多一个），过滤无轨迹引用、
    /// 超范围、违反三条作废规则的提案，并按编辑集合去重。
    /// 无证据（无失败签名）或 K≤0 时直接返回空。
    public func propose(bundle: EvidenceBundle, surface: EditableSurface,
                        history: EditHistory, k: Int,
                        libraryHits: [ExperienceEntry] = [],
                        visibleProbeIDs: [String] = [],
                        forbiddenLiterals: [String] = []) async throws -> [Proposal] {
        guard !bundle.signatures.isEmpty, k > 0 else { return [] }
        let invK = (k + 1) / 2
        let domK = k / 2
        var kept: [Proposal] = []
        kept += try await runDimension(.INV, k: invK, bundle: bundle,
                                       surface: surface, history: history,
                                       libraryHits: libraryHits,
                                       visibleProbeIDs: visibleProbeIDs,
                                       forbiddenLiterals: forbiddenLiterals)
        kept += try await runDimension(.DOM, k: domK, bundle: bundle,
                                       surface: surface, history: history,
                                       libraryHits: libraryHits,
                                       visibleProbeIDs: visibleProbeIDs,
                                       forbiddenLiterals: forbiddenLiterals)
        // 同编辑集合的重复提案只留第一个。
        var seen: Set<String> = []
        return kept.filter { seen.insert($0.editKey).inserted }
    }

    // MARK: 单维度提案

    private func runDimension(_ scope: Scope, k: Int, bundle: EvidenceBundle,
                              surface: EditableSurface, history: EditHistory,
                              libraryHits: [ExperienceEntry],
                              visibleProbeIDs: [String],
                              forbiddenLiterals: [String]) async throws -> [Proposal] {
        guard k > 0 else { return [] }
        let session = scope == .INV ? invSession : domSession
        var template = RolePrompts.proposerBase
            .replacingOccurrences(of: "{{DIMENSION}}", with: scope.rawValue)
            + "\n\n"
            + (scope == .INV ? RolePrompts.proposerINV : RolePrompts.proposerDOM)
        // 命中经验时才追加占位段：基础模板保持不变（既有调用方无需提供该键）。
        if !libraryHits.isEmpty {
            template += "\n\n# 相关历史经验（可按情境复用，不得当作验收标准）\n{{library_hits}}"
        }
        var items: [String: String] = [
            "evidence_bundle": try Self.json(bundle),
            "editable_surface": Self.surfaceDescription(surface),
            "passing_behaviors": bundle.passingBehaviors.isEmpty
                ? "（空）" : bundle.passingBehaviors.joined(separator: "\n"),
            "edit_history": history.entries.isEmpty
                ? "（空）" : history.summarize().joined(separator: "\n"),
            "K": String(k),
            // 提案者只能引用活跃且非 held-out 的探针；由编排层从 ProbeRegistry.visible() 注入。
            "visible_probe_ids": visibleProbeIDs.isEmpty
                ? "（无）" : visibleProbeIDs.joined(separator: ", "),
            // 泛化自检清单：只给可见探针的字面量（held-out 探针的产物名不外泄，
            // 那些由 GeneralizationGuard 在确定性门里兜底拒绝）。
            "forbidden_literals": forbiddenLiterals.isEmpty
                ? "（无）" : forbiddenLiterals.joined(separator: "、"),
        ]
        if !libraryHits.isEmpty {
            items["library_hits"] = Self.formatLibraryHits(libraryHits)
        }
        let context = ContextBundle(items: items)
        let raw = try await session.run(template: template, context: context)
        if SessionOutput.isKeepBase(raw) { return [] }
        return try Self.parseProposals(raw, expectedScope: scope)
            .filter { Self.filter($0, bundle: bundle, surface: surface) == nil }
    }

    // MARK: 确定性过滤（机器执行的硬性禁止与作废规则）

    /// 返回丢弃原因；nil = 保留。
    static func filter(_ p: Proposal, bundle: EvidenceBundle,
                       surface: EditableSurface) -> String? {
        // 硬性禁止 1：每个编辑必须引用证据包中的具体轨迹时刻。
        let locatable = Set(bundle.signatures.flatMap {
            $0.representativeMoments.map(\.probeId)
        })
        guard !p.traceCitations.isEmpty else {
            return "提案 \(p.proposalId) 无轨迹引用"
        }
        guard p.traceCitations.allSatisfy({ locatable.contains($0.probeId) }) else {
            return "提案 \(p.proposalId) 轨迹引用不可定位"
        }
        // 可编辑面：组件必须在面内。
        for edit in p.edits {
            do { try surface.validate(edit) }
            catch { return "提案 \(p.proposalId) 越出可编辑面：\(error)" }
        }
        let (ok, reason) = dropInvalid(p)
        return ok ? nil : "提案 \(p.proposalId) 违反作废规则：\(reason)"
    }

    /// 三条作废规则（违反即整体丢弃）+ 组件/路径一致性与形态检查。
    public static func dropInvalid(_ p: Proposal) -> (ok: Bool, reason: String) {
        guard !p.edits.isEmpty else { return (false, "空编辑集") }
        for edit in p.edits {
            // 路径防御 + 组件 ↔ 路径一致性。
            if edit.filePath.hasPrefix("/") || edit.filePath.contains("..") {
                return (false, "非法路径 \(edit.filePath)")
            }
            guard let first = edit.filePath.split(separator: "/").first.map(String.init),
                  let comp = component(forFirstSegment: first),
                  comp == edit.component else {
                return (false, "编辑 \(edit.filePath) 与组件 \(edit.component.rawValue) 不一致")
            }
            // 文件形态（与树校验同构，前置拦截）。
            switch edit.component {
            case .c6Skills:
                guard edit.filePath.hasSuffix("/SKILL.md") else {
                    return (false, "技能必须是 skills/<name>/SKILL.md：\(edit.filePath)")
                }
                if edit.op != .delete, let content = edit.content,
                   !content.contains("---") {
                    return (false, "技能 \(edit.filePath) 缺 frontmatter")
                }
            case .c5SubAgents:
                guard edit.filePath.hasSuffix("/AGENT.md") else {
                    return (false, "子代理必须是 sub_agents/<name>/AGENT.md：\(edit.filePath)")
                }
                if edit.op != .delete, let content = edit.content,
                   content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    return (false, "子代理 \(edit.filePath) 内容为空")
                }
            case .c7Scripts:
                if edit.op != .delete, let content = edit.content,
                   content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    return (false, "脚本 \(edit.filePath) 内容为空")
                }
            default:
                break
            }
            // 作废规则 2：always-on 文本禁止模板花括号。
            if isAlwaysOn(edit.filePath), let content = edit.content,
               content.contains("{{") || content.contains("}}") || content.contains("{%") {
                return (false, "always-on 文本 \(edit.filePath) 含模板花括号")
            }
            // create/modify 必须携带完整新内容。
            if edit.op != .delete, edit.content == nil {
                return (false, "编辑 \(edit.filePath) 缺 content")
            }
        }
        // 作废规则 1：每个 SKILL 必须在 always-on 文本中有一行同名触发句。
        let skillNames = p.edits
            .filter { $0.component == .c6Skills && $0.op != .delete }
            .compactMap { skillName(from: $0.filePath) }
        if !skillNames.isEmpty {
            let alwaysOn = p.edits
                .filter { isAlwaysOn($0.filePath) && $0.op != .delete }
                .compactMap(\.content)
                .joined(separator: "\n")
            for name in skillNames where !alwaysOn.contains(name) {
                return (false, "SKILL \(name) 在 always-on 文本中缺同名触发句")
            }
        }
        // 作废规则 3：引用的每个 script 必须随提案一并给出。
        let referenced = Set(p.edits.compactMap(\.content).flatMap(referencedScripts))
        let provided = Set(p.edits
            .filter { $0.component == .c7Scripts && $0.op != .delete }
            .map(\.filePath))
        for ref in referenced where !provided.contains(ref) {
            return (false, "引用不存在的脚本 \(ref)")
        }
        return (true, "")
    }

    // MARK: 线格式解析

    static func parseProposals(_ raw: String, expectedScope: Scope) throws -> [Proposal] {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        var wire: [WireProposal] = []
        if let data = SessionOutput.jsonArrayData(from: raw) {
            wire = (try? decoder.decode([WireProposal].self, from: data)) ?? []
        }
        if wire.isEmpty, let data = SessionOutput.jsonObjectData(from: raw),
           let single = try? decoder.decode(WireProposal.self, from: data) {
            wire = [single]
        }
        return wire.compactMap { $0.toDomain(expectedScope: expectedScope) }
    }

    // MARK: 工具

    static func component(forFirstSegment segment: String) -> ComponentId? {
        switch segment {
        case "systemprompt.md": return .c1SystemPrompt
        case "guardrails.md": return .c2Guardrails
        case "LongTermMEMORY.md": return .c3Memory
        case "tool_guidance.md": return .c4ToolGuidance
        case "sub_agents": return .c5SubAgents
        case "skills": return .c6Skills
        case "scripts": return .c7Scripts
        case "plugin": return .c8Plugin
        default: return nil
        }
    }

    static func component(fromWire raw: String) -> ComponentId? {
        switch raw.trimmingCharacters(in: .whitespaces).uppercased() {
        case "C1", "SYSTEMPROMPT.MD", "SYSTEMPROMPT": return .c1SystemPrompt
        case "C2", "GUARDRAILS.MD", "GUARDRAILS": return .c2Guardrails
        case "C3", "LONGTERMMEMORY.MD", "LONGTERMMEMORY": return .c3Memory
        case "C4", "TOOL_GUIDANCE.MD", "TOOL_GUIDANCE": return .c4ToolGuidance
        case "C5", "SUB_AGENTS", "SUBAGENTS": return .c5SubAgents
        case "C6", "SKILLS", "SKILL": return .c6Skills
        case "C7", "SCRIPTS", "SCRIPT": return .c7Scripts
        case "C8", "PLUGIN": return .c8Plugin
        default: return nil
        }
    }

    static func isAlwaysOn(_ filePath: String) -> Bool {
        filePath.hasPrefix("plugin/")
            || HarnessComponents.componentFiles.values.contains(filePath)
    }

    static func skillName(from filePath: String) -> String? {
        let parts = filePath.split(separator: "/")
        guard parts.count >= 3, parts.first == "skills",
              parts.last == "SKILL.md" else { return nil }
        return parts.dropFirst().dropLast().joined(separator: "/")
    }

    /// 扫描内容中的 scripts/<name> 引用（无正则依赖）。
    static func referencedScripts(in content: String) -> [String] {
        var refs: [String] = []
        var search = Substring(content)
        while let range = search.range(of: "scripts/") {
            let after = search[range.upperBound...]
            var name = ""
            for ch in after {
                if ch.isLetter || ch.isNumber || ch == "_" || ch == "." || ch == "-" {
                    name.append(ch)
                } else {
                    break
                }
            }
            if !name.isEmpty { refs.append("scripts/" + name) }
            search = after
        }
        return refs
    }

    static func json(_ bundle: EvidenceBundle) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return String(decoding: try encoder.encode(bundle), as: UTF8.self)
    }

    /// 经验命中摘要：只呈现可迁移的 cue → lesson 与所涉组件，
    /// 不暴露验收阈值/held-out/分数（键已纳入提案者白名单）。
    static func formatLibraryHits(_ hits: [ExperienceEntry]) -> String {
        hits.map { entry in
            "- [\(entry.component)][\(entry.confidence.rawValue)] "
                + "情境：\(entry.cue) → 操作：\(entry.lesson)"
        }.joined(separator: "\n")
    }

    static func surfaceDescription(_ surface: EditableSurface) -> String {
        let number: [ComponentId: Int] = Dictionary(
            uniqueKeysWithValues: ComponentId.allCases.enumerated().map { ($0.element, $0.offset + 1) })
        var lines = ["可编辑组件面（提案只能落在这些组件上）："]
        for id in ComponentId.allCases where surface.components.contains(id) {
            lines.append("- C\(number[id] ?? 0) \(id.rawValue)")
        }
        lines.append("plugin/ 组件为声明式规则文件（plugin/<name>.md），不被执行。")
        if !surface.frozenFiles.isEmpty {
            lines.append("含冻结段的文件（修改时 FROZEN:BEGIN…FROZEN:END 标记段须逐字保留）：")
            lines.append(contentsOf: surface.frozenFiles.sorted().map { "- \($0)" })
        }
        return lines.joined(separator: "\n")
    }
}

// MARK: - 线格式 DTO（LLM 输出）

private struct WireProposal: Codable {
    var proposalId: String
    var scope: String
    var targetSignature: String
    var edits: [WireEdit]
    var manifest: WireManifest
    var traceCitations: [WireMoment]

    func toDomain(expectedScope: Scope) -> Proposal? {
        guard !proposalId.isEmpty,
              let scope = Scope(rawValue: scope.uppercased()),
              scope == expectedScope else { return nil }
        let edits: [HarnessEdit] = self.edits.compactMap { wire in
            guard let component = HarnessProposer.component(fromWire: wire.component),
                  let op = EditOp(rawValue: wire.op.lowercased()),
                  !wire.file.isEmpty else { return nil }
            return HarnessEdit(component: component, filePath: wire.file,
                               op: op, diff: wire.diff,
                               content: wire.content)
        }
        guard !edits.isEmpty,
              !manifest.failurePattern
                .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return nil
        }
        let moments = traceCitations.compactMap(WireMoment.toDomain)
        return Proposal(proposalId: proposalId, scope: scope,
                        targetSignature: targetSignature, edits: edits,
                        manifest: Manifest(failurePattern: manifest.failurePattern,
                                           predictedFixes: manifest.predictedFixes,
                                           predictedRegressions: manifest.predictedRegressions),
                        traceCitations: moments)
    }
}

private struct WireEdit: Codable {
    var component: String
    var file: String
    var op: String
    var diff: String
    var content: String?
}

private struct WireManifest: Codable {
    var failurePattern: String
    var predictedFixes: [String]
    var predictedRegressions: [String]
}

/// 兼容两种时刻格式：{probe_id, step, description} 与 {probe_id, moment: "step N: ..."}。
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
            let lowered = moment.lowercased()
            if let range = lowered.range(of: "step"),
               let colon = lowered[range.upperBound...].firstIndex(of: ":") {
                let numberText = lowered[range.upperBound..<colon]
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if let step = Int(numberText) {
                    let descStart = moment.index(after: colon)
                    return TraceMoment(probeId: w.probeId, step: step,
                                       description: moment[descStart...]
                                           .trimmingCharacters(in: .whitespacesAndNewlines))
                }
            }
            return TraceMoment(probeId: w.probeId, step: 0,
                               description: moment.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return nil
    }
}

// MARK: - 提案去重键

private extension Proposal {
    /// 编辑集合的规范化指纹（排序后拼接），用于同义提案去重。
    var editKey: String {
        edits.sorted {
            ($0.filePath, $0.op.rawValue) < ($1.filePath, $1.op.rawValue)
        }.map { "\($0.filePath)|\($0.op.rawValue)|\($0.content ?? "")" }
            .joined(separator: "\u{1E}")
    }
}
