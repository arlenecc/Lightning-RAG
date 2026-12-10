import Foundation

// MARK: - 检查器编写者（SPAR §1.2 角色 B，九阶段①）
// 输入探针任务规格（仅规格，隔离策略不可见 harness/弱点/评分），
// 产出声明式 CheckerSpec。输出解析后做确定性后置校验：
// kind 必须在白名单内、必填参数齐备，否则该断言丢弃。

public final class CheckerWriter: Sendable {
    private let session: RoleSession

    public init(session: RoleSession) {
        self.session = session
    }

    /// 为探针规格编写声明式检查器。
    /// - Parameters:
    ///   - spec: 探针任务规格（不含解法与检查方式）。
    ///   - whitelist: 允许的断言 kind 白名单（默认全部受支持 kind）。
    public func write(spec: ProbeSpec,
                      whitelist: [String] = DeclarativeChecker.knownKinds)
        async throws -> CheckerSpec {
        let summary = Self.specSummary(spec)
        let context = ContextBundle(items: [
            "probe_spec": summary,
            "whitelist_libs": whitelist.joined(separator: ", "),
        ])
        let raw = try await session.run(template: RolePrompts.checkerWriter,
                                        context: context)
        guard let data = SessionOutput.jsonObjectData(from: raw, tagged: "spec"),
              let wire = try? JSONDecoder().decode(CheckerSpec.self, from: data) else {
            // 此前只抛泛化错误，日志里看不出是 <design> 花括号污染、标签写错
            // 还是字段类型不符；留一段原文才能定位周期内的落账失败。
            let excerpt = String(raw.prefix(400))
                .replacingOccurrences(of: "\n", with: " ")
            AgentLog.warning("[checker] \(spec.probeId) 输出解析失败：\(excerpt)")
            throw CheckerWriterError.unparseable
        }
        return Self.validate(wire, whitelist: Set(whitelist))
    }

    // MARK: 确定性后置校验

    static func validate(_ wire: CheckerSpec, whitelist: Set<String>) -> CheckerSpec {
        var seen = Set<String>()
        var assertions: [CheckerAssertion] = []
        for a in wire.assertions {
            let name = a.name.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty, seen.insert(name).inserted else { continue }
            guard whitelist.contains(a.kind),
                  Self.hasRequiredParams(a) else { continue }
            assertions.append(a)
        }
        return CheckerSpec(assertions: assertions)
    }

    static func hasRequiredParams(_ a: CheckerAssertion) -> Bool {
        guard let needed = DeclarativeChecker.requiredParams[a.kind] else { return false }
        return needed.allSatisfy { key in
            switch key {
            case "path": return !(a.params.path?.isEmpty ?? true)
            case "text": return a.params.text != nil
            case "min": return a.params.min != nil
            case "max": return a.params.max != nil
            case "tool": return !(a.params.tool?.isEmpty ?? true)
            case "exit": return !(a.params.exit?.isEmpty ?? true)
            default: return false
            }
        }
    }

    // MARK: 规格摘要（probe_spec 上下文键）

    static func specSummary(_ spec: ProbeSpec) -> String {
        let dto = SpecSummary(probeId: spec.probeId, tier: spec.tier.rawValue,
                              domain: spec.domain, taskSpec: spec.taskSpec,
                              successCriteria: spec.successCriteria,
                              expectedArtifacts: spec.expectedArtifacts)
        guard let data = try? JSONEncoder().encode(dto) else {
            return "probe_id=\(spec.probeId)\ntask_spec=\(spec.taskSpec)"
        }
        return String(data: data, encoding: .utf8) ?? ""
    }

    private struct SpecSummary: Codable {
        var probeId: String
        var tier: String
        var domain: String
        var taskSpec: String
        var successCriteria: [String]
        var expectedArtifacts: [String]
    }
}

public enum CheckerWriterError: Error, CustomStringConvertible {
    case unparseable

    public var description: String {
        switch self {
        case .unparseable: return "CheckerWriterError: 检查器输出无法解析为 JSON"
        }
    }
}
