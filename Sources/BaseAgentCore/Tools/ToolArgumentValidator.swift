import Foundation

/// 工具入参的集中校验（schema 驱动，只覆盖 JSON Schema 的保守子集：
/// `type` / `required` / `enum` / `minimum` / `maximum` / `additionalProperties`）。
///
/// **为什么默认只诊断、不前置拦截**：工具层长期容忍模型的「不标准」入参 ——
/// `update_plan` 缺 `op` 会按字段推断、`step_id` 传数组会解一层、标量之间靠
/// `coerceString` / `boolValue` / `intValue` 互转。集中校验若直接拦截，会把这些
/// 既有兼容路径变成硬失败，等于破坏原功能。因此默认行为是：
/// - 工具**已经失败**时，把结构化诊断（字段路径 + 期望类型 + 合法值 + 最小示例）
///   并入错误文本，让模型下一轮能一次改对；
/// - 工具成功时不干预，只写 trace 供观测；
/// - 工具声明 `StrictArgumentTool`（或配置打开严格开关）时才在执行前拦截。
///
/// 类型判定与工具层读取语义对齐（标量互转算合法），避免误报。
public enum ToolArgumentValidator {

    // MARK: - 结果模型

    public enum ViolationKind: String, Sendable, Equatable {
        /// required 字段缺失或为 null。
        case missingRequired
        /// 实际类型与 schema 声明不符（按工具层 coerce 语义判定）。
        case typeMismatch
        /// 值不在 enum 列表里。
        case notInEnum
        /// 数值越界（minimum / maximum）。
        case outOfRange
        /// schema 未声明且 `additionalProperties == false`。
        case unknownField
    }

    public struct Violation: Sendable, Equatable {
        /// 字段路径，如 `op`、`steps[0].title`。
        public let path: String
        public let kind: ViolationKind
        /// 期望（类型或合法值列表）。
        public let expected: String
        /// 实际值摘要（已截断）。
        public let actual: String

        public init(path: String, kind: ViolationKind, expected: String, actual: String) {
            self.path = path
            self.kind = kind
            self.expected = expected
            self.actual = actual
        }
    }

    public struct Report: Sendable, Equatable {
        public let violations: [Violation]
        public var isClean: Bool { violations.isEmpty }
        public init(violations: [Violation] = []) { self.violations = violations }
    }

    /// 单条违规的模型可读描述。
    public static func describe(_ v: Violation) -> String {
        switch v.kind {
        case .missingRequired:
            return "\(v.path)：缺少必填字段（期望 \(v.expected)）"
        case .typeMismatch:
            return "\(v.path)：类型不符，期望 \(v.expected)，实际 \(v.actual)"
        case .notInEnum:
            return "\(v.path)：取值非法（实际 \(v.actual)），合法值：\(v.expected)"
        case .outOfRange:
            return "\(v.path)：超出范围（实际 \(v.actual)），允许 \(v.expected)"
        case .unknownField:
            return "\(v.path)：schema 未声明该字段（\(v.expected)）"
        }
    }

    // MARK: - 校验

    /// 递归深度上限：schema 嵌套再深也只查三层，避免病态 schema 拖慢分发。
    private static let maxDepth = 3

    public static func validate(_ args: [String: JSONValue], schema: JSONValue) -> Report {
        guard let object = schema.objectValue else { return Report() }
        var violations: [Violation] = []
        validateObject(args, schema: object, path: "", depth: 0, into: &violations)
        return Report(violations: violations)
    }

    private static func validateObject(_ args: [String: JSONValue],
                                       schema: [String: JSONValue],
                                       path: String,
                                       depth: Int,
                                       into violations: inout [Violation]) {
        let properties = schema["properties"]?.objectValue ?? [:]
        let required = (schema["required"]?.arrayValue ?? []).compactMap(\.stringValue)
        let additional = schema["additionalProperties"]?.boolValue

        for key in required.sorted() {
            let value = args[key]
            if value == nil || value?.isNull == true {
                let expected = properties[key].flatMap { declaredType(of: $0) } ?? "任意值"
                violations.append(Violation(path: join(path, key),
                                            kind: .missingRequired,
                                            expected: expected,
                                            actual: "缺失"))
            }
        }

        for key in args.keys.sorted() {
            guard let value = args[key], !value.isNull else { continue }
            guard let property = properties[key]?.objectValue else {
                if additional == false {
                    let allowed = properties.keys.sorted().joined(separator: " / ")
                    violations.append(Violation(path: join(path, key),
                                                kind: .unknownField,
                                                expected: allowed.isEmpty
                                                    ? "该工具不接受任何参数" : "仅接受 \(allowed)",
                                                actual: summarize(value)))
                }
                continue
            }
            validateValue(value, schema: property, path: join(path, key),
                          depth: depth, into: &violations)
        }
    }

    private static func validateValue(_ value: JSONValue,
                                      schema: [String: JSONValue],
                                      path: String,
                                      depth: Int,
                                      into violations: inout [Violation]) {
        if let expected = declaredType(of: .object(schema)),
           !typeMatches(value, expected: expected) {
            violations.append(Violation(path: path, kind: .typeMismatch,
                                        expected: expected, actual: summarize(value)))
            return
        }
        if let allowed = schema["enum"]?.arrayValue, !allowed.isEmpty {
            let normalized = (value.stringValue ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let hit = allowed.contains {
                ($0.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    .lowercased() == normalized
            }
            if !hit {
                violations.append(Violation(
                    path: path, kind: .notInEnum,
                    expected: allowed.compactMap(\.stringValue).joined(separator: " / "),
                    actual: summarize(value)))
            }
        }
        if let number = value.doubleValue, !value.isNull {
            let minimum = schema["minimum"]?.doubleValue
            let maximum = schema["maximum"]?.doubleValue
            if (minimum != nil && number < minimum!) || (maximum != nil && number > maximum!) {
                let range = [minimum.map { "≥ \($0)" }, maximum.map { "≤ \($0)" }]
                    .compactMap { $0 }.joined(separator: " 且 ")
                violations.append(Violation(path: path, kind: .outOfRange,
                                            expected: range, actual: summarize(value)))
            }
        }
        guard depth < maxDepth else { return }
        // 数组逐项、对象逐字段继续下钻（深度受限）。
        if case .array(let items) = value,
           let itemSchema = schema["items"]?.objectValue {
            for (index, item) in items.enumerated() where !item.isNull {
                validateValue(item, schema: itemSchema, path: "\(path)[\(index)]",
                              depth: depth + 1, into: &violations)
            }
        } else if case .object(let nested) = value,
                  schema["properties"]?.objectValue != nil {
            validateObject(nested, schema: schema, path: path, depth: depth + 1,
                           into: &violations)
        }
    }

    private static func join(_ path: String, _ key: String) -> String {
        path.isEmpty ? key : "\(path).\(key)"
    }

    /// schema 声明的类型（`type` 可能是数组，取第一个字符串）。
    private static func declaredType(of schema: JSONValue) -> String? {
        guard let object = schema.objectValue else { return nil }
        if let text = object["type"]?.stringValue { return text }
        if let list = object["type"]?.arrayValue {
            return list.compactMap(\.stringValue).first
        }
        return nil
    }

    /// 与工具层读取语义对齐的类型判定：标量之间允许 coerce。
    private static func typeMatches(_ value: JSONValue, expected: String) -> Bool {
        switch expected {
        case "string":
            switch value {
            case .array, .object: return false
            default: return true
            }
        case "integer", "number":
            switch value {
            case .int, .double: return true
            case .string(let text):
                return Double(text.trimmingCharacters(in: .whitespacesAndNewlines)) != nil
            default: return false
            }
        case "boolean":
            return value.boolValue != nil
        case "array":
            if case .array = value { return true }
            return false
        case "object":
            if case .object = value { return true }
            return false
        case "null":
            return value.isNull
        default:
            return true
        }
    }

    private static func summarize(_ value: JSONValue) -> String {
        let text: String
        switch value {
        case .string(let s): text = "\"\(s)\""
        case .array(let a): text = "数组(\(a.count) 项)"
        case .object(let o): text = "对象(\(o.keys.sorted().joined(separator: ",")))"
        default: text = value.jsonString()
        }
        return text.count > 60 ? String(text.prefix(60)) + "…" : text
    }

    // MARK: - 最小示例与结构化错误文本

    /// 由 schema 生成最小可运行示例：优先 required 字段，没有 required 时取前 3 个
    /// 声明字段；enum 取首个合法值，其余按类型给占位符。
    public static func minimalExample(schema: JSONValue) -> String {
        guard let object = schema.objectValue else { return "{}" }
        let properties = object["properties"]?.objectValue ?? [:]
        let required = (object["required"]?.arrayValue ?? []).compactMap(\.stringValue)
        let keys = required.isEmpty
            ? Array(properties.keys.sorted().prefix(3))
            : required.sorted()
        var example: [String: JSONValue] = [:]
        for key in keys {
            guard let property = properties[key] else { continue }
            example[key] = placeholder(for: property)
        }
        return JSONValue.object(example).jsonString()
    }

    private static func placeholder(for property: JSONValue) -> JSONValue {
        guard let object = property.objectValue else { return .string("<value>") }
        if let allowed = object["enum"]?.arrayValue, let first = allowed.first {
            return first
        }
        switch declaredType(of: property) {
        case "integer": return .int(0)
        case "number": return .double(0)
        case "boolean": return .bool(false)
        case "array": return .array([])
        case "object": return .object([:])
        default: return .string("<string>")
        }
    }

    /// 结构化诊断文本：违规逐条 + 最小示例。工具已失败时并入错误文本。
    public static func diagnostics(tool: String, schema: JSONValue,
                                  report: Report) -> String {
        guard !report.isClean else { return "" }
        let lines = report.violations.prefix(6).map { "- " + describe($0) }
        var text = "参数与 \(tool) 的 schema 不符（工具已自行报错，以下为结构化诊断）：\n"
            + lines.joined(separator: "\n")
        if report.violations.count > 6 {
            text += "\n- …另有 \(report.violations.count - 6) 处"
        }
        text += "\n最小示例：\(minimalExample(schema: schema))"
        return text
    }

    /// 参数解析失败（模型给的 arguments 不是合法 JSON 对象）的结构化错误。
    public static func parseFailureMessage(tool: String, rawArguments: String,
                                          schema: JSONValue?) -> String {
        let raw = rawArguments.trimmingCharacters(in: .whitespacesAndNewlines)
        var text = "工具参数解析失败: \(String(raw.prefix(500)))"
        text += "\n原因：arguments 必须是合法 JSON 对象（键与字符串值用双引号，"
            + "不要用 Python 字典 / 单引号 / 尾随逗号）。"
        if let schema {
            text += "\n最小示例：\(minimalExample(schema: schema))"
        }
        return text
    }

    /// 未知工具的结构化错误：保留 `unknown tool:` 前缀（既有日志/测试依赖），
    /// 追加最相近的可用工具名。
    public static func unknownToolMessage(name: String, available: [String]) -> String {
        var text = "unknown tool: \(name)"
        guard !available.isEmpty else { return text }
        let target = name.lowercased()
        var scored: [(name: String, distance: Int)] = []
        for candidate in available {
            scored.append((candidate, editDistance(candidate.lowercased(), target)))
        }
        scored.sort { lhs, rhs in
            lhs.distance == rhs.distance ? lhs.name < rhs.name : lhs.distance < rhs.distance
        }
        let suggestions = scored.prefix(5).map(\.name)
        text += "（未注册）。最相近的可用工具：\(suggestions.joined(separator: "、"))"
        return text
    }

    /// Levenshtein 距离（仅用于工具名相近度排序，名称都很短）。
    static func editDistance(_ a: String, _ b: String) -> Int {
        if a == b { return 0 }
        let x = Array(a), y = Array(b)
        if x.isEmpty { return y.count }
        if y.isEmpty { return x.count }
        var previous = Array(0...y.count)
        var current = [Int](repeating: 0, count: y.count + 1)
        for i in 1...x.count {
            current[0] = i
            for j in 1...y.count {
                let cost = x[i - 1] == y[j - 1] ? 0 : 1
                current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            }
            swap(&previous, &current)
        }
        return previous[y.count]
    }
}

/// 声明「入参必须严格符合 schema」的工具有 opt-in：分发层在执行前拦截违规调用。
/// 默认不实现 = 保持既有宽容语义（见 `ToolArgumentValidator`）。
public protocol StrictArgumentTool: AgentTool {
    var strictArguments: Bool { get }
}

public extension StrictArgumentTool {
    var strictArguments: Bool { true }
}
