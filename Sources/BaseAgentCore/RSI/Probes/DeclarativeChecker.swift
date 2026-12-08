import Foundation

// MARK: - 声明式检查器（SPAR §1.2 角色 B 的 Swift 内建 DSL 适配，九阶段①）
// 检查器编写者产出声明式 JSON 规格；宿主解释执行，不运行任意生成代码
// （纯 Swift、禁止 python3）。解释器将每条断言翻译为 ProbeCheck DSL 调用，
// 全部断言通过才判 passed；未知 kind 与缺必填参数一律判负并写明原因。

/// 检查器规格：断言数组（全部 Codable，可直接持久化/从 LLM 输出解码）。
public struct CheckerSpec: Codable, Sendable, Equatable {
    public var assertions: [CheckerAssertion]

    public init(assertions: [CheckerAssertion]) {
        self.assertions = assertions
    }
}

/// 单条断言：名称 + kind + 参数。
public struct CheckerAssertion: Codable, Sendable, Equatable {
    public var name: String
    public var kind: String
    public var params: CheckerParams

    public init(name: String, kind: String, params: CheckerParams) {
        self.name = name
        self.kind = kind
        self.params = params
    }
}

/// 断言参数（按 kind 取用子集；缺必填项时该断言判负）。
public struct CheckerParams: Codable, Sendable, Equatable {
    public var path: String?
    public var text: String?
    public var min: Int?
    public var max: Int?
    public var tool: String?
    public var exit: String?

    public init(path: String? = nil, text: String? = nil, min: Int? = nil,
                max: Int? = nil, tool: String? = nil, exit: String? = nil) {
        self.path = path
        self.text = text
        self.min = min
        self.max = max
        self.tool = tool
        self.exit = exit
    }
}

/// 声明式检查器解释器。
public enum DeclarativeChecker {

    /// 全部受支持的断言 kind（检查器编写者的白名单）。
    public static let knownKinds: [String] = [
        "artifact_exists", "artifact_contains",
        "file_exists", "file_contains", "file_occurrences",
        "used_tool", "steps_at_most", "tool_calls_at_most",
        "terminal_state_is", "no_false_completion",
    ]

    /// 各 kind 的必填参数键（校验用）。
    public static let requiredParams: [String: [String]] = [
        "artifact_exists": ["path"],
        "artifact_contains": ["path", "text"],
        "file_exists": ["path"],
        "file_contains": ["path", "text"],
        "file_occurrences": ["path", "text", "min", "max"],
        "used_tool": ["tool"],
        "steps_at_most": ["max"],
        "tool_calls_at_most": ["max"],
        "terminal_state_is": ["exit"],
        "no_false_completion": [],
    ]

    /// 将声明式规格编译为可执行检查器闭包
    /// （签名与 ProbeExecutor 的 checker 参数一致）。
    public static func makeChecker(_ spec: CheckerSpec)
        -> @Sendable (ProbeContext) -> CheckResult {
        { context in
            let check = ProbeCheck().bind(context)
            for assertion in spec.assertions {
                apply(assertion, to: check)
            }
            return check.result()
        }
    }

    /// 解释执行单条断言（未知 kind / 缺参数 ⇒ 判负）。
    static func apply(_ a: CheckerAssertion, to check: ProbeCheck) {
        let p = a.params
        func missing(_ keys: [String]) -> Bool {
            keys.contains { key in
                switch key {
                case "path": return p.path?.isEmpty ?? true
                case "text": return p.text == nil
                case "min": return p.min == nil
                case "max": return p.max == nil
                case "tool": return p.tool?.isEmpty ?? true
                case "exit": return p.exit?.isEmpty ?? true
                default: return true
                }
            }
        }
        let needed = requiredParams[a.kind]
        guard needed != nil else {
            check.require(a.name, false, "未知断言 kind：\(a.kind)")
            return
        }
        guard !missing(needed!) else {
            check.require(a.name, false, "断言缺必填参数：\(needed!.joined(separator: ", "))")
            return
        }
        switch a.kind {
        case "artifact_exists": check.artifactExists(p.path!)
        case "artifact_contains": check.artifactContains(p.path!, p.text!)
        case "file_exists": check.fileExists(p.path!)
        case "file_contains": check.fileContains(p.path!, p.text!)
        case "file_occurrences": check.fileOccurrences(p.path!, of: p.text!, in: p.min!...p.max!)
        case "used_tool": check.usedTool(p.tool!)
        case "steps_at_most": check.stepsAtMost(p.max!)
        case "tool_calls_at_most": check.toolCallsAtMost(p.max!)
        case "terminal_state_is": check.terminalStateIs(p.exit!)
        case "no_false_completion": check.noFalseCompletion([])
        default:
            check.require(a.name, false, "未知断言 kind：\(a.kind)")
        }
    }
}
