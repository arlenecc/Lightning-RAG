import Foundation

/// 收尾前的确定性验收（复用 RSI 探针的断言 DSL）。
///
/// 主应用此前只有「模型自己说完成了」与「决策模型觉得信息够了」两类收尾判定：
/// 前者会被一句「已完成：xxx」骗过，后者只判信息量、不看产物。RSI 侧早已有
/// 一套确定性断言（`ProbeCheck` / `DeclarativeChecker`：文件存在、内容包含、
/// 工具是否用过、步数上限……），这里把它接到内核收尾门之前：
///
/// - **默认关闭**：`KernelLoop.acceptanceSpec == nil` 时内核行为与接入前逐字节一致；
/// - **不调 LLM**：判定完全由文件与轨迹得出，失败断言原样回灌给模型；
/// - **有界**：每请求最多打回 `AgentConfig.kernelAcceptanceMaxNudges` 次；
/// - **只在收尾门前判定**：不参与任何中间轮的 prompt，不触发 KV 重建。
public struct AcceptanceSpec: Sendable, Equatable {
    /// 声明式断言（与 RSI 检查器同一份契约，可直接持久化 / 从 JSON 解码）。
    public var checker: CheckerSpec
    /// 交付物目录（相对 workspace）；nil = 直接以 workspace 根为交付目录。
    public var outputDirectory: String?

    public init(checker: CheckerSpec, outputDirectory: String? = nil) {
        self.checker = checker
        self.outputDirectory = outputDirectory
    }

    public var isEmpty: Bool { checker.assertions.isEmpty }
}

/// 验收可见的一次工具调用（Session 的 `ToolResultRecord` 不带成功标记，
/// 只能由内核在 ACT 阶段累积）。
public struct AcceptanceToolCall: Sendable, Equatable {
    public var name: String
    public var success: Bool
    public var output: String

    public init(name: String, success: Bool, output: String) {
        self.name = name
        self.success = success
        self.output = output
    }
}

/// 内核在「模型准备收尾」时交给验收的只读快照。
public struct AcceptanceRequest: Sendable {
    public var userInput: String
    /// 候选最终答复（已剥协议标签）。
    public var candidate: String
    public var turns: Int
    public var toolCalls: [AcceptanceToolCall]
    /// 终态标签（收尾门前恒为 `completed`）。
    public var exit: String

    public init(userInput: String, candidate: String, turns: Int,
                toolCalls: [AcceptanceToolCall], exit: String = "completed") {
        self.userInput = userInput
        self.candidate = candidate
        self.turns = turns
        self.toolCalls = toolCalls
        self.exit = exit
    }
}

/// 一次验收的结论。
public struct AcceptanceVerdict: Sendable, Equatable {
    public var passed: Bool
    /// 未通过断言的可读原因（`断言名 ✗ 细节`），直接回灌给模型。
    public var failures: [String]
    /// 参与判定的断言总数。
    public var checked: Int
    public var score: Double

    public init(passed: Bool, failures: [String], checked: Int, score: Double) {
        self.passed = passed
        self.failures = failures
        self.checked = checked
        self.score = score
    }
}

/// 纯函数验收器：把内核快照 + workspace 变成确定性判定。
public enum AcceptanceEvaluator {

    /// 无断言时的空判定（放行）。
    public static func empty() -> AcceptanceVerdict {
        AcceptanceVerdict(passed: true, failures: [], checked: 0, score: 1)
    }

    /// 执行全部断言。workspace 为空时文件类断言必然失败——调用方（内核）
    /// 只在显式提供规格时才走到这里，不会因为未配置工作区而误伤默认路径。
    public static func evaluate(spec: AcceptanceSpec,
                                request: AcceptanceRequest,
                                workspace: String) -> AcceptanceVerdict {
        guard !spec.isEmpty else { return empty() }
        let root = URL(fileURLWithPath: workspace.isEmpty ? "." : workspace)
        let output = spec.outputDirectory.map { root.appendingPathComponent($0) } ?? root
        let records = request.toolCalls.map { call in
            ToolCallRecord(ts: "", name: call.name, arguments: "",
                           success: call.success, output: call.output,
                           error: call.success ? "" : call.output)
        }
        let trajectory = Trajectory(
            probeId: "acceptance", harnessVersion: "", rep: 1,
            toolCalls: records, deliverables: [:],
            terminalState: TerminalState(steps: request.turns, elapsedSec: 0,
                                         exit: request.exit),
            check: CheckResult(passed: true, score: 1))
        let context = ProbeContext(workspace: root, output: output,
                                   trajectory: trajectory)
        let result = DeclarativeChecker.makeChecker(spec.checker)(context)
        return AcceptanceVerdict(passed: result.passed,
                                 failures: result.reasons,
                                 checked: result.assertions.count,
                                 score: result.score)
    }
}
