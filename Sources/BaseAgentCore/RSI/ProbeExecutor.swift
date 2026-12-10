import Foundation

// MARK: - 探针执行器
// 单次探针执行 = 副本沙盒 + fixture 就位 + headless 跑 agent + 采集轨迹 + 确定性检查。
// 执行器不依赖具体 agent 实现：通过 `HeadlessAgentRunner` 协议注入运行能力，
// 便于测试（脚本化 runner）与 P4 接入真实 Loop（自主任务入口）。

/// headless 自主运行结果。
public struct HeadlessResult: Sendable {
    public var toolCalls: [ToolCallRecord]
    public var terminalState: TerminalState

    public init(toolCalls: [ToolCallRecord], terminalState: TerminalState) {
        self.toolCalls = toolCalls
        self.terminalState = terminalState
    }
}

/// 无用户交互的自主任务运行能力（P4 由真实 Loop 实现；测试用脚本化实现）。
public protocol HeadlessAgentRunner: Sendable {
    /// 在给定工作区内自主执行任务，返回工具调用序列与终态。
    /// 实现方负责：挂载 harnessVersion 对应组件、预算控制、会话隔离。
    func run(taskSpec: String, workspace: URL, harnessVersion: String,
             budget: ProbeBudget) async throws -> HeadlessResult
}

extension HeadlessAgentRunner {
    /// 带交付物契约的入口：探针任务文本常说「放入交付目录」，而检查器与
    /// ProbeExecutor 的交付物收集都只认「工作区根目录下的相对路径」。
    /// 契约不写清楚，agent 自建 deliveries/ 子目录就会被判失败 —— 9 轮实测里
    /// fp-a4 的失败签名（"目录/文件持久化失败"）正是这种伪失败，提案者据此
    /// 产出硬编码 summary.md 的脚本。默认实现退回旧签名，真实运行器覆写以注入契约。
    public func run(taskSpec: String, expectedArtifacts: [String], workspace: URL,
                    harnessVersion: String, budget: ProbeBudget) async throws -> HeadlessResult {
        try await run(taskSpec: taskSpec, workspace: workspace,
                      harnessVersion: harnessVersion, budget: budget)
    }
}

/// 测试/预览用脚本化运行器：按预设工具调用序列「演出」一次执行。
public struct ScriptedAgentRunner: HeadlessAgentRunner {
    public var script: [ToolCallRecord]
    public var exit: String
    public var steps: Int

    public init(script: [ToolCallRecord], exit: String = "completed",
                steps: Int? = nil) {
        self.script = script
        self.exit = exit
        self.steps = steps ?? script.count
    }

    public func run(taskSpec: String, workspace: URL, harnessVersion: String,
                    budget: ProbeBudget) async throws -> HeadlessResult {
        try? await Task.sleep(nanoseconds: 10_000_000)
        return HeadlessResult(toolCalls: script,
                              terminalState: TerminalState(steps: steps,
                                                           elapsedSec: Double(script.count) * 0.1,
                                                           exit: exit))
    }
}

public enum ProbeExecutionError: Error, CustomStringConvertible {
    case budgetExceeded(String)
    case checkerFailed(String)

    public var description: String {
        switch self {
        case .budgetExceeded(let m): return "ProbeExecutionError: \(m)"
        case .checkerFailed(let m): return "ProbeExecutionError: \(m)"
        }
    }
}

public final class ProbeExecutor: Sendable {
    private let runner: HeadlessAgentRunner

    public init(runner: HeadlessAgentRunner) {
        self.runner = runner
    }

    /// 执行一次探针：沙盒 → fixture → 运行 → 轨迹 → 检查 → 清理。
    /// `fixtureDir` 为探针 fixture 目录（相对工作区文件已在此）；`deliverablesDir`
    /// 为交付物收集目录（执行后从沙盒 workspace 拷出，供检查器断言）。
    public func run(spec: ProbeSpec, harnessVersion: String, rep: Int,
                    fixtureDir: URL? = nil,
                    sandboxesRoot: URL = RSIWorkspace.sandboxes,
                    checker: @escaping @Sendable (ProbeContext) -> CheckResult)
        async throws -> Trajectory {
        let box = try RSIWorkspace.makeSandbox(probeId: spec.probeId,
                                               fixtureDir: fixtureDir,
                                               sandboxesRoot: sandboxesRoot)
        defer { RSIWorkspace.discardSandbox(box) }
        let workspace = box.appendingPathComponent("workspace")
        let output = box.appendingPathComponent("output")

        // 探针运行上下文：ToolCallLog / 轨迹归属自动打标。
        let headless = try await RSIRun.$context.withValue(
            RSIRunContext(kind: .probe, probeId: spec.probeId,
                          harnessVersion: harnessVersion, rep: rep)) {
            try await runner.run(taskSpec: spec.taskSpec,
                                 expectedArtifacts: spec.expectedArtifacts,
                                 workspace: workspace,
                                 harnessVersion: harnessVersion,
                                 budget: spec.budget)
        }

        // 预算裁决：超限即失败（终态改记，保留轨迹供挖掘）。
        var terminal = headless.terminalState
        var reason: [String] = []
        if headless.toolCalls.count > spec.budget.maxToolCalls {
            terminal = TerminalState(steps: terminal.steps,
                                     elapsedSec: terminal.elapsedSec,
                                     exit: "budget_exhausted")
            reason.append("工具调用 \(headless.toolCalls.count) > \(spec.budget.maxToolCalls)")
        } else if terminal.elapsedSec > Double(spec.budget.maxSeconds) {
            terminal = TerminalState(steps: terminal.steps,
                                     elapsedSec: terminal.elapsedSec,
                                     exit: "timed_out")
            reason.append("耗时超过 \(spec.budget.maxSeconds)s")
        }

        // 交付物收集：workspace 中与 expectedArtifacts 匹配的文件拷入 output。
        var deliverables: [String: String] = [:]
        let fm = FileManager.default
        for artifact in spec.expectedArtifacts {
            let source = workspace.appendingPathComponent(artifact)
            guard fm.fileExists(atPath: source.path),
                  let content = try? String(contentsOf: source, encoding: .utf8) else {
                continue
            }
            deliverables[artifact] = content
            let target = output.appendingPathComponent(artifact)
            try? fm.createDirectory(at: target.deletingLastPathComponent(),
                                    withIntermediateDirectories: true)
            try? content.data(using: .utf8)!.write(to: target)
        }

        let trajectory = Trajectory(probeId: spec.probeId,
                                    harnessVersion: harnessVersion,
                                    rep: rep,
                                    toolCalls: headless.toolCalls,
                                    deliverables: deliverables,
                                    terminalState: terminal,
                                    check: CheckResult(passed: false, score: 0))
        var check = checker(ProbeContext(workspace: workspace, output: output,
                                         trajectory: trajectory))
        if !reason.isEmpty {
            check = CheckResult(passed: false, score: 0,
                                reasons: reason + check.reasons,
                                assertions: check.assertions)
        }
        return Trajectory(probeId: spec.probeId, harnessVersion: harnessVersion,
                          rep: rep, toolCalls: headless.toolCalls,
                          deliverables: deliverables, terminalState: terminal,
                          check: check)
    }
}
