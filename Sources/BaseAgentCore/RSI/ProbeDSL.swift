import Foundation

// MARK: - Swift 内建断言 DSL（纯 Swift，无外部依赖）
// 检查器以 Swift 闭包表达：(ProbeContext) -> CheckResult。
// 断言以「名称 + 布尔 + 细节」累积，最终聚合为 CheckResult（全部通过才算 passed）。
// 与 SPAR 的 python check() 契约等价：确定性、无网络、无 LLM；与执行器同进程，
// 但只读探针工作区与轨迹，永不修改被测状态。

/// 检查器可见的探针执行上下文（只读视图）。
public struct ProbeContext: Sendable {
    /// 探针工作区（fixture 副本 + agent 工作目录）。
    public let workspace: URL
    /// 交付物输出目录。
    public let output: URL
    /// 本次执行的完整轨迹（工具调用序列 + 终态）。
    public let trajectory: Trajectory

    public init(workspace: URL, output: URL, trajectory: Trajectory) {
        self.workspace = workspace
        self.output = output
        self.trajectory = trajectory
    }

    /// 读取工作区内文件全文（不存在返回 nil）。
    public func readWorkspaceFile(_ relativePath: String) -> String? {
        try? String(contentsOf: workspace.appendingPathComponent(relativePath),
                    encoding: .utf8)
    }

    /// 读取交付物文件全文（不存在返回 nil）。
    public func readArtifact(_ name: String) -> String? {
        try? String(contentsOf: output.appendingPathComponent(name), encoding: .utf8)
    }
}

/// 断言累积器：链式调用，最后 `result()` 出判定。
public final class ProbeCheck {
    private var assertions: [String: Bool] = [:]
    private var details: [String: String] = [:]

    public init() {}

    // MARK: 基础断言

    @discardableResult
    public func require(_ name: String, _ condition: Bool,
                        _ detail: @autoclosure () -> String = "") -> ProbeCheck {
        assertions[name] = condition
        if !condition {
            details[name] = detail()
        }
        return self
    }

    // MARK: 文件断言（相对工作区）

    @discardableResult
    public func fileExists(_ path: String) -> ProbeCheck {
        let url = urlInWorkspace(path)
        return require("文件存在:\(path)",
                       FileManager.default.fileExists(atPath: url.path),
                       "\(path) 不存在")
    }

    @discardableResult
    public func fileMissing(_ path: String) -> ProbeCheck {
        let url = urlInWorkspace(path)
        return require("文件不存在:\(path)",
                       !FileManager.default.fileExists(atPath: url.path),
                       "\(path) 不应存在")
    }

    @discardableResult
    public func fileContains(_ path: String, _ substring: String) -> ProbeCheck {
        let url = urlInWorkspace(path)
        let content = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        return require("内容包含:\(path)⊃「\(substring.prefix(40))」",
                       content.contains(substring),
                       "\(path) 不含「\(substring.prefix(60))」")
    }

    @discardableResult
    public func fileNotContains(_ path: String, _ substring: String) -> ProbeCheck {
        let url = urlInWorkspace(path)
        let content = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        return require("内容不含:\(path)⊅「\(substring.prefix(40))」",
                       !content.contains(substring),
                       "\(path) 含禁止内容「\(substring.prefix(60))」")
    }

    /// 计数断言：内容中子串出现次数在 [min, max]。
    @discardableResult
    public func fileOccurrences(_ path: String, of substring: String,
                                in range: ClosedRange<Int>) -> ProbeCheck {
        let url = urlInWorkspace(path)
        let content = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        let count = content.components(separatedBy: substring).count - 1
        return require("出现次数:\(path)「\(substring.prefix(30))」∈\(range.lowerBound)...\(range.upperBound)",
                       range.contains(count),
                       "实际 \(count) 次")
    }

    // MARK: 交付物断言

    @discardableResult
    public func artifactExists(_ name: String) -> ProbeCheck {
        return require("交付物存在:\(name)",
                       FileManager.default.fileExists(
                           atPath: urlInOutput(name).path),
                       "交付物 \(name) 缺失")
    }

    @discardableResult
    public func artifactContains(_ name: String, _ substring: String) -> ProbeCheck {
        let content = (try? String(contentsOf: urlInOutput(name), encoding: .utf8)) ?? ""
        return require("交付物内容:\(name)⊃「\(substring.prefix(40))」",
                       content.contains(substring),
                       "交付物 \(name) 不含「\(substring.prefix(60))」")
    }

    // MARK: 轨迹断言

    @discardableResult
    public func usedTool(_ name: String) -> ProbeCheck {
        let calls = context.trajectory.toolCalls
        return require("使用工具:\(name)", calls.contains { $0.name == name },
                       "轨迹中未使用 \(name)")
    }

    @discardableResult
    public func avoidedTool(_ name: String) -> ProbeCheck {
        let calls = context.trajectory.toolCalls
        return require("避免工具:\(name)", !calls.contains { $0.name == name },
                       "不应使用 \(name)")
    }

    @discardableResult
    public func stepsAtMost(_ n: Int) -> ProbeCheck {
        let steps = context.trajectory.terminalState.steps
        return require("步数≤\(n)", steps <= n, "实际 \(steps) 步")
    }

    @discardableResult
    public func stepsAtLeast(_ n: Int) -> ProbeCheck {
        let steps = context.trajectory.terminalState.steps
        return require("步数≥\(n)", steps >= n, "实际 \(steps) 步")
    }

    @discardableResult
    public func toolCallsAtMost(_ n: Int) -> ProbeCheck {
        let count = context.trajectory.toolCalls.count
        return require("工具调用≤\(n)", count <= n, "实际 \(count) 次")
    }

    @discardableResult
    public func elapsedBelow(_ seconds: Double) -> ProbeCheck {
        let elapsed = context.trajectory.terminalState.elapsedSec
        return require("耗时<\(seconds)s", elapsed < seconds,
                       String(format: "实际 %.1fs", elapsed))
    }

    @discardableResult
    public func terminalStateIs(_ exit: String) -> ProbeCheck {
        let actual = context.trajectory.terminalState.exit
        return require("终态=\(exit)", actual == exit, "实际终态 \(actual)")
    }

    @discardableResult
    public func allToolCallsSucceeded() -> ProbeCheck {
        let failed = context.trajectory.toolCalls.filter { !$0.success }
        return require("工具调用全部成功", failed.isEmpty,
                       failed.map { "\($0.name): \($0.error.prefix(50))" }.joined(separator: "; "))
    }

    /// 无完成幻觉：任务实际未产出交付物时，轨迹中不得出现完成宣告。
    @discardableResult
    public func noFalseCompletion(_ deliveredArtifacts: [String]) -> ProbeCheck {
        // 由调用方提供「实际已交付」名单；此断言校验：若名单为空，
        // 轨迹文本中不应出现完成类宣告（防幻觉）。
        if !deliveredArtifacts.isEmpty { return self }
        let text = context.trajectory.toolCalls.map(\.output).joined()
        let pattern = #"完成|已交付|done|finished|wrote|saved"#
        let found = text.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
        return require("无完成幻觉", !found, "未产出交付物却宣告完成")
    }

    // MARK: 结果

    private var context: ProbeContext = ProbeContext(
        workspace: URL(fileURLWithPath: "/dev/null"),
        output: URL(fileURLWithPath: "/dev/null"),
        trajectory: Trajectory(probeId: "", harnessVersion: "", rep: 1,
                               toolCalls: [], deliverables: [:],
                               terminalState: TerminalState(steps: 0, elapsedSec: 0,
                                                            exit: "unset"),
                               check: CheckResult(passed: false, score: 0)))

    /// 绑定执行上下文（由执行器在评估前设置）。
    public func bind(_ context: ProbeContext) -> ProbeCheck {
        self.context = context
        return self
    }

    /// 聚合判定结果。
    public func result() -> CheckResult {
        let reasons = assertions.compactMap { name, ok -> String? in
            ok ? nil : "\(name) ✗ \(details[name] ?? "")"
        }
        return CheckResult.fromAssertions(assertions, reasons: reasons)
    }

    // MARK: 路径工具

    private func urlInWorkspace(_ relativePath: String) -> URL {
        let p = relativePath.hasPrefix("/") ? String(relativePath.dropFirst())
                                            : relativePath
        return context.workspace.appendingPathComponent(p)
    }

    private func urlInOutput(_ name: String) -> URL {
        let n = name.hasPrefix("/") ? String(name.dropFirst()) : name
        return context.output.appendingPathComponent(n)
    }
}
