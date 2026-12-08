import Foundation

// MARK: - 真实 headless 运行器（P5 集成）
// 探针沙盒 + 主应用同一 LLM + 完整 Agent harness（系统提示/工具/内核护栏），
// 只换工作目录与回调：config 克隆一份把 workspace 指向探针沙盒，用户会话零感知。
//
// 设计要点：
// - 共享主 LLM 实例：probe Agent 关闭时 `close(closeLLM: false)`，绝不卸载主模型；
// - 工具调用轨迹不另起采集通道：dispatch 已全量写入 ToolCallLog（P0），
//   运行结束后按 RSIRun.context（probeId+rep）读回，自观测闭环；
// - harness 版本生效：把版本树中的 always-on 文本（C1/C2/C3/C4/C8）拼入
//   系统提示词追加段；sub_agents/skills/scripts 的运行时挂载留待后续；
// - 抢占与预算：interactionGate 与执行时限通过 callbacks.isCancelled 协作式中止。

/// headless 探针回调：自动确认（沙盒一次性丢弃，确认弹窗无意义）、
/// 时限/交互抢占取消、日志透传 runner 日志闭包。
/// 注意：onLog 不得调用 AgentLog.info —— Agent.run 的 taskSink 本就运行在
/// AgentLog 串行队列上，再同步写 AgentLog 会自死锁（曾实测 SIGTRAP）。
private final class HeadlessProbeCallbacks: AgentCallbacks {
    private let deadline: Date
    private let interactionGate: @Sendable () -> Bool
    private let probeTag: String
    private let onLogLine: @Sendable (String) -> Void
    private(set) var deadlineExceeded = false
    private let lock = NSLock()

    init(deadline: Date, interactionGate: @escaping @Sendable () -> Bool,
         probeTag: String, onLogLine: @escaping @Sendable (String) -> Void) {
        self.deadline = deadline
        self.interactionGate = interactionGate
        self.probeTag = probeTag
        self.onLogLine = onLogLine
    }

    func isCancelled() -> Bool {
        if Date() > deadline {
            lock.lock(); deadlineExceeded = true; lock.unlock()
            return true
        }
        return interactionGate()
    }

    func confirm(_ message: String) -> Bool { true }

    func onLog(_ line: String) {
        onLogLine("[rsi-probe \(probeTag)] \(line)")
    }

    var wasDeadlineExceeded: Bool {
        lock.lock(); defer { lock.unlock() }
        return deadlineExceeded
    }
}

// MARK: - Harness 版本挂载

/// 把 harness 版本树中的 always-on 文本拼成系统提示词追加段。
/// C5 sub_agents / C6 skills / C7 scripts 需要运行时框架承载，
/// 当前灰度阶段仅挂载文本面（C1/C2/C3/C4/C8）。
public struct HarnessMount: Sendable {

    /// 追加段顺序：系统提示补充 → 护栏 → 长期记忆 → 工具指引 → 插件规则。
    private static let alwaysOnFiles = [
        "systemprompt.md", "guardrails.md", "LongTermMEMORY.md", "tool_guidance.md",
    ]

    /// 生成版本树的系统提示词追加段；读取失败的文件静默跳过（返回空串表示
    /// 该版本无可挂载内容）。sub_agents/skills/scripts 目录不参与拼接。
    public static func prompt(version: String,
                              components: HarnessComponents) -> String {
        var sections: [String] = []
        for file in alwaysOnFiles {
            guard let text = try? components.readFile(file, version: version),
                  !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            sections.append(text)
        }
        // 插件规则：plugin/*.md 全部拼入（声明式文本，不执行代码）。
        let pluginFiles = ((try? components.listFiles(version: version)) ?? [])
            .filter { $0.hasPrefix("plugin/") && $0.hasSuffix(".md") }
        for file in pluginFiles {
            guard let text = try? components.readFile(file, version: version),
                  !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            sections.append(text)
        }
        guard !sections.isEmpty else { return "" }
        return "\n\n<!-- RSI harness v\(version) 自动挂载段（可编辑组件树）-->\n"
            + sections.joined(separator: "\n\n")
    }
}

// MARK: - 用户轨迹聚合（真实会话挖掘）

/// 把 ToolCallLog 中的用户会话记录聚合为 Trajectory，供 FailureMiner 从
/// 真实使用中挖掘失败签名（P5 灰度：真实轨迹 + 固定探针轨迹共同挖掘）。
public enum UserTrajectorySource {

    /// 按 traceId 分组成轨迹（无 traceId 的散落记录并入单一轨迹）。
    /// 通过/失败以「是否存在失败工具调用」近似：探针检查器不适用于用户会话。
    public static func aggregate(_ records: [ToolCallRecord]) -> [Trajectory] {
        guard !records.isEmpty else { return [] }
        var groups: [String: [ToolCallRecord]] = [:]
        var order: [String] = []
        for record in records {
            let key = record.traceId ?? "untraced"
            if groups[key] == nil { order.append(key) }
            groups[key, default: []].append(record)
        }
        var out: [Trajectory] = []
        for key in order {
            guard var calls = groups[key] else { continue }
            calls.sort { $0.ts < $1.ts }
            let failedCalls = calls.filter { !$0.success }
            let probeId = "user-" + key.prefix(12)
            let exit = failedCalls.isEmpty ? "completed" : "completed_with_failures"
            let check = CheckResult(
                passed: failedCalls.isEmpty,
                score: failedCalls.isEmpty ? 1 : 0,
                reasons: failedCalls.map {
                    "\($0.name): \(String($0.error.prefix(120)))"
                })
            out.append(Trajectory(probeId: probeId, harnessVersion: "user", rep: 1,
                                  toolCalls: calls, deliverables: [:],
                                  terminalState: TerminalState(steps: calls.count,
                                                               elapsedSec: 0,
                                                               exit: exit),
                                  check: check))
        }
        return out
    }

    /// 便捷入口：从日志读回近两天用户会话记录并聚合为轨迹。
    public static func recentTrajectories(limit: Int = 2000) -> [Trajectory] {
        aggregate(ToolCallLog.userRecords(limit: limit))
    }

    /// 从用户轨迹提炼「历史主题」素材行（工具名 + 意图参数摘要），供探针设计
    /// 锚定新颖探针选题，避免 LLM 凭空编造与用户实际使用无关的任务。
    public static func themeSamples(from trajectories: [Trajectory],
                                    limit: Int = 40) -> [String] {
        var seen = Set<String>()
        var out: [String] = []
        for t in trajectories {
            for call in t.toolCalls {
                let arg = argumentDigest(call.arguments)
                guard !arg.isEmpty else { continue }
                let line = "\(call.name): \(arg)"
                guard seen.insert(line).inserted else { continue }
                out.append(line)
                if out.count >= limit { return out }
            }
        }
        return out
    }

    /// 提取调用参数中的意图字段：优先 query/prompt/url/command/path/title/
    /// text/question，JSON 解析失败则原样截断。
    private static func argumentDigest(_ arguments: String) -> String {
        guard let data = arguments.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data)
                  as? [String: Any] else {
            return String(arguments.prefix(120))
        }
        for key in ["query", "prompt", "url", "command", "path", "title",
                    "text", "question"] {
            if let value = obj[key] as? String,
               !value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return String(value.prefix(120))
            }
        }
        let fallback = obj.values.compactMap { $0 as? String }.prefix(2)
        return fallback.joined(separator: " | ").prefix(120).description
    }
}

// MARK: - RealLoopRunner

/// 用主应用同一 LLM 与完整 harness 在探针沙盒中自主执行任务。
public final class RealLoopRunner: HeadlessAgentRunner, @unchecked Sendable {
    private let llm: LLMService
    private let baseConfig: AgentConfig
    private let baseSystemPrompt: String
    /// 用户交互抢占闸门（返回 true 立即中止当前探针）。
    private let interactionGate: @Sendable () -> Bool
    private let log: @Sendable (String) -> Void
    /// 组件树根目录（测试可注入临时目录隔离；默认应用级 RSI 根）。
    private let componentsRoot: URL

    public init(llm: LLMService, baseConfig: AgentConfig,
                baseSystemPrompt: String,
                interactionGate: @escaping @Sendable () -> Bool = { false },
                log: @escaping @Sendable (String) -> Void = { _ in },
                componentsRoot: URL = RSIWorkspace.root) {
        self.llm = llm
        self.baseConfig = baseConfig
        self.baseSystemPrompt = baseSystemPrompt
        self.interactionGate = interactionGate
        self.log = log
        self.componentsRoot = componentsRoot
    }

    public func run(taskSpec: String, workspace: URL, harnessVersion: String,
                    budget: ProbeBudget) async throws -> HeadlessResult {
        // 起点即被抢占：直接返回 cancelled，不构造 Agent。
        guard !interactionGate() else {
            return HeadlessResult(toolCalls: [],
                                  terminalState: TerminalState(steps: 0,
                                                               elapsedSec: 0,
                                                               exit: "cancelled"))
        }
        let context = RSIRun.context ?? RSIRunContext(kind: .probe)
        let probeTag = context.probeId.map { "\($0)#\(context.rep)" } ?? "?"

        // 探针配置克隆：工作目录指向沙盒；关闭 MCP 与 RSI（防递归）；trace 关闭。
        var probeConfig = baseConfig
        probeConfig.workspace = workspace.path
        probeConfig.mcpServers = []
        probeConfig.rsiEnabled = false
        probeConfig.agentTraceEnabled = false
        probeConfig.maxIterations = max(1, budget.maxTurns)

        // harness 版本挂载：版本树 always-on 文本拼入系统提示词。
        let mounted = HarnessMount.prompt(version: harnessVersion,
                                          components: HarnessComponents(root: componentsRoot))
        let callbacks = HeadlessProbeCallbacks(
            deadline: Date().addingTimeInterval(Double(budget.maxSeconds)),
            interactionGate: interactionGate, probeTag: probeTag,
            onLogLine: { [log] line in log(line) })
        let agent = Agent(llm: llm, config: probeConfig, callbacks: callbacks,
                          baseSystemPrompt: baseSystemPrompt + mounted)
        defer { agent.close(closeLLM: false) }

        let start = Date()
        var crashed: String?
        do {
            _ = await agent.runIsolated(taskSpec)
        } catch {
            crashed = "\(type(of: error)): \(error.localizedDescription)"
        }

        // 轨迹读回：dispatch 已全量写 ToolCallLog（按 probeId+rep 归属）。
        // since=start 排除同一天内更早周期对同一 probeId+rep 写入的旧记录。
        let records = ToolCallLog.records(probeId: context.probeId ?? "",
                                          rep: context.rep, since: start)
        var exit: String
        if crashed != nil {
            exit = "crashed"
        } else if interactionGate() || Task.isCancelled {
            exit = "cancelled"
        } else if callbacks.wasDeadlineExceeded {
            exit = "timed_out"
        } else {
            exit = "completed"
        }
        if let crashed { log("[rsi-runner] 探针 \(probeTag) 异常：\(crashed)") }
        log("[rsi-runner] 探针 \(probeTag) 完成 exit=\(exit) "
            + "tools=\(records.count) elapsed=\(String(format: "%.1f", Date().timeIntervalSince(start)))s")
        return HeadlessResult(toolCalls: records,
                              terminalState: TerminalState(steps: records.count,
                                                           elapsedSec: Date().timeIntervalSince(start),
                                                           exit: exit))
    }
}
