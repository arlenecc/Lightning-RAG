import Foundation

// MARK: - 真实 headless 运行器（P5 集成）
// 探针沙盒 + 主应用同一 LLM + 完整 Agent harness（系统提示/工具/内核护栏），
// 只换工作目录与回调：config 克隆一份把 workspace 指向探针沙盒，用户会话零感知。
//
// 设计要点：
// - 共享主 LLM 实例：probe Agent 关闭时 `close(closeLLM: false)`，绝不卸载主模型；
// - 工具调用轨迹不另起采集通道：dispatch 已全量写入 ToolCallLog（P0），
//   运行结束后按 RSIRun.context（probeId+rep）读回，自观测闭环；
// - harness 版本生效：把版本树中的全部可编辑组件（C1-C8）拼入系统提示词
//   追加段（子代理/技能/脚本以声明式文本挂载，不执行代码）；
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

/// 把 harness 版本树中的全部可编辑组件（C1-C8）拼成系统提示词追加段。
///
/// 挂载顺序固定为 C1 → C8，目录组件内按相对路径字典序，保证同版本树
/// 生成的追加段逐字稳定（探针评测与产品 Agent 看到同一段文本）：
///   C1 systemprompt.md → C2 guardrails.md → C3 LongTermMEMORY.md
///   → C4 tool_guidance.md → C5 sub_agents/<name>/AGENT.md
///   → C6 skills/<name>/SKILL.md → C7 scripts/<name> → C8 plugin/<name>.md
///
/// 预算与安全：
/// - 单文件字符预算（默认 `defaultMaxCharsPerFile`）与总字符预算
///   （默认 `defaultMaxTotalChars`），超限截断并留可检索的截断标记；
/// - 目录/文件缺失、非法 UTF-8、含 NUL 的二进制文件一律静默跳过；
/// - 全部内容缺失时返回空串（调用方据此判定「无可挂载内容」）。
public struct HarnessMount: Sendable {

    /// 单文件字符预算：超出部分截断并追加标记。
    public static let defaultMaxCharsPerFile = 6_000
    /// 整段追加字符预算：超出后剩余组件整体省略（并列出被省略的路径）。
    public static let defaultMaxTotalChars = 24_000

    /// 截断标记（测试与日志可据此检索）。
    public static let truncationMarker = "RSI 挂载截断"

    /// 追加段预算。
    public struct Budget: Sendable, Equatable {
        public var maxCharsPerFile: Int
        public var maxTotalChars: Int

        public init(maxCharsPerFile: Int = HarnessMount.defaultMaxCharsPerFile,
                    maxTotalChars: Int = HarnessMount.defaultMaxTotalChars) {
            self.maxCharsPerFile = max(0, maxCharsPerFile)
            self.maxTotalChars = max(0, maxTotalChars)
        }

        public static let `default` = Budget()
    }

    /// 一个待挂载的组件文件。
    private struct Spec {
        /// 组件标签（C1…C8）。
        let label: String
        /// 相对版本目录的路径。
        let path: String
        /// 是否用代码围栏包裹（scripts 是代码，避免被当成指令执行）。
        let fenced: Bool
    }

    /// 追加段顺序：系统提示补充 → 护栏 → 长期记忆 → 工具指引
    /// → 子代理 → 技能 → 脚本 → 插件规则。
    private static let alwaysOnFiles: [(label: String, path: String)] = [
        ("C1 systemprompt", "systemprompt.md"),
        ("C2 guardrails", "guardrails.md"),
        ("C3 LongTermMEMORY", "LongTermMEMORY.md"),
        ("C4 tool_guidance", "tool_guidance.md"),
    ]

    /// 生成版本树的系统提示词追加段；读取失败/空文件/二进制静默跳过
    /// （返回空串表示该版本无可挂载内容）。
    public static func prompt(version: String,
                              components: HarnessComponents,
                              budget: Budget = .default) -> String {
        let files = (try? components.listFiles(version: version)) ?? []
        var specs: [Spec] = alwaysOnFiles.map {
            Spec(label: $0.label, path: $0.path, fenced: false)
        }
        // C5 子代理：sub_agents/<name>/AGENT.md
        specs += files.filter { $0.hasPrefix("sub_agents/") && $0.hasSuffix("/AGENT.md") }
            .sorted()
            .map { Spec(label: "C5 sub_agents", path: $0, fenced: false) }
        // C6 技能：skills/<name>/SKILL.md
        specs += files.filter { $0.hasPrefix("skills/") && $0.hasSuffix("/SKILL.md") }
            .sorted()
            .map { Spec(label: "C6 skills", path: $0, fenced: false) }
        // C7 脚本：scripts/ 下全部常规文件（代码围栏包裹）。
        specs += files.filter { $0.hasPrefix("scripts/") }
            .sorted()
            .map { Spec(label: "C7 scripts", path: $0, fenced: true) }
        // C8 插件规则：plugin/*.md（声明式文本，不执行代码）。
        specs += files.filter { $0.hasPrefix("plugin/") && $0.hasSuffix(".md") }
            .sorted()
            .map { Spec(label: "C8 plugin", path: $0, fenced: false) }

        var sections: [String] = []
        var omitted: [String] = []
        var remaining = budget.maxTotalChars
        for spec in specs {
            guard let raw = try? components.readFile(spec.path, version: version) else {
                continue
            }
            let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            // 空文件与二进制（NUL / 控制字符占多数）不挂载。
            guard !text.isEmpty, !looksBinary(text) else { continue }
            let header = "<!-- RSI 组件 \(spec.label)：\(spec.path) -->"
            guard remaining > header.count else {
                omitted.append(spec.path)
                continue
            }
            let allowance = min(budget.maxCharsPerFile, remaining - header.count)
            guard allowance > 0 else {
                omitted.append(spec.path)
                continue
            }
            let (body, dropped) = truncate(text, to: allowance)
            remaining -= header.count + body.count
            sections.append(header + "\n" + (spec.fenced ? fenced(body) : body))
            if dropped > 0 {
                sections.append("<!-- \(truncationMarker)：\(spec.path) 超出单文件预算，"
                                + "剩余 \(dropped) 字符未挂载 -->")
            }
        }
        guard !sections.isEmpty else { return "" }
        var out = "\n\n<!-- RSI harness v\(version) 自动挂载段（可编辑组件树）-->\n"
            + sections.joined(separator: "\n\n")
        if !omitted.isEmpty {
            out += "\n\n<!-- \(truncationMarker)：总预算 \(budget.maxTotalChars) 字符已用尽，"
                + "未挂载 \(omitted.joined(separator: "、")) -->"
        }
        return out
    }

    /// 按字符预算截断，返回（保留文本, 被丢弃字符数）。
    private static func truncate(_ text: String, to limit: Int) -> (String, Int) {
        guard text.count > limit else { return (text, 0) }
        return (String(text.prefix(limit)), text.count - limit)
    }

    /// 二进制探测：含 NUL，或控制字符占比过高。
    private static func looksBinary(_ text: String) -> Bool {
        if text.contains("\0") { return true }
        var control = 0
        var total = 0
        for scalar in text.unicodeScalars {
            total += 1
            if scalar.value < 0x20, scalar != "\n", scalar != "\t", scalar != "\r" {
                control += 1
            }
        }
        guard total > 0 else { return true }
        return Double(control) / Double(total) > 0.05
    }

    /// 代码围栏：围栏长度取内容中出现的最长反引号串 + 1，避免内容提前闭合围栏。
    private static func fenced(_ body: String) -> String {
        var longest = 0
        var current = 0
        for ch in body {
            if ch == "`" { current += 1; longest = max(longest, current) } else { current = 0 }
        }
        let fence = String(repeating: "`", count: max(3, longest + 1))
        return "\(fence)\n\(body)\n\(fence)"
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
    public static func recentTrajectories(limit: Int = 200) -> [Trajectory] {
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
        try await run(taskSpec: taskSpec, expectedArtifacts: [], workspace: workspace,
                      harnessVersion: harnessVersion, budget: budget)
    }

    /// 注入任务文本：任务规格 + 交付路径契约。
    /// 契约只补齐「交付物相对路径」这一半（检查器与交付物收集本来就按它判定），
    /// 不透露任何解法步骤；没有它，任务文本里的「交付目录」会让 agent 自建
    /// 子目录，把探针失败变成环境伪失败，污染失败签名与提案。
    static func taskText(taskSpec: String, expectedArtifacts: [String]) -> String {
        let artifacts = expectedArtifacts
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !artifacts.isEmpty else { return taskSpec }
        let list = artifacts.map { "- \($0)" }.joined(separator: "\n")
        return taskSpec + "\n\n<delivery_contract>\n"
            + "交付物必须按下列相对路径直接写在工作区根目录下"
            + "（不要自建子目录、不要改名、不要放进别的目录）：\n"
            + list + "\n</delivery_contract>"
    }

    public func run(taskSpec: String, expectedArtifacts: [String], workspace: URL,
                    harnessVersion: String, budget: ProbeBudget) async throws -> HeadlessResult {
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
        // 工具调用实时硬顶：此前只有 ProbeExecutor 的事后裁决（跑完才发现超限），
        // 失控探针会先把整段 GPU 时间烧完再记 0 分。给内核账本设 maxToolCalls+1：
        // 多留 1 次是为了不把「刚好用满预算、还能正常收尾」的探针提前截断，
        // 事后裁决口径（> maxToolCalls 判 budget_exhausted）保持不变。
        if budget.maxToolCalls > 0 {
            probeConfig.requestMaxToolCalls = budget.maxToolCalls + 1
        }

        // harness 版本挂载：版本树 always-on 文本拼入系统提示词。
        let mounted = HarnessMount.prompt(version: harnessVersion,
                                          components: HarnessComponents(root: componentsRoot))
        let callbacks = HeadlessProbeCallbacks(
            deadline: Date().addingTimeInterval(Double(budget.maxSeconds)),
            interactionGate: interactionGate, probeTag: probeTag,
            onLogLine: { [log] line in log(line) })
        let agent = Agent(llm: llm, config: probeConfig, callbacks: callbacks,
                          baseSystemPrompt: baseSystemPrompt + mounted,
                          harnessVersion: harnessVersion)
        defer { agent.close(closeLLM: false) }

        let start = Date()
        var crashed: String?
        do {
            _ = await agent.runIsolated(Self.taskText(taskSpec: taskSpec,
                                                     expectedArtifacts: expectedArtifacts))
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
