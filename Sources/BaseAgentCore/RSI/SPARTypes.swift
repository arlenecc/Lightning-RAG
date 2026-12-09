import Foundation

// MARK: - SPAR 核心数据类型
// 单模型 · 空闲后台 · 自探测 · Harness 递归自改进（RSI）的全部数据契约。
// 对应设计文档《RSI 方案 v3》：六角色共用同一模型，信息隔离由上层
// RoleSession 的 IsolationPolicy 保证；本文件只定义类型，不含任何逻辑。

// MARK: 枚举

/// 探针层级：fixed = 冻结回归哨兵；targeted = 针对已知弱点签名；novel = 新颖探测。
public enum ProbeTier: String, Codable, Sendable {
    case fixed
    case targeted
    case novel
}

/// 改进维度：INV = agent 如何工作（流程/工具/完成度）；DOM = 从业者知道什么（领域知识）。
public enum Scope: String, Codable, Sendable {
    case INV
    case DOM
}

/// harness 8 组件（文件级分解，与 Harness2 / SPAR C1–C8 一致）。
public enum ComponentId: String, Codable, CaseIterable, Sendable {
    case c1SystemPrompt = "systemprompt.md"
    case c2Guardrails = "guardrails.md"
    case c3Memory = "LongTermMEMORY.md"
    case c4ToolGuidance = "tool_guidance.md"
    case c5SubAgents = "sub_agents"
    case c6Skills = "skills"
    case c7Scripts = "scripts"
    case c8Plugin = "plugin"

    public var displayName: String {
        switch self {
        case .c1SystemPrompt: return "C1 系统提示"
        case .c2Guardrails: return "C2 护栏"
        case .c3Memory: return "C3 长期记忆"
        case .c4ToolGuidance: return "C4 工具指引"
        case .c5SubAgents: return "C5 子代理"
        case .c6Skills: return "C6 技能"
        case .c7Scripts: return "C7 脚本"
        case .c8Plugin: return "C8 插件"
        }
    }
}

/// 编辑操作。
public enum EditOp: String, Codable, Sendable {
    case create
    case modify
    case delete
}

/// 逐编辑归因结论。
public enum VerdictKind: String, Codable, Sendable, CaseIterable {
    case helped
    case hurt
    case noObservedEffect = "no_observed_effect"
    case confounded
}

/// 经验置信度。
public enum Confidence: String, Codable, Sendable {
    case high
    case medium
    case low
}

// MARK: 探针与检查

/// 单个探针的执行预算（超限即判失败/无效）。
public struct ProbeBudget: Codable, Sendable, Equatable {
    public var maxTurns: Int
    public var maxSeconds: Int
    public var maxToolCalls: Int

    public init(maxTurns: Int = 30, maxSeconds: Int = 300, maxToolCalls: Int = 100) {
        self.maxTurns = maxTurns
        self.maxSeconds = maxSeconds
        self.maxToolCalls = maxToolCalls
    }
}

/// 探针任务规格：自包含、可独立执行；对执行者注入，检查器另行生成。
public struct ProbeSpec: Codable, Sendable, Identifiable {
    public var probeId: String
    public var tier: ProbeTier
    public var domain: String
    /// 自包含任务描述（不得透露解法与检查方式）。
    public var taskSpec: String
    /// 可被确定性断言检验的成功条件。
    public var successCriteria: [String]
    /// 必须产出的文件/对象名（相对探针工作区）。
    public var expectedArtifacts: [String]
    public var budget: ProbeBudget
    /// 仅 targeted：对应的失败签名 id。
    public var targetSignature: String?
    public var createdCycle: Int
    public var retired: Bool
    /// true ⇒ 归入 held-out：对提案者永不可见，只作回归门与纵向基线。
    public var holdout: Bool

    public var id: String { probeId }

    public init(probeId: String, tier: ProbeTier, domain: String, taskSpec: String,
                successCriteria: [String], expectedArtifacts: [String],
                budget: ProbeBudget = ProbeBudget(), targetSignature: String? = nil,
                createdCycle: Int = 0, retired: Bool = false, holdout: Bool = false) {
        self.probeId = probeId
        self.tier = tier
        self.domain = domain
        self.taskSpec = taskSpec
        self.successCriteria = successCriteria
        self.expectedArtifacts = expectedArtifacts
        self.budget = budget
        self.targetSignature = targetSignature
        self.createdCycle = createdCycle
        self.retired = retired
        self.holdout = holdout
    }
}

/// 检查器判定结果。断言字典以断言名为键，供上层归因。
public struct CheckResult: Codable, Sendable, Equatable {
    public var passed: Bool
    /// ∈ [0,1]，等于通过断言数 / 总断言数。
    public var score: Double
    public var reasons: [String]
    public var assertions: [String: Bool]

    public init(passed: Bool, score: Double, reasons: [String] = [],
                assertions: [String: Bool] = [:]) {
        self.passed = passed
        self.score = min(1, max(0, score))
        self.reasons = reasons
        self.assertions = assertions
    }

    /// 由断言字典聚合出统一结果（全部通过才算 passed）。
    public static func fromAssertions(_ assertions: [String: Bool],
                                      reasons: [String] = []) -> CheckResult {
        let passedCount = assertions.values.filter { $0 }.count
        let total = assertions.count
        return CheckResult(passed: !assertions.values.contains(false),
                           score: total > 0 ? Double(passedCount) / Double(total) : 0,
                           reasons: reasons, assertions: assertions)
    }
}

// MARK: 轨迹与工具调用记录

/// 可定位的轨迹时刻（提案引用证据的最小单位）。
public struct TraceMoment: Codable, Sendable, Equatable {
    public var probeId: String
    public var step: Int
    public var description: String

    public init(probeId: String, step: Int, description: String) {
        self.probeId = probeId
        self.step = step
        self.description = description
    }
}

/// 一次工具调用的完整记录（全量工具日志的统一结构，供挖掘与探针轨迹复用）。
/// shell_run / code_run 另有一份 ShellOutputLog 原始字节旁路；这里的 output
/// 是进上下文前的结构化结果，两者互不替代。
public struct ToolCallRecord: Codable, Sendable {
    /// ISO8601 时间戳。
    public var ts: String
    /// 归属请求的 trace id（与 AgentTrace 同源，可跨日志关联）。
    public var traceId: String?
    /// 工具名。
    public var name: String
    /// 原始参数 JSON（`__raw__` 等内部键已剔除）。
    public var arguments: String
    public var success: Bool
    /// 完整输出；超过 `ToolCallLog.maxOutputCharsPerRecord` 时截断并置 truncated。
    public var output: String
    public var error: String
    public var errorKind: String?
    public var metrics: [String: Double]
    public var durationMs: Int
    public var truncated: Bool
    /// RSI 会话归属（user = 真实用户会话；probe = 探针执行）。旧记录缺省 nil。
    public var sessionKind: String?
    /// 探针执行归属（仅 sessionKind == "probe" 时存在）。
    public var probeId: String?
    public var harnessVersion: String?
    public var rep: Int?

    public init(ts: String, traceId: String? = nil, name: String,
                arguments: String, success: Bool, output: String,
                error: String = "", errorKind: String? = nil,
                metrics: [String: Double] = [:], durationMs: Int = 0,
                truncated: Bool = false, sessionKind: String? = nil,
                probeId: String? = nil, harnessVersion: String? = nil,
                rep: Int? = nil) {
        self.ts = ts
        self.traceId = traceId
        self.name = name
        self.arguments = arguments
        self.success = success
        self.output = output
        self.error = error
        self.errorKind = errorKind
        self.metrics = metrics
        self.durationMs = durationMs
        self.truncated = truncated
        self.sessionKind = sessionKind
        self.probeId = probeId
        self.harnessVersion = harnessVersion
        self.rep = rep
    }
}

/// 探针执行终态。
public struct TerminalState: Codable, Sendable, Equatable {
    public var steps: Int
    public var elapsedSec: Double
    /// completed / budget_exhausted / timed_out / cancelled / crashed。
    public var exit: String

    public init(steps: Int, elapsedSec: Double, exit: String) {
        self.steps = steps
        self.elapsedSec = elapsedSec
        self.exit = exit
    }
}

/// 一次探针执行的完整轨迹：工具调用序列 + 交付物 + 终态 + 检查结果。
public struct Trajectory: Codable, Sendable {
    public var probeId: String
    public var harnessVersion: String
    public var rep: Int
    public var toolCalls: [ToolCallRecord]
    /// 交付物：相对路径 → 内容（小文件直存；大文件存路径）。
    public var deliverables: [String: String]
    public var terminalState: TerminalState
    public var check: CheckResult

    public var passed: Bool { check.passed }

    public init(probeId: String, harnessVersion: String, rep: Int,
                toolCalls: [ToolCallRecord], deliverables: [String: String],
                terminalState: TerminalState, check: CheckResult) {
        self.probeId = probeId
        self.harnessVersion = harnessVersion
        self.rep = rep
        self.toolCalls = toolCalls
        self.deliverables = deliverables
        self.terminalState = terminalState
        self.check = check
    }
}

// MARK: 失败签名

/// (c, q, m) 三元组：终端验证原因 / 行为因果状态 / 抽象可复用机制。
public struct FailureSignature: Codable, Sendable, Identifiable {
    public var signatureId: String
    /// 终端验证层原因：检查器最终拒绝了什么。
    public var c: String
    /// 相关 agent 行为的因果状态：该行为如何导致被拒。
    public var q: String
    /// 抽象的可复用机制（跨任务可复现的行为模式名）。
    public var m: String
    /// 该簇轨迹数；support < 2 的簇丢弃。
    public var support: Int
    public var representativeMoments: [TraceMoment]
    /// false = 任务过难/环境不稳定/模型能力上限，不进提案证据。
    public var actionable: Bool
    public var suggestedScope: Scope

    public var id: String { signatureId }

    public init(signatureId: String, c: String, q: String, m: String, support: Int,
                representativeMoments: [TraceMoment], actionable: Bool,
                suggestedScope: Scope) {
        self.signatureId = signatureId
        self.c = c
        self.q = q
        self.m = m
        self.support = support
        self.representativeMoments = representativeMoments
        self.actionable = actionable
        self.suggestedScope = suggestedScope
    }
}

// MARK: 提案

/// 单个 harness 编辑（落在可编辑面上）。
public struct HarnessEdit: Codable, Sendable, Equatable {
    public var component: ComponentId
    /// 相对组件树的文件路径。
    public var filePath: String
    public var op: EditOp
    /// 人读的变更说明/上下文 diff（审计用；应用时不解析）。
    public var diff: String
    /// create/modify 时的新文件完整内容（纯 Swift 实现整文件替换，
    /// 不引入 patch 库）；delete 时为 nil。
    public var content: String?

    public init(component: ComponentId, filePath: String, op: EditOp,
                diff: String, content: String? = nil) {
        self.component = component
        self.filePath = filePath
        self.op = op
        self.diff = diff
        self.content = content
    }
}

/// 变更 manifest：自我声明的预测，下一周期用新证据回验（可证伪契约）。
public struct Manifest: Codable, Sendable, Equatable {
    public var failurePattern: String
    /// 预测会被修复的探针 id 列表（必须是已注册且非 held-out 探针）。
    public var predictedFixes: [String]
    /// 预测可能回归的探针 id 列表。
    public var predictedRegressions: [String]

    public init(failurePattern: String, predictedFixes: [String] = [],
                predictedRegressions: [String] = []) {
        self.failurePattern = failurePattern
        self.predictedFixes = predictedFixes
        self.predictedRegressions = predictedRegressions
    }
}

/// 一个提案 = 编辑集合 + manifest + 证据引用。
public struct Proposal: Codable, Sendable, Identifiable {
    public var proposalId: String
    public var scope: Scope
    public var targetSignature: String
    public var edits: [HarnessEdit]
    public var manifest: Manifest
    public var traceCitations: [TraceMoment]

    public var id: String { proposalId }

    public init(proposalId: String, scope: Scope, targetSignature: String,
                edits: [HarnessEdit], manifest: Manifest,
                traceCitations: [TraceMoment]) {
        self.proposalId = proposalId
        self.scope = scope
        self.targetSignature = targetSignature
        self.edits = edits
        self.manifest = manifest
        self.traceCitations = traceCitations
    }
}

// MARK: 证据与编辑历史（挖掘/提案的输入契约）

/// 证据包：只含证据（模式 + 轨迹时刻 + 需保留的通过行为），不含任何修复指示。
public struct EvidenceBundle: Codable, Sendable {
    public var harnessVersion: String
    public var signatures: [FailureSignature]
    /// 需保留的通过行为记录（人读文本，一行一条）。
    public var passingBehaviors: [String]

    public init(harnessVersion: String, signatures: [FailureSignature],
                passingBehaviors: [String] = []) {
        self.harnessVersion = harnessVersion
        self.signatures = signatures
        self.passingBehaviors = passingBehaviors
    }
}

/// 历史已尝试编辑（含成败），供提案者避免重蹈覆辙。
public struct EditHistoryEntry: Codable, Sendable, Equatable {
    public var proposalId: String
    public var component: ComponentId
    public var filePath: String
    public var op: EditOp
    /// accepted / rejected / rolled_back。
    public var outcome: String
    public var cycle: Int

    public init(proposalId: String, component: ComponentId, filePath: String,
                op: EditOp, outcome: String, cycle: Int) {
        self.proposalId = proposalId
        self.component = component
        self.filePath = filePath
        self.op = op
        self.outcome = outcome
        self.cycle = cycle
    }
}

public struct EditHistory: Codable, Sendable {
    public var entries: [EditHistoryEntry]

    public init(entries: [EditHistoryEntry] = []) {
        self.entries = entries
    }

    /// 一行一条的人读摘要（最近优先），供提案者提示词注入。
    public func summarize(limit: Int = 50) -> [String] {
        entries.suffix(limit).reversed().map {
            "[周期\($0.cycle)][\($0.outcome)] \($0.proposalId) \($0.op.rawValue) "
                + "\($0.component.rawValue)/\($0.filePath)"
        }
    }
}

// MARK: 验收 / 回验 / 归因 / 经验

public struct AcceptanceDecision: Codable, Sendable, Equatable {
    public var accepted: Bool
    /// held-in 均值差。
    public var deltaIn: Double
    /// held-out 均值差。
    public var deltaOut: Double
    public var significantRegression: Bool
    public var reason: String

    public init(accepted: Bool, deltaIn: Double, deltaOut: Double,
                significantRegression: Bool, reason: String) {
        self.accepted = accepted
        self.deltaIn = deltaIn
        self.deltaOut = deltaOut
        self.significantRegression = significantRegression
        self.reason = reason
    }
}

/// 修复预测的回验证据状态。undetermined = 本周期无对应探针证据，
/// 不得当作「已验证」自动 keep。
public enum BackcheckFixStatus: String, Codable, Sendable {
    case verified
    case unfulfilled
    case undetermined
}

public struct BackcheckResult: Codable, Sendable, Equatable {
    public var proposalId: String
    public var predictedFixVerified: Bool
    public var predictedRegressionHit: Bool
    /// keep / rollback / undetermined。
    public var action: String
    /// 修复预测的证据状态（兼容旧记录时按 verified 处理）。
    public var fixStatus: BackcheckFixStatus

    public init(proposalId: String, predictedFixVerified: Bool,
                predictedRegressionHit: Bool, action: String,
                fixStatus: BackcheckFixStatus = .verified) {
        self.proposalId = proposalId
        self.predictedFixVerified = predictedFixVerified
        self.predictedRegressionHit = predictedRegressionHit
        self.action = action
        self.fixStatus = fixStatus
    }

    private enum CodingKeys: String, CodingKey {
        case proposalId, predictedFixVerified, predictedRegressionHit, action, fixStatus
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        proposalId = try c.decode(String.self, forKey: .proposalId)
        predictedFixVerified = try c.decode(Bool.self, forKey: .predictedFixVerified)
        predictedRegressionHit = try c.decode(Bool.self, forKey: .predictedRegressionHit)
        action = try c.decode(String.self, forKey: .action)
        fixStatus = try c.decodeIfPresent(BackcheckFixStatus.self, forKey: .fixStatus) ?? .verified
    }
}

public struct Verdict: Codable, Sendable, Equatable {
    public var proposalId: String
    public var component: String
    public var change: String
    public var observed: String
    public var verdict: VerdictKind

    public init(proposalId: String, component: String, change: String,
                observed: String, verdict: VerdictKind) {
        self.proposalId = proposalId
        self.component = component
        self.change = change
        self.observed = observed
        self.verdict = verdict
    }
}

/// 经验库条目：cue（情境形状）+ lesson（可执行操作）+ 证据与置信度。
public struct ExperienceEntry: Codable, Sendable, Identifiable {
    public var entryId: String
    /// 适用情境的「形状」，使其能在不同任务上触发；不是本任务事实。
    public var cue: String
    /// 可执行、可校验的操作，必须指名所涉组件。
    public var lesson: String
    public var component: String
    /// 所依赖的 edit 行与执行对比引用。
    public var evidence: [String]
    public var confidence: Confidence
    public var createdCycle: Int
    public var lastTriggeredCycle: Int
    public var netGain: Double

    public var id: String { entryId }

    public init(entryId: String, cue: String, lesson: String, component: String,
                evidence: [String], confidence: Confidence, createdCycle: Int,
                lastTriggeredCycle: Int = 0, netGain: Double = 0) {
        self.entryId = entryId
        self.cue = cue
        self.lesson = lesson
        self.component = component
        self.evidence = evidence
        self.confidence = confidence
        self.createdCycle = createdCycle
        self.lastTriggeredCycle = lastTriggeredCycle
        self.netGain = netGain
    }
}

// MARK: 评测（P3 evaluation/，md §8）

/// 评测分集：held_in 对提案者可见（定向改进目标）；held_out 是回归哨兵与纵向基线。
public enum Split: String, Codable, Sendable, CaseIterable {
    case heldIn = "held_in"
    case heldOut = "held_out"
}

/// 评测报告（md §8 EvalReport）。
public struct EvalReport: Codable, Sendable, Equatable {
    public var harnessVersion: String
    /// split -> probe_id -> 平均分（reps 次重复执行的均值）。
    public var splitScores: [String: [String: Double]]
    /// split -> 分集聚合分（该分集内探针均值的均值）。
    public var aggregate: [String: Double]
    public var reps: Int

    public init(harnessVersion: String, splitScores: [String: [String: Double]] = [:],
                aggregate: [String: Double] = [:], reps: Int = 1) {
        self.harnessVersion = harnessVersion
        self.splitScores = splitScores
        self.aggregate = aggregate
        self.reps = reps
    }

    /// 某探针在某分集的平均分。
    public func probeScore(_ probeId: String, split: Split) -> Double? {
        splitScores[split.rawValue]?[probeId]
    }

    /// 某分集的聚合分。
    public func mean(_ split: Split) -> Double? {
        aggregate[split.rawValue]
    }
}

/// 一次评测套件：报告 + 全部轨迹明细（回验/归因/落账用）+ 非致命异常记录。
public struct SuiteResult: Codable, Sendable {
    public var report: EvalReport
    public var trajectories: [Trajectory]
    /// 执行过程中的非致命异常（单次 run 抛错、fixture 缺失等），不影响其它探针。
    public var violations: [String]

    public init(report: EvalReport, trajectories: [Trajectory],
                violations: [String] = []) {
        self.report = report
        self.trajectories = trajectories
        self.violations = violations
    }

    /// 探针在本套件中的通过判定：存在轨迹且全部重复通过。
    public func probePassed(_ probeId: String) -> Bool {
        let reps = trajectories.filter { $0.probeId == probeId }
        return !reps.isEmpty && reps.allSatisfy(\.passed)
    }

    /// 探针在本套件中的失败判定：任一重复执行未通过。
    public func probeFailed(_ probeId: String) -> Bool {
        let reps = trajectories.filter { $0.probeId == probeId }
        return !reps.isEmpty && reps.contains { !$0.passed }
    }
}

// MARK: 谱系与周期报告

/// 只追加谱系节点：每次合并/回滚/晋升都落一个节点。
public struct LineageNode: Codable, Sendable, Identifiable {
    public var version: String
    public var parent: String?
    public var cycle: Int
    public var appliedProposals: [String]
    public var deltaIn: Double
    public var deltaOut: Double
    /// accepted / rejected / rolled_back / promoted（经验晋升）。
    public var decision: String
    public var timestamp: String

    public var id: String { version }

    public init(version: String, parent: String?, cycle: Int,
                appliedProposals: [String], deltaIn: Double, deltaOut: Double,
                decision: String, timestamp: String) {
        self.version = version
        self.parent = parent
        self.cycle = cycle
        self.appliedProposals = appliedProposals
        self.deltaIn = deltaIn
        self.deltaOut = deltaOut
        self.decision = decision
        self.timestamp = timestamp
    }
}

/// 周期报告（落 reports/cycle_<id>.json，含违规记录）。
public struct CycleReport: Codable, Sendable {
    public var cycle: Int
    public var probesRun: Int
    public var signaturesMined: Int
    public var proposals: Int
    public var passedValidity: Int
    public var accepted: Int
    public var rolledBack: Int
    public var hBefore: String
    public var hAfter: String
    public var librarySize: Int
    public var novelFindings: [String]
    public var violations: [String]
    /// true ⇒ 周期因用户交互抢占在探针边界中断（已保存检查点，下次空闲续跑）。
    public var interrupted: Bool

    public init(cycle: Int, probesRun: Int = 0, signaturesMined: Int = 0,
                proposals: Int = 0, passedValidity: Int = 0, accepted: Int = 0,
                rolledBack: Int = 0, hBefore: String = "", hAfter: String = "",
                librarySize: Int = 0, novelFindings: [String] = [],
                violations: [String] = [], interrupted: Bool = false) {
        self.cycle = cycle
        self.probesRun = probesRun
        self.signaturesMined = signaturesMined
        self.proposals = proposals
        self.passedValidity = passedValidity
        self.accepted = accepted
        self.rolledBack = rolledBack
        self.hBefore = hBefore
        self.hAfter = hAfter
        self.librarySize = librarySize
        self.novelFindings = novelFindings
        self.violations = violations
        self.interrupted = interrupted
    }
}
