import Foundation

// MARK: - 计划（L2.5：任务级「目标 + 路径」）

/// 计划步骤状态。done/blocked/skipped 都是终态；pending/doing 是非终态。
private let planOpenStatuses: Set<String> = ["pending", "doing"]
private let planStatuses: Set<String> = ["pending", "doing", "done", "blocked", "skipped"]
// 每步标题/备注的长度上限（计划每轮都要回注，不能无限膨胀）。
private let maxPlanSteps = 20
private let maxStepTitle = 120
private let maxStepNote = 200
private let maxPlanGoal = 300
// 状态标记（省 token：一个字符表示一步）。
private let planMarks: [String: String] = [
    "done": "✓", "doing": "▶", "pending": " ", "blocked": "✗", "skipped": "⊘",
]

/// 把一份 plan 渲染成紧凑多行文本（纯函数版，UI 面板可直接使用）。
public func renderPlanDict(_ plan: Plan?) -> String {
    guard let plan else { return "" }
    var lines: [String] = []
    if !plan.goal.isEmpty {
        lines.append("Goal: \(plan.goal)")
    }
    var current = ""
    for step in plan.steps {
        let mark = planMarks[step.status] ?? " "
        var line = "- [\(mark)] \(step.id). \(step.title)"
        if let deps = step.dependsOn, !deps.isEmpty {
            line += " ← \(deps.joined(separator: ","))"
        }
        if !step.note.isEmpty {
            line += "  # \(step.note)"
        }
        lines.append(line)
        if step.status == "doing" && current.isEmpty {
            current = "\(step.id). \(step.title)"
        }
    }
    if !current.isEmpty {
        lines.append("Now: \(current)")
    }
    let openSteps = plan.steps.filter { planOpenStatuses.contains($0.status) }
    if !openSteps.isEmpty {
        lines.append("Remaining: \(openSteps.count) step(s) not finished")
    }
    return lines.joined(separator: "\n")
}

/// 把模型传来的 plan 归一化为确定结构；非法返回 nil。
///
/// 计划是「模型自述、内核依赖」的数据 —— 内核的「未完成步骤不得收尾」门
/// 要读它，因此必须容忍脏输入。
public func normalizePlan(_ data: JSONValue) -> Plan? {
    guard let dict = data.objectValue else { return nil }
    let goal = String((dict["goal"]?.stringValue ?? "")
        .trimmingCharacters(in: .whitespacesAndNewlines).prefix(maxPlanGoal))

    var rawSteps = dict["steps"]
    // 本地模型常把 steps 作为 JSON 字符串传入（双重编码）；宽容解析。
    if case .string(let encoded)? = rawSteps {
        rawSteps = JSONValue.parse(encoded)
    }
    guard let stepValues = rawSteps?.arrayValue else { return nil }

    var steps: [PlanStep] = []
    for (offset, item) in stepValues.prefix(maxPlanSteps).enumerated() {
        let defaultID = "\(offset + 1)"
        let title: String
        let status: String
        let note: String
        let id: String
        var dependsOn: [String]? = nil
        switch item {
        case .object(let obj):
            title = String((obj["title"]?.stringValue ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines).prefix(maxStepTitle))
            status = (obj["status"]?.stringValue ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            note = String((obj["note"]?.stringValue ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines).prefix(maxStepNote))
            id = obj["id"]?.stringValue ?? defaultID
            // 依赖（可选）：数组或逗号分隔字符串；只保留非空 id。
            let raw = obj["depends_on"] ?? obj["dependsOn"]
            let deps: [String]
            if let list = raw?.arrayValue {
                deps = list.compactMap(\.stringValue)
            } else if let text = raw?.stringValue {
                deps = text.split(separator: ",").map {
                    $0.trimmingCharacters(in: .whitespacesAndNewlines)
                }
            } else {
                deps = []
            }
            let cleaned = deps.filter { !$0.isEmpty && $0 != id }
            dependsOn = cleaned.isEmpty ? nil : cleaned
        case .string(let s):
            title = String(s.trimmingCharacters(in: .whitespacesAndNewlines).prefix(maxStepTitle))
            status = ""
            note = ""
            id = defaultID
        default:
            continue
        }
        if title.isEmpty { continue }
        steps.append(PlanStep(
            id: id,
            title: title,
            status: planStatuses.contains(status) ? status : "pending",
            note: note,
            dependsOn: dependsOn
        ))
    }
    guard !steps.isEmpty else { return nil }
    return Plan(goal: goal, steps: steps)
}

// MARK: - Session

/// 历史容器 + 工作记忆 + L3 折叠。
///
/// 内核不持有 `_history`。每一轮交给 Session，由 Session 决定模型能看到什么：
///
///     [system]
///       + L3 折叠区（旧轮 → 一行摘要，同类项合并）
///       + 最近 K 轮原文（保头保尾，工具输出已过 L1）
///       + 本轮 user 消息（= 锚点提示 + next_prompt）
///
/// 因为轮次是整轮丢弃的，`tool` 消息永远不会与它的 `assistant(tool_calls)`
/// 分离（否则 OpenAI 兼容服务会 400）。
public final class Session: @unchecked Sendable {
    public let budget: ContextBudget
    public let rawTurns: Int
    public let maxDigestLines: Int

    public var turns: [TurnRecord] = []
    /// key_info / checkpoint / 临时事实。
    public var working: [String: JSONValue] = [:]
    /// 当前请求是寒暄/能力问询时，抑制旧任务的 key_info / 计划 / 任务边界提示
    /// 回注；状态本身不清空，明确「继续上次任务」的请求会重新放行。
    public var suppressTaskContextForCurrentRequest = false
    /// 本次用户请求的原始输入（由 `KernelLoop.run()` 在开头写入）。
    ///
    /// `anchorPrompt` 用它做「当前任务锚点」：折叠会把含用户问题的轮摘要成
    /// 一行工具名（digestLine 不保留 prompt 原文），模型随即丢失目标——
    /// 实测表现为「问 A 书却反复检索上一任务的书名」。锚点每轮重注、
    /// 不进折叠窗口，保证目标永不因折叠丢失。
    public var currentRequestInput: String = ""
    /// CONSOLIDATE 态主动折叠后留下的摘要行（这些 TurnRecord 已从 turns 移除）。
    public private(set) var extraDigest: [String] = []

    public private(set) var turnIndex: Int = 0
    /// 已被折叠的轮数（统计用）。
    public var foldedCount: Int = 0
    /// 计划版本号：setPlan / clearPlan 每次变化递增。
    /// Agent 用「本轮前后版本是否变化」判断这次请求是否真正用过计划，
    /// 从而避免给寒暄/简单查询提示固化技能。
    public private(set) var planRevision = 0
    /// 因摘要区超限被真正丢弃的行数（用于省略标记的累计值）。
    private var digestDropped = 0
    /// 上次发出「稳定 raw 窗口越顶」告警的轮次；用于节流，避免段内每轮刷屏。
    private var lastOldSlidingWarnTurn: Int = -1000

    /// 改进1/2：每轮 `finishTurn` 后由 Agent 注入的「历史全文落盘」回调。
    ///
    /// 必须挂在**存储层写入点而非 run 末尾**：CONSOLIDATE 会清空 `turns`，
    /// 若在请求末尾统一取 `session.turns`，被丢弃的轮全文就永久丢失；
    /// 而这里每轮结束时该轮数据仍完整，且早于任何折叠。
    /// 回调只做 O(1) 追加 I/O，不进入上下文、不占内存。
    public var onTurnFinished: ((TurnRecord) -> Void)?

    public init(budget: ContextBudget, rawTurns: Int = 2, maxDigestLines: Int = 20) {
        self.budget = budget
        self.rawTurns = max(0, rawTurns)
        self.maxDigestLines = max(5, maxDigestLines)
    }

    // MARK: 会话快照（显式保存/恢复；默认不自动恢复，保护 KV 前缀）

    public func makeSnapshot() -> SessionSnapshot {
        SessionSnapshot(
            turns: turns.map { rec in
                SessionTurnSnapshot(
                    index: rec.index, prompt: rec.prompt,
                    assistantText: rec.assistantText, rawContent: rec.rawContent,
                    toolCalls: rec.toolCalls,
                    toolResults: rec.toolResults.map {
                        SessionToolResultSnapshot(id: $0.id, name: $0.name,
                                                  content: $0.content,
                                                  kernelNote: $0.kernelNote)
                    },
                    summary: rec.summary, tokens: rec.tokens, images: rec.images)
            },
            working: working, extraDigest: extraDigest,
            foldedCount: foldedCount, turnIndex: turnIndex,
            planRevision: planRevision)
    }

    /// 折叠边界注入摘要（记忆召回用）。仅由已失效 KV 的边界调用。
    /// 同前缀的召回行替换而非反复追加，避免多次折叠把旧摘要挤出摘要区。
    public func appendDigest(_ lines: [String]) {
        for line in lines {
            let key = String(line.prefix(20))
            if let index = extraDigest.firstIndex(where: { $0.hasPrefix(key) }) {
                extraDigest[index] = line
            } else {
                extraDigest.append(line)
            }
        }
        compactDigest()
    }

    /// 从快照恢复，返回是否真的替换了历史。调用方仅在返回 true 时
    /// `invalidateKVCache()`，避免版本不符时无谓触发全量 prefill。
    @discardableResult
    public func restore(from snapshot: SessionSnapshot) -> Bool {
        // 空快照不能覆盖活跃会话：否则当前历史被清空，还会白白触发一次
        // invalidateKVCache → 全量 prefill（用户可见的响应变慢）。
        guard snapshot.version == 1,
              !(snapshot.turns.isEmpty && snapshot.working.isEmpty
                && snapshot.extraDigest.isEmpty) else { return false }
        turns = snapshot.turns.map { s in
            TurnRecord(
                index: s.index, prompt: s.prompt,
                assistantText: s.assistantText, rawContent: s.rawContent,
                toolCalls: s.toolCalls,
                toolResults: s.toolResults.map {
                    ToolResultRecord(id: $0.id, name: $0.name, content: $0.content,
                                     kernelNote: $0.kernelNote)
                },
                summary: s.summary, tokens: s.tokens, images: s.images)
        }
        working = snapshot.working
        extraDigest = snapshot.extraDigest
        foldedCount = snapshot.foldedCount
        turnIndex = snapshot.turnIndex
        planRevision = snapshot.planRevision
        return true
    }

    // MARK: 轮次生命周期

    public var currentTurn: Int { turnIndex }

    @discardableResult
    public func startTurn(prompt: String = "", images: [Data]? = nil) -> TurnRecord {
        turnIndex += 1
        let rec = TurnRecord(index: turnIndex, prompt: prompt, images: images)
        turns.append(rec)
        return rec
    }

    public func finishTurn(_ rec: TurnRecord,
                           assistantText: String = "",
                           toolCalls: [ToolCall] = [],
                           toolResults: [ToolResultRecord] = [],
                           summary: String = "",
                           rawContent: String = "") {
        rec.assistantText = assistantText
        rec.rawContent = rawContent
        rec.toolCalls = toolCalls
        rec.toolResults = toolResults
        rec.summary = summary
        rec.tokens = TokenEstimator.estimate(
            rec.prompt + rec.assistantText
                + rec.toolResults.map(\.content).joined()
        )
        // 一次性提示到此才真正消费：本轮 turn 已落地，提示不再需要回注。
        // 被 rollback 的轮不会走到这里，提示会继续保留给下一轮。
        working.removeValue(forKey: "__truncated__")
        working.removeValue(forKey: "__plan_boundary__")
        onTurnFinished?(rec)
    }

    /// 空轮/无效轮不占历史，直接回退。
    public func rollbackTurn() {
        if !turns.isEmpty {
            turns.removeLast()
        }
        turnIndex = max(0, turnIndex - 1)
    }

    // MARK: 工作记忆（L4 的落地位置）

    public func setKeyInfo(_ text: String) {
        working["key_info"] = .string(text)
        working["passed_sessions"] = .int(0)
    }

    public func getKeyInfo() -> String {
        working["key_info"]?.stringValue ?? ""
    }

    /// 追加一条折叠摘要行（兜底收缩 / L4 摘要用）。
    public func appendDigest(_ line: String) {
        extraDigest.append(line)
        compactDigest()
    }

    /// 摘要区超限时丢弃最老的行，并在头部维护一条省略标记。
    ///
    /// 标记本身占一行，因此需要多腾出一行；已有标记时先移除旧标记，
    /// 避免「先删再覆盖」额外丢掉一条真实摘要。
    private func compactDigest() {
        guard extraDigest.count > maxDigestLines else { return }
        let markerPrefix = "[…更早的 "
        let hadMarker = extraDigest.first?.hasPrefix(markerPrefix) == true
        let drop = extraDigest.count - maxDigestLines + 1
        let removingMarker = hadMarker ? 1 : 0
        extraDigest.removeFirst(drop)
        digestDropped += max(0, drop - removingMarker)
        extraDigest.insert("[…更早的 \(digestDropped) 轮已折叠省略]", at: 0)
    }

    public func setFact(_ key: String, _ value: JSONValue) {
        var facts: [String: JSONValue]
        if let obj = working["facts"]?.objectValue {
            facts = obj
        } else {
            facts = [:]
        }
        facts[key] = value
        working["facts"] = .object(facts)
    }

    public func clearWorking() {
        working.removeValue(forKey: "key_info")
        working.removeValue(forKey: "facts")
    }

    // MARK: 计划

    /// 写入计划（已由 normalizePlan 校验）。返回是否接受。
    ///
    /// 与 Python 一致，计划存放在 `working["plan"]`：它与 key_info 同生命周期
    /// （跨 run 存续、reset 清空），并随 anchorPrompt 每轮回注。
    @discardableResult
    public func setPlan(_ data: JSONValue) -> Bool {
        guard let normalized = normalizePlan(data) else { return false }
        working["plan"] = Self.planJSON(normalized)
        planRevision += 1
        return true
    }

    public func setPlan(_ value: Plan) {
        working["plan"] = Self.planJSON(value)
        planRevision += 1
    }

    public func getPlan() -> Plan? {
        guard let stored = working["plan"] else { return nil }
        return normalizePlan(stored)
    }

    public func clearPlan() {
        working.removeValue(forKey: "plan")
        planRevision += 1
    }

    /// 未完成的步骤（pending / doing）——反思门的判据。
    public func planOpenSteps() -> [PlanStep] {
        guard let plan = getPlan() else { return [] }
        return plan.steps.filter { planOpenStatuses.contains($0.status) }
    }

    // MARK: - 技能学习门控

    /// 当前计划下用户中途纠正/补充的累计状态。
    public struct SkillLearningSignal: Sendable {
        public var goal: String = ""
        public var guidanceTurns: Int = 0
        public var corrected: Bool = false
        public var supplemented: Bool = false
        public init() {}
    }

    private static let skillLearningKey = "__skill_learning"

    public func skillLearningSignal() -> SkillLearningSignal {
        guard let object = working[Self.skillLearningKey]?.objectValue else {
            return SkillLearningSignal()
        }
        var signal = SkillLearningSignal()
        signal.goal = object["goal"]?.stringValue ?? ""
        signal.guidanceTurns = object["turns"]?.intValue ?? 0
        signal.corrected = object["corrected"]?.boolValue ?? false
        signal.supplemented = object["supplemented"]?.boolValue ?? false
        return signal
    }

    /// 计划仍在进行时，用户又发来一条消息：记为一次介入；
    /// 命中纠正词或提供新的补充要求时分别标记。
    public func noteSkillGuidance(planGoal: String, corrective: Bool,
                                  supplemental: Bool = false) {
        var signal = skillLearningSignal()
        if signal.goal != planGoal {
            signal = SkillLearningSignal()
            signal.goal = planGoal
        }
        signal.guidanceTurns += 1
        signal.corrected = signal.corrected || corrective
        signal.supplemented = signal.supplemented || supplemental
        working[Self.skillLearningKey] = .object([
            "goal": .string(signal.goal),
            "turns": .int(signal.guidanceTurns),
            "corrected": .bool(signal.corrected),
            "supplemented": .bool(signal.supplemented),
        ])
    }

    public func resetSkillLearningSignal() {
        working.removeValue(forKey: Self.skillLearningKey)
    }

    /// 新技能落盘门控：计划至少 3 步、全部完成，且同一计划下用户中途
    /// 纠正或补充过要求。模型一轮直接做完的任务不学习；更新已有技能不走这里。
    public func isSkillLearningEligible(minimumSteps: Int = 3) -> Bool {
        guard let plan = getPlan(),
              plan.steps.count >= minimumSteps,
              plan.steps.allSatisfy({ $0.status == "done" }) else { return false }
        let signal = skillLearningSignal()
        guard signal.goal == plan.goal else { return false }
        return signal.corrected || signal.supplemented
    }

    /// 把计划渲染成紧凑的多行文本（每轮回注 + UI 面板共用）。
    public func renderPlan() -> String {
        renderPlanDict(getPlan())
    }

    private static func planJSON(_ plan: Plan) -> JSONValue {
        .object([
            "goal": .string(plan.goal),
            "steps": .array(plan.steps.map { step in
                .object([
                    "id": .string(step.id),
                    "title": .string(step.title),
                    "status": .string(step.status),
                    "note": .string(step.note),
                ])
            }),
        ])
    }

    // MARK: 锚点提示

    /// 下一轮 user 消息的正文。对应 GenericAgent 的 `_get_anchor_prompt`。
    ///
    /// - Parameters:
    ///   - extra: 本轮新增的注入（用户首问 / 训诫 / 续跑哨兵）。
    ///   - requestTurn: 本次用户请求内的第几个 THINK 轮（1 起）。首轮 `extra`
    ///     就是用户问题原文，无需重复锚点；后续轮用户问题可能已被折叠进
    ///     摘要区（digestLine 不保留 prompt 原文），必须重注锚点防跑丢。
    public func anchorPrompt(extra: String = "", requestTurn: Int = 1, everyN: Int = 8) -> String {
        var parts: [String] = []
        if !extra.isEmpty {
            parts.append(extra.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        parts.append("\n### [WORKING MEMORY]")
        parts.append("Current turn: \(turnIndex + 1)")
        // 任务锚点：当前请求的用户问题原文，每轮重注、不进折叠窗口。
        // 折叠只保留最近 2 轮原文，用户问题所在轮被摘除后模型只剩一行
        // 摘要——实测（2026-12-15 日志）表现为问 A 书却检索上一任务的书名。
        // 首轮 extra 已含问题原文，跳过以免重复。
        if requestTurn > 1, !currentRequestInput.isEmpty, !suppressTaskContextForCurrentRequest {
            let anchor = Self.singleLine(currentRequestInput, maxChars: 120)
            if !anchor.isEmpty {
                parts.append("[当前任务] 用户问题：\(anchor)（回答/检索以这个问题为准；"
                    + "上文 earlier 摘要与最近工具结果若与它无关，属于已完成的旧任务，不要沿用）")
            }
        }
        let suppressTaskContext = suppressTaskContextForCurrentRequest
        let keyInfo = suppressTaskContext ? "" : getKeyInfo()
        if !keyInfo.isEmpty {
            parts.append("<key_info>\(keyInfo)</key_info>")
        }
        // 计划紧随 key_info：这是「防止跑丢」的核心回注。
        let planText = suppressTaskContext ? "" : renderPlan()
        if !planText.isEmpty {
            parts.append("### [PLAN]\n\(planText)")
        }
        // 上一轮被轮次上限截断：必须让模型看到，否则它会以为任务已完成。
        if let truncated = working["__truncated__"]?.stringValue, !truncated.isEmpty {
            parts.append("[SYSTEM] \(truncated)")
        }
        // 任务边界提示：让模型在「新任务重建计划 / 继续旧任务」之间显式判断。
        if !suppressTaskContext,
           let boundary = working["__plan_boundary__"]?.stringValue, !boundary.isEmpty {
            parts.append("[SYSTEM] \(boundary)")
        }
        if let facts = working["facts"]?.objectValue, !facts.isEmpty {
            parts.append("<facts>\(compactJSON(.object(facts), maxChars: 600))</facts>")
        }
        // 周期性纪律（对应 GA 的 turn%13 / turn%31 / turn%175 注入）。
        let n = turnIndex + 1
        if n % 13 == 0 {
            parts.append(
                "[TIPS] 已运行多轮：调用 update_working_checkpoint 保存关键上下文；"
                + "停止无效重试，无进展就换策略（1) 探测物理边界 2) 回读相关 SOP/技能）。"
            )
        }
        if n % 31 == 0 {
            parts.append(
                "[TIPS] 把检查点/关键发现/已试过的方案写入**文件**，不要只放在工作记忆里。"
            )
        }
        // 只有真正建过计划的任务才提示固化技能。寒暄/简单查询没有计划，
        // 不应反复诱导模型询问「是否保存为技能」。
        if n % max(1, everyN * 2) == 0, getPlan() != nil {
            parts.append(
                "[TIPS] 长任务：计划至少 3 步、用户中途纠正或补充并全部完成后，"
                    + "才用 skill_tools(op=\"save\") 固化；"
                + "阶段性成果用 start_long_term_update 蒸馏进长期记忆。"
            )
        }
        return parts.joined(separator: "\n")
    }

    /// 单行化 + 截断：锚点/摘要行嵌入用。换行折叠成「␤」，避免把锚点行撑成多行。
    static func singleLine(_ text: String, maxChars: Int) -> String {
        let collapsed = text
            .replacingOccurrences(of: "\r", with: "")
            .replacingOccurrences(of: "\n", with: "␤")
            .trimmingCharacters(in: .whitespaces)
        guard collapsed.count > maxChars else { return collapsed }
        return String(collapsed.prefix(maxChars)) + "…"
    }

    // MARK: CONSOLIDATE：主动折叠
    //
    // 说明：`forceFold` / `foldForConsolidation` 是「摘要式折叠」的兼容 API，
    // 保留给测试与诊断观察。生产 CONSOLIDATE 走两条路径：
    // - 周期性/提前折叠：`discardHistory(keepingRecent:)`——摘掉旧轮、保留最近
    //   2~3 轮原文，**被摘轮的摘要行回注 `extraDigest`**（确定性折叠，不调 LLM）；
    // - >90% 自动收缩：`foldToRewatermark(targetRatio:)`——带回水线的逐轮折叠，
    //   同样把摘要行回注，直到预估占用降到回水目标以下。
    // `resetForFreshContext()` 只用于 context-limit 异常重试。

    /// 把最老的 n 轮从 `turns` 摘掉，摘要行留进 `extraDigest`。
    ///
    /// 整轮摘除（而不是摘单条消息）保证不会出现悬挂的 `tool` 消息。
    /// 返回实际折叠的轮数。
    @discardableResult
    public func forceFold(_ n: Int = 1) -> Int {
        var folded = 0
        for _ in 0..<max(0, n) {
            if turns.isEmpty { break }
            extraDigest.append(turns.removeFirst().digestLine())
            folded += 1
        }
        compactDigest()
        if folded > 0 {
            foldedCount += folded
        }
        return folded
    }

    /// CONSOLIDATE 的折叠策略：**存储层**落地 —— 把 `turns` 真正压缩进 `extraDigest`，
    /// 折到只剩最近一轮，给下一个周期留满 raw 窗口。
    ///
    /// 与 `windows()`（渲染层，只决定当轮怎么渲染、不改 `turns`）不同，这里是唯一
    /// 会**缩小 `turns` 数组**的地方；不这么做，`turns` 无限增长（内存 + 每轮计算成本），
    /// 且一旦累计轮数超过 `rawTurns`，最老原文轮滑进 `old` 被重新编码 → 逐轮废 KV。
    ///
    /// 为什么折到「只剩最近一轮」而不是只折已摘要区（`old`）？因为段内 `old` 本来就
    /// 为空（`rawTurns` 全覆盖），折 `old` = 折 0，存储永不收敛。把稳定的原文 token
    /// 换成摘要 token 必然改变前缀，但这是**一个周期仅一次**的塌陷；若只折 `old`，
    /// 则 `old` 会无限膨胀、最终逐轮塌陷，比一次重置更糟。
    /// 返回实际折叠的轮数。
    ///
    /// **不调用任何 LLM**：被折叠轮的摘要早在每轮模型响应时由 `Loop` 调
    /// `l2Summary(resp.content)` 生成并存进 `TurnRecord.summary`（优先模型 `<summary>`
    /// 协议输出，缺失时回退到首句/工具名）。这里只调 `digestLine()` 把**每条**被摘轮已存的
    /// 摘要行 `"[T{n}] <summary>"` 追加进 `extraDigest`——因此**不会只保留末轮摘要、
    /// 前面轮摘要全部丢失**：段内 8 轮全折时 8 条摘要一并入库，`extraDigest` 跨段累积成
    /// 常驻 `<earlier_context>`。唯一有损处是 `compactDigest` 的 `maxDigestLines`(默认 20) 封顶：
    /// 超出丢最老行并补 `"[…更早的 N 轮已折叠省略]"` 标记，属有意的历史保留上限，
    /// 而非每个周期只留一条摘要。L2/L3 折叠全程纯字符串收集，与 L4 蒸馏（单独 `DISTILL_SYSTEM`
    /// 请求，落长期记忆）完全正交。
    @discardableResult
    public func foldForConsolidation() -> Int {
        guard turns.count > 1 else { return 0 }
        return forceFold(turns.count - 1)
    }

    /// 只丢弃最老的 n 轮，**不生成任何摘要行**（不回注上下文）。
    /// 旧轮全文已由 `onTurnFinished` 逐轮落盘，L2 摘要 / L3 折叠历史负责长期维护。
    @discardableResult
    public func discardTurns(_ n: Int) -> Int {
        let count = min(max(0, n), turns.count)
        guard count > 0 else { return 0 }
        turns.removeFirst(count)
        foldedCount += count
        return count
    }

    /// 彻底清空历史轮与折叠摘要，下一轮从 system + 本轮输入重新开始。
    ///
    /// 目前只用于 `context-limit` 异常重试（需要最短上下文）。周期性主动
    /// 折叠走 `discardHistory(keepingRecent: 2)`（摘要行回注），>90% 收缩走
    /// `foldToRewatermark`。历史本身并未删除 —— 每轮 `finishTurn` 已把完整
    /// TurnRecord 落盘，L2/L3/L4 记忆层照常维护。
    @discardableResult
    public func resetForFreshContext() -> Int {
        let dropped = turns.count
        turns.removeAll(keepingCapacity: true)
        extraDigest.removeAll(keepingCapacity: true)
        digestDropped = 0
        foldedCount += dropped
        return dropped
    }

    /// 确定性折叠（带回注）：只保留最近 `keep` 轮原文，更早的轮从存储摘除，
    /// **每轮的摘要行回注 `extraDigest`**（`<earlier_context>`）。
    ///
    /// 周期性折叠（每 8 轮）与提前折叠共用。保留的 keep 轮让模型仍看得到紧邻
    /// 上文（刚返回的工具结果、刚给出的结论），避免折叠处上下文断裂；摘要行
    /// 回注让更早轮的关键信息仍可在 `<earlier_context>` 里检索到，不再完全丢失。
    /// 摘要行来自每轮模型响应时由 `Loop` 存入 `TurnRecord.summary` 的内容
    /// （优先 `<summary>` 协议输出，缺失时回退首句/工具名），全程不调 LLM。
    /// `compactDigest` 的 `maxDigestLines` 封顶回注区总量。
    /// KV 仍只重建一次（调用方折叠后 invalidateKV）。
    @discardableResult
    public func discardHistory(keepingRecent keep: Int) -> Int {
        var folded = 0
        while turns.count > max(0, keep) {
            extraDigest.append(turns.removeFirst().digestLine())
            folded += 1
            foldedCount += 1
        }
        if folded > 0 { compactDigest() }
        return folded
    }

    /// 带回水线的收缩折叠（>90% 触发）：从最老轮逐轮折叠（摘要行回注
    /// `extraDigest`），直到预估占用降到回水目标以下、或只剩 `keep` 轮原文。
    ///
    /// 回水目标 = 可用预算（`total − reserve`）× `targetRatio`。触发线是 90%，
    /// 默认 0.60 即「触发线下 30 个百分点」：收缩一次降到位，避免收缩后仍贴着
    /// 触发线、下一轮又立刻触发（shrinkGuard 很快烧完，且每轮都付一次 KV 重建）。
    /// 返回被折叠轮的摘要行（调用方可用于 memory.md / 落盘）。
    @discardableResult
    public func foldToRewatermark(targetRatio: Double = 0.60,
                                  keepingRecent keep: Int = 1) -> [String] {
        let usable = max(1, budget.total - budget.quota.reserve)
        let target = Int(Double(usable) * targetRatio)
        var lines: [String] = []
        while turns.count > max(0, keep) {
            let line = turns.removeFirst().digestLine()
            extraDigest.append(line)
            lines.append(line)
            foldedCount += 1
            compactDigest()
            if estimatedUsedTokens() <= target { break }
        }
        return lines
    }

    /// 收缩试算：system/tools 已记账部分 + 回注区（`extraDigest`）+ 剩余原文轮。
    /// 与 `buildMessages`/`windows()` 同源（`renderRaw` + `TokenEstimator`）；
    /// `earlier` 分类在折叠时点是旧值，这里直接按 `extraDigest` 现算。
    private func estimatedUsedTokens() -> Int {
        let fixed = budget.used("system") + budget.used("tools")
        let digest = l3Fold(extraDigest, maxLines: maxDigestLines)
        return fixed + TokenEstimator.estimate(digest)
            + TokenEstimator.estimate(Self.renderRaw(turns))
    }

    // MARK: 组装消息

    /// 切分 `(old, raw)` —— L3 的核心，**纯渲染层**决策。
    ///
    /// 本函数**只决定「这一轮发给模型时」哪些轮当摘要、哪些轮当原文**，
    /// **绝不修改存储的 `turns` 数组**：`turns` 逐轮累加，从不被这里裁掉。
    /// `old` 只在渲染层决定「哪些轮不发原文」：溢出的旧轮**直接丢弃**，不再折成
    /// 摘要回注；`<earlier_context>` 只由 `extraDigest` 产生（见 `buildMessages`）。
    ///
    /// `raw` = 最近 `rawTurns` 个**已完成**的轮 + 当前进行中的轮。
    /// `old` = 其余全部，折叠成摘要行。
    ///
    /// 只有真正逼近模型上下文硬顶（侵入 reserve）时才收缩 `raw`。
    /// 早先用「raw 软配额 40%」做收缩阈值，会把 raw 窗口压到 5~6 轮：
    /// 每新增一轮就有旧轮滑进 `<earlier_context>`（消息索引 1），
    /// 跨轮 KV 前缀每轮都失效、全量 prefill —— 这是「越聊越慢」的根因。
    ///
    /// 段内（两次 CONSOLIDATE 之间）`old` 恒为空、`rawTurns` 覆盖全部已完成轮，
    /// `extraDigest` 不变 → `<earlier_context>` 稳定 → KV 整段复用。
    /// 每 8 轮由 `discardHistory(keepingRecent: 2)`（存储层）摘掉旧轮、摘要行回注、
    /// 保留最近 2 轮原文；这里只负责渲染层切分，不改变存储。
    ///
    /// 裁剪时机边界（理解「何时裁 / 何时累积 / KV 何时失效」）：
    /// - 工具输出在**产出时**裁一次（L0 ≤20k 硬顶 + L1 动态 `maxChars`，见 `Loop` 捕获点），
    ///   以已裁剪字符串冻结进 `turn.toolResults`；`renderRaw` 注入时直接取、不二次裁 → 前缀稳定。
    /// - 对话轮在段内**逐轮累积、不重裁**：每轮 `raw` +1，前缀不变 → KV 整段复用；
    ///   仅当越过 `rawTurns`/`rawCeiling` 时最老轮滑入 `old` 被直接丢弃（不回注）。
    /// - 大裁是 CONSOLIDATE：每 `consolidateEvery` 轮 `discardHistory(keepingRecent: 2)`
    ///   摘掉旧轮、保留最近 2 轮原文，被摘轮的摘要行回注 `extraDigest` → 该轮前缀
    ///   变化、KV 重建一次，之后段内重新稳定；
    ///   `needsAutoShrink`（占用 >90%）则走 `foldToRewatermark`（回水到 60%）。
    func windows() -> (old: [TurnRecord], raw: [TurnRecord]) {
        guard let current = turns.last else { return ([], []) }
        let completed = Array(turns.dropLast())
        var keep = min(rawTurns, completed.count)
        // 硬顶 = 总预算 − 输出预留 − 其它区实际占用；不再参考 raw 软配额。
        let nonRaw = budget.used("system") + budget.used("earlier") + budget.used("tools")
        let rawCeiling = max(0, budget.total - budget.quota.reserve - nonRaw)
        while keep > 0 {
            let slice = Array(completed.suffix(keep)) + [current]
            if budget.calibrated(TokenEstimator.estimate(Self.renderRaw(slice))) <= rawCeiling {
                break
            }
            keep -= 1
        }
        let old = keep > 0 ? Array(completed.dropLast(keep)) : completed
        let raw = (keep > 0 ? Array(completed.suffix(keep)) : []) + [current]
        return (old, raw)
    }

    /// 只估算：把**全部**已完成轮 + 当前轮都发出去，是否会越过 raw 硬顶。
    ///
    /// 段内在 `buildMessages` 之前用它触发「提前折叠」，避免 `windows()`
    /// 逐轮减 keep 删掉已完成轮 —— 那会让消息前缀每轮分叉、KV 全量 prefill。
    /// 不修改任何状态，可安全地每轮调用；`windows()` 的减 keep 只作为
    /// 提前折叠后仍超顶时的最后硬保护。
    public func rawWouldExceedCeiling(systemTokens: Int) -> Bool {
        guard let current = turns.last else { return false }
        let completed = Array(turns.dropLast())
        let earlierTokens = budget.calibrated(TokenEstimator.estimate(
            l3Fold(extraDigest, maxLines: maxDigestLines)))
        // 入参 systemTokens 是原始估算值；此处与其它区一致按校准系数放大。
        let nonRaw = budget.calibrated(systemTokens) + earlierTokens + budget.used("tools")
        let ceiling = max(0, budget.total - budget.quota.reserve - nonRaw)
        return budget.calibrated(TokenEstimator.estimate(
            Self.renderRaw(completed + [current]))) > ceiling
    }

    /// 估算原文区大小。必须与实际发出的消息同源：
    /// `tool_calls[*].function.arguments` 的 JSON 也会发出去。
    static func renderRaw(_ turns: [TurnRecord]) -> String {
        turns.map { turn in
            (turn.prompt)
                + (turn.assistantText)
                + turn.toolCalls.map { JSONValue.object($0.arguments).jsonString() }.joined()
                + turn.toolResults.map(\.content).joined()
        }.joined()
    }

    private func turnMessages(_ turn: TurnRecord) -> [ChatMessage] {
        // 进行中的轮（还没产出任何东西）不进消息列表。
        if turn.prompt.isEmpty && turn.assistantText.isEmpty && turn.toolCalls.isEmpty {
            return []
        }
        var out: [ChatMessage] = []
        if !turn.prompt.isEmpty {
            out.append(ChatMessage(role: .user, content: turn.prompt,
                                   images: turn.images))
        }
        if turn.assistantText.isEmpty && turn.toolCalls.isEmpty {
            return out
        }
        // 工具调用参数按 Python 侧行为统一重新序列化（历史里不保留模型原样空白）。
        let wireCalls = turn.toolCalls.map { tc -> ToolCall in
            var copy = tc
            copy.rawArguments = JSONValue.object(copy.arguments).jsonString()
            return copy
        }
        out.append(ChatMessage(role: .assistant, content: turn.assistantText,
                               toolCalls: wireCalls))

        // 每个 tool_call 都必须有一条对应结果，否则 API 400。
        if !turn.toolCalls.isEmpty {
            var byID: [String: ToolResultRecord] = [:]
            for r in turn.toolResults where !r.id.isEmpty {
                byID[r.id] = r
            }
            for tc in turn.toolCalls {
                let record = byID[tc.id]
                let content = record?.content ?? "(no result)"
                // 数据边界：只在渲染层包裹，records 保持原文（预算/账本/核验
                // 继续读原始内容）。内核尾注（截断回读句柄）渲染在边界之外。
                // 见 `ToolDataBoundary`。
                out.append(ChatMessage(role: .tool,
                                       content: ToolDataBoundary.wrap(
                                           name: tc.name, content: content,
                                           note: record?.kernelNote),
                                       name: tc.name, toolCallID: tc.id))
            }
        }
        return out
    }

    /// 渲染后的 `<earlier_context>` 消息正文；没有折叠摘要时为空串。
    ///
    /// 与 `buildMessages` 同源：折叠边界的 KV 预热用同一段文本预先 prefill，
    /// 正式请求才能逐 token 命中这段前缀，首轮只算新增原文轮。
    public var earlierContextText: String {
        let digest = l3Fold(extraDigest, maxLines: maxDigestLines)
        guard !digest.isEmpty else { return "" }
        return "<earlier_context>\n\(digest)\n</earlier_context>"
    }

    /// 产出本轮发给模型的完整消息列表（已过 L1/L3）。
    /// `systemPrompt` 含「静态协议 + 动态上下文（命中技能/知识库状态）」，位于消息头部；
    /// 段内 `extraDigest` 不变时头部恒定 → 前缀 KV 复用。仅当动态上下文或 CONSOLIDATE 后的
    /// `extraDigest` 变化，头部才改变 → 该轮 KV 失效一次。注意：API 每轮都重发**完整**消息列表
    /// （无「仅追加新内容」模式），KV 复用是提供方基于前缀匹配的优化，而非跳过旧内容。
    public func buildMessages(systemPrompt: String, userText: String = "") -> [ChatMessage] {
        // system / earlier 都必须先记账：`windows()` 的 rawCeiling 依赖
        // budget.used(system/earlier/tools)。沿用上一轮值会造成两类高估——
        // ① L0/L1 常驻后首轮 system≈5k token 被漏算；
        // ② CONSOLIDATE 后 extraDigest 从 0 跳到 N 行，该轮 earlier 仍是旧值。
        // 这里先按「固定的 extraDigest」记一版下限（渲染层 old 部分随后由
        // windows() 自己用 renderRaw 估算卡顶，不会因此超支）。
        budget.setUsed("system", tokens: budget.calibrated(TokenEstimator.estimate(systemPrompt)))
        budget.setUsed("earlier", tokens: budget.calibrated(TokenEstimator.estimate(
            l3Fold(extraDigest, maxLines: maxDigestLines))))
        let (old, raw) = windows()
        foldedCount = extraDigest.count + old.count

        // 运行时诊断：段内 `old` 非空 = 稳定 raw 窗口已越顶——最老几轮原文被
        // 直接丢弃（不回注摘要），意味着 rawTurns 在当前负载下不足，KV 前缀每轮
        // 失效（越聊越慢）。借此判断 kernelRawTurns（默认 10 = 周期 8 + 保留 2）
        // 是否够用：若持续告警，应调大 kernelMaxContextTokens 抬高 rawCeiling。
        // 节流：相邻告警间隔 ≥8 轮，避免工具密集段每轮刷屏。
        if !old.isEmpty, currentTurn - lastOldSlidingWarnTurn >= 8 {
            lastOldSlidingWarnTurn = currentTurn
            // 渲染层滑出的 old 轮不回注 <earlier_context>（会每轮改变前缀、
            // 导致 KV 反复全量 prefill）；摘要只写 trace，供离线诊断与 L4
            // 记忆层消费，不进入任何发给模型的消息。
            let slidDigest = old.prefix(4).map { $0.digestLine() }.joined(separator: " | ")
            AgentTrace.record(turn: currentTurn, phase: "context_slide",
                              detail: "old=\(old.count) raw=\(raw.count) reason=raw-ceiling digest=[\(String(slidDigest.prefix(400)))]")
            let nonRaw = budget.used("system") + budget.used("earlier") + budget.used("tools")
            let rawCeiling = max(0, budget.total - budget.quota.reserve - nonRaw)
            let rawTokens = TokenEstimator.estimate(Self.renderRaw(raw))
            AgentLog.warning(
                "[context] 稳定 raw 窗口已越顶：段内 \(old.count) 轮原文被丢弃"
                + "（raw \(raw.count) 轮≈\(rawTokens) token / 上限 \(rawCeiling)）。"
                + " KV 前缀本轮将失效；说明提前折叠/段内均摊未生效（E 健康告警），"
                + " kernelRawTurns=\(rawTurns) 在当前负载下不足，"
                + "建议调大 kernelMaxContextTokens 抬高 rawCeiling 或减小 kernelMaxToolChars。"
            )
        }

        // 摘要只来自 `extraDigest`：所有折叠路径（周期性 / 提前 / >90% 收缩）都把
        // 被折叠轮的摘要行回注到这里，是 `<earlier_context>` 的唯一来源。渲染层
        // 滑出的 `old` 轮直接丢弃，不折成摘要（旧历史交由 L2/L3 记忆层维护）。
        // 段内折叠边界之外 `extraDigest` 不变 → `<earlier_context>` 稳定、KV 复用。
        let earlierText = earlierContextText

        var messages: [ChatMessage] = [ChatMessage(role: .system, content: systemPrompt)]
        if !earlierText.isEmpty {
            messages.append(ChatMessage(role: .user, content: earlierText))
        }
        for turn in raw {
            messages.append(contentsOf: turnMessages(turn))
        }
        // 当前轮的 prompt 已由 turnMessages 发出，这里只补「额外」的 user 文本。
        let extraUser = !userText.isEmpty && (raw.isEmpty || raw.last?.prompt != userText)
        if extraUser {
            messages.append(ChatMessage(role: .user, content: userText))
        }

        // 记账（system 已在 windows() 前设置，避免首轮 rawCeiling 高估）
        budget.setUsed("earlier", tokens: budget.calibrated(TokenEstimator.estimate(earlierText)))
        budget.setUsed("raw", tokens: budget.calibrated(TokenEstimator.estimate(
            Self.renderRaw(raw) + (extraUser ? userText : "")
        )))
        return messages
    }

    // MARK: 供工具/UI 观察

    /// 已折叠区的摘要行（UI / 诊断 / L4 蒸馏观察用）。
    /// `extraDigest` 部分会经 `buildMessages` 回注 `<earlier_context>`；
    /// `old`（渲染层滑出的轮）的摘要行只在这里可见，不回注上下文。
    public func digestLines() -> [String] {
        let (old, _) = windows()
        return extraDigest + old.map { $0.digestLine() }
    }

    /// 全部摘要行（折叠区 + 原文窗口）—— L4 蒸馏要用完整轨迹。
    public func allDigestLines() -> [String] {
        extraDigest + turns.map { $0.digestLine() }
    }

    public func stats() -> [String: JSONValue] {
        let (_, raw) = windows()
        return [
            "turn": .int(turnIndex),
            "total_turns": .int(turns.count),
            "raw_window": .int(raw.count),
            "folded": .int(foldedCount),
            "budget": .string(budget.snapshot()),
            "key_info_chars": .int(getKeyInfo().count),
        ]
    }

    /// 日志友好的单行统计（`stats()` 的展示形态）。
    public func statsDescription() -> String {
        let s = stats()
        return "turn=\(s["turn"]?.intValue ?? 0) "
            + "total_turns=\(s["total_turns"]?.intValue ?? 0) "
            + "raw_window=\(s["raw_window"]?.intValue ?? 0) "
            + "folded=\(s["folded"]?.intValue ?? 0) "
            + "\(s["budget"]?.stringValue ?? "") "
            + "key_info_chars=\(s["key_info_chars"]?.intValue ?? 0)"
    }

    public func reset() {
        turns.removeAll()
        working.removeAll()
        extraDigest.removeAll()
        turnIndex = 0
        foldedCount = 0
        digestDropped = 0
        planRevision += 1
    }
}
