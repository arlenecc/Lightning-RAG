import Foundation

/// 请求级预算账本：一次用户请求（含自动续跑的所有段）共享同一份账。
///
/// 设计约束（与 KV cache 保护直接相关）：
/// - 所有限额默认 0 = 禁用，接入后**现有行为完全不变**；
/// - 账本只产出「是否停止 + 原因」，不参与消息渲染、不改 prompt、不触发
///   `invalidateKVCache`，因此不会导致前缀重建或响应变慢；
/// - 自动续跑不再按段重新发放配额：轮数/工具调用/检索次数按请求累计，
///   默认上限由 Agent 按「原 3 段 × 每段配额」设置，能力等价、口径统一。
public final class RequestLedger: @unchecked Sendable {
    public struct Limits: Sendable {
        /// 墙钟上限（秒）；0 = 不启用。
        public var wallClockSeconds: TimeInterval = 0
        /// 累计 THINK 轮上限；0 = 不启用。
        public var maxTotalTurns: Int = 0
        /// 累计工具调用数上限；0 = 不启用。
        public var maxToolCalls: Int = 0
        /// 累计 token（in+out）上限；0 = 不启用。
        public var maxCumulativeTokens: Int = 0
        /// 连续失败轮上限；0 = 不启用。
        public var maxConsecutiveFailures: Int = 0
        /// 累计检索工具调用上限；0 = 不启用。
        public var maxRagSearches: Int = 0

        public init(wallClockSeconds: TimeInterval = 0, maxTotalTurns: Int = 0,
                    maxToolCalls: Int = 0, maxCumulativeTokens: Int = 0,
                    maxConsecutiveFailures: Int = 0, maxRagSearches: Int = 0) {
            self.wallClockSeconds = wallClockSeconds
            self.maxTotalTurns = maxTotalTurns
            self.maxToolCalls = maxToolCalls
            self.maxCumulativeTokens = maxCumulativeTokens
            self.maxConsecutiveFailures = maxConsecutiveFailures
            self.maxRagSearches = maxRagSearches
        }
    }

    public struct Stop: Sendable {
        public let reason: String
        public let detail: String
    }

    private let lock = NSLock()
    private let started = Date()
    private let limits: Limits
    private var turns = 0
    private var toolCalls = 0
    private var cumulativeTokens = 0
    private var consecutiveFailures = 0
    private var ragSearches = 0

    public init(limits: Limits = Limits()) {
        self.limits = limits
    }

    /// 当前累计值（供 trace / UI 观测，不参与任何判定以外用途）。
    public var snapshot: [String: Int] {
        lock.lock(); defer { lock.unlock() }
        return ["turns": turns, "tool_calls": toolCalls, "tokens": cumulativeTokens,
                "fail_streak": consecutiveFailures, "rag_searches": ragSearches]
    }

    public var elapsedSeconds: TimeInterval { Date().timeIntervalSince(started) }

    /// 每轮 THINK 结束记账。
    /// `hadFailures == nil` 表示本轮还没拿到 ACT 结果，不动连续失败计数；
    /// 生产路径由 `noteFailureOutcome` 在工具结果回来后单独记账，避免 THINK
    /// 阶段提前把上一轮的失败清零（否则 consecutive_failures 护栏恒为 1）。
    public func noteTurn(tokensIn: Int = 0, tokensOut: Int = 0,
                         hadFailures: Bool? = nil) {
        lock.lock(); defer { lock.unlock() }
        turns += 1
        cumulativeTokens += max(0, tokensIn) + max(0, tokensOut)
        if let hadFailures {
            consecutiveFailures = hadFailures ? consecutiveFailures + 1 : 0
        }
    }

    /// ACT 结束后按本轮工具结果记账：有失败累计、全成功清零。
    public func noteFailureOutcome(_ hadFailures: Bool) {
        lock.lock(); defer { lock.unlock() }
        consecutiveFailures = hadFailures ? consecutiveFailures + 1 : 0
    }

    /// 每批 ACT 工具调用记账。
    public func noteToolBatch(count: Int, ragSearchCount: Int = 0) {
        lock.lock(); defer { lock.unlock() }
        toolCalls += max(0, count)
        ragSearches += max(0, ragSearchCount)
    }

    /// 统一退出判定。返回 nil 表示继续；任一限额命中即返回结构化原因。
    public func stopReasonIfExceeded() -> Stop? {
        lock.lock()
        defer { lock.unlock() }
        if limits.wallClockSeconds > 0,
           Date().timeIntervalSince(started) >= limits.wallClockSeconds {
            return Stop(reason: "wall_clock",
                        detail: "请求总耗时达到 \(Int(limits.wallClockSeconds))s")
        }
        if limits.maxTotalTurns > 0, turns >= limits.maxTotalTurns {
            return Stop(reason: "max_total_turns", detail: "累计 \(turns) 轮")
        }
        if limits.maxToolCalls > 0, toolCalls >= limits.maxToolCalls {
            return Stop(reason: "max_tool_calls", detail: "累计 \(toolCalls) 次工具调用")
        }
        if limits.maxCumulativeTokens > 0, cumulativeTokens >= limits.maxCumulativeTokens {
            return Stop(reason: "max_cumulative_tokens", detail: "累计 \(cumulativeTokens) token")
        }
        if limits.maxConsecutiveFailures > 0,
           consecutiveFailures >= limits.maxConsecutiveFailures {
            return Stop(reason: "consecutive_failures", detail: "连续 \(consecutiveFailures) 轮失败")
        }
        if limits.maxRagSearches > 0, ragSearches >= limits.maxRagSearches {
            return Stop(reason: "rag_search_budget", detail: "累计 \(ragSearches) 次检索")
        }
        return nil
    }

    /// 预算即将耗尽的预警：任一**已启用**限额用到 `ratio`（默认 80%）即返回原因。
    /// 供内核在轮边界提前提醒模型收尾——命中即停是最后手段，提前收尾才能把
    /// 已取得的结果交付出去。限额全为 0（默认）时恒返回 nil，行为零变化。
    public func nearingLimit(ratio: Double = 0.8) -> Stop? {
        lock.lock()
        defer { lock.unlock() }
        let elapsed = Date().timeIntervalSince(started)
        if limits.wallClockSeconds > 0, elapsed >= limits.wallClockSeconds * ratio {
            return Stop(reason: "wall_clock",
                        detail: "已用 \(Int(elapsed))s / 上限 \(Int(limits.wallClockSeconds))s")
        }
        if limits.maxTotalTurns > 0,
           Double(turns) >= Double(limits.maxTotalTurns) * ratio {
            return Stop(reason: "max_total_turns",
                        detail: "已用 \(turns) / 上限 \(limits.maxTotalTurns) 轮")
        }
        if limits.maxToolCalls > 0,
           Double(toolCalls) >= Double(limits.maxToolCalls) * ratio {
            return Stop(reason: "max_tool_calls",
                        detail: "已用 \(toolCalls) / 上限 \(limits.maxToolCalls) 次工具调用")
        }
        if limits.maxCumulativeTokens > 0,
           Double(cumulativeTokens) >= Double(limits.maxCumulativeTokens) * ratio {
            return Stop(reason: "max_cumulative_tokens",
                        detail: "已用 \(cumulativeTokens) / 上限 \(limits.maxCumulativeTokens) token")
        }
        if limits.maxConsecutiveFailures > 0,
           Double(consecutiveFailures) >= Double(limits.maxConsecutiveFailures) * ratio {
            return Stop(reason: "consecutive_failures",
                        detail: "已连续 \(consecutiveFailures) / 上限 \(limits.maxConsecutiveFailures) 轮失败")
        }
        if limits.maxRagSearches > 0,
           Double(ragSearches) >= Double(limits.maxRagSearches) * ratio {
            return Stop(reason: "rag_search_budget",
                        detail: "已用 \(ragSearches) / 上限 \(limits.maxRagSearches) 次检索")
        }
        return nil
    }
}
