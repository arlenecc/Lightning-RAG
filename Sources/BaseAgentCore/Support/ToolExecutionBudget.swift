import Foundation

/// 统一的工具/判定执行预算：超时 + 协作取消 + 操作标签。
///
/// 由 dispatcher 按请求构造并下传；MCP tools/call、DecisionGate 等超时竞速点
/// 复用同一 helper，避免各处散落 300s 之类的魔法数字。
/// `timeoutSeconds <= 0` 表示不设独立超时（仍会轮询 `shouldCancel`）。
public struct ToolExecutionBudget: Sendable {
    public let timeoutSeconds: TimeInterval
    public let shouldCancel: @Sendable () -> Bool
    public let operation: String

    public init(timeoutSeconds: TimeInterval,
                shouldCancel: @escaping @Sendable () -> Bool = { false },
                operation: String = "tool") {
        self.timeoutSeconds = timeoutSeconds
        self.shouldCancel = shouldCancel
        self.operation = operation
    }

    public static func unbounded(operation: String = "tool") -> ToolExecutionBudget {
        ToolExecutionBudget(timeoutSeconds: 0, operation: operation)
    }

    /// 给同一请求预算打上具体操作标签（不新建取消源）。
    public func withOperation(_ operation: String) -> ToolExecutionBudget {
        ToolExecutionBudget(timeoutSeconds: timeoutSeconds,
                            shouldCancel: shouldCancel,
                            operation: operation)
    }

    public var isCancelled: Bool { shouldCancel() }

    public var timeoutNanoseconds: UInt64 {
        guard timeoutSeconds.isFinite, timeoutSeconds > 0 else { return 0 }
        return UInt64(min(timeoutSeconds, 86_400) * 1_000_000_000)
    }
}

/// 预算竞速的统一错误：超时与主动取消分开，便于调用方分别处理。
public enum ToolExecutionBudgetError: LocalizedError, Sendable {
    case timeout(operation: String, seconds: TimeInterval)
    case cancelled(operation: String)

    public var isTimeout: Bool {
        if case .timeout = self { return true }
        return false
    }

    public var errorDescription: String? {
        switch self {
        case .timeout(let operation, let seconds):
            return "预算超时：\(operation) 在 \(Int(max(1, seconds)))s 内未完成"
        case .cancelled(let operation):
            return "预算取消：\(operation) 已被请求/用户取消"
        }
    }
}

/// 可选协议：工具若能配合取消，可从 dispatcher 拿到当前请求的预算。
/// 不改变 `AgentTool.run(args:)` 协议，避免大规模重写所有工具。
public protocol BudgetAwareTool: AnyObject {
    var toolExecutionBudget: ToolExecutionBudget? { get set }
}

/// 统一超时竞速。
///
/// - 超时/取消时立即返回错误；底层任务收到 `group.cancelAll()` 的协作式取消；
/// - 底层实现若忽略取消仍会在后台跑完、结果被丢弃：通过 trace/log 显式标记
///   `executedUnknown=true`（写工具副作用可能已发生，禁止自动重试）；
/// - `shouldCancel` 在等待期间每 200ms 轮询一次，使 harness 能及时从长工具退出。
public func withBudgetTimeout<T: Sendable>(
    _ budget: ToolExecutionBudget,
    sideEffectsPossible: Bool = false,
    _ operation: @escaping @Sendable () async throws -> T
) async throws -> T {
    if budget.isCancelled {
        let error = ToolExecutionBudgetError.cancelled(operation: budget.operation)
        noteBudgetEnd(budget, error: error, sideEffectsPossible: sideEffectsPossible)
        throw error
    }
    let nanos = budget.timeoutNanoseconds
    // 即使没有独立超时也要轮询 shouldCancel（长工具期间用户取消/wall-clock）。
    let limit = nanos > 0 ? nanos : UInt64.max
    return try await withThrowingTaskGroup(of: T.self) { group in
        group.addTask { try await operation() }
        group.addTask {
            let step: UInt64 = 200_000_000
            var elapsed: UInt64 = 0
            while elapsed < limit {
                if budget.isCancelled {
                    throw ToolExecutionBudgetError.cancelled(operation: budget.operation)
                }
                let slice = min(step, limit - elapsed)
                try await Task.sleep(nanoseconds: slice)
                elapsed += slice
            }
            if budget.isCancelled {
                throw ToolExecutionBudgetError.cancelled(operation: budget.operation)
            }
            throw ToolExecutionBudgetError.timeout(operation: budget.operation,
                                                   seconds: budget.timeoutSeconds)
        }
        do {
            guard let first = try await group.next() else {
                throw ToolExecutionBudgetError.cancelled(operation: budget.operation)
            }
            group.cancelAll()
            return first
        } catch let error as ToolExecutionBudgetError {
            group.cancelAll()
            noteBudgetEnd(budget, error: error, sideEffectsPossible: sideEffectsPossible)
            throw error
        } catch {
            // 业务本身的错误：保持原语义，不当作超时记账。
            group.cancelAll()
            throw error
        }
    }
}

private func noteBudgetEnd(_ budget: ToolExecutionBudget,
                           error: ToolExecutionBudgetError,
                           sideEffectsPossible: Bool) {
    let unknown = sideEffectsPossible && error.isTimeout
    let suffix = unknown
        ? " executedUnknown=true（底层副作用可能已发生，禁止自动重试）"
        : " executedUnknown=false"
    let detail = "op=\(budget.operation) \(error.localizedDescription)\(suffix)"
    AgentTrace.record(phase: "budget_timeout", detail: detail)
    if error.isTimeout {
        AgentLog.warning("[budget] \(detail)")
    }
}
