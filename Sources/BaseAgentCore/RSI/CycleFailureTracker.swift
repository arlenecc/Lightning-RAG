import Foundation

/// RSI 周期失败退避状态。落盘到 `<RSI>/reports/cycle_failures.json`，
/// 防止同一确定性错误每小时重复唤醒主模型并写报告。
public struct CycleFailureState: Codable, Sendable, Equatable {
    public var consecutiveFailures: Int
    public var cooldownUntil: TimeInterval

    public init(consecutiveFailures: Int = 0, cooldownUntil: TimeInterval = 0) {
        self.consecutiveFailures = consecutiveFailures
        self.cooldownUntil = cooldownUntil
    }
}

public enum CycleFailureTracker {
    private static let lock = NSLock()
    private static var _directoryOverride: URL?

    /// 仅测试使用；生产路径始终写 RSIWorkspace.reports。
    public static var directoryOverride: URL? {
        get { lock.lock(); defer { lock.unlock() }; return _directoryOverride }
        set { lock.lock(); defer { lock.unlock() }; _directoryOverride = newValue }
    }

    private static var file: URL {
        lock.lock(); defer { lock.unlock() }
        return (_directoryOverride ?? RSIWorkspace.reports)
            .appendingPathComponent("cycle_failures.json", isDirectory: false)
    }

    public static func load() -> CycleFailureState {
        lock.lock()
        let url = _directoryOverride?.appendingPathComponent(
            "cycle_failures.json", isDirectory: false)
            ?? RSIWorkspace.reports.appendingPathComponent(
                "cycle_failures.json", isDirectory: false)
        lock.unlock()
        guard let data = try? Data(contentsOf: url),
              let state = try? JSONDecoder().decode(CycleFailureState.self, from: data) else {
            return CycleFailureState()
        }
        return state
    }

    /// 记录一次周期异常，返回新的退避状态。
    /// 退避窗口：15 分钟 → 30 分钟 → 1 小时 → … → 24 小时封顶。
    @discardableResult
    public static func recordFailure(now: Date = Date()) -> CycleFailureState {
        let current = load()
        let failures = current.consecutiveFailures + 1
        let exponent = Double(max(0, failures - 1))
        let seconds = min(86_400, 900 * pow(2, exponent))
        let state = CycleFailureState(
            consecutiveFailures: failures,
            cooldownUntil: now.timeIntervalSince1970 + seconds)
        save(state)
        return state
    }

    public static func reset() {
        save(CycleFailureState())
    }

    private static func save(_ state: CycleFailureState) {
        let url = file
        try? FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(state) else { return }
        try? data.write(to: url, options: .atomic)
    }
}
