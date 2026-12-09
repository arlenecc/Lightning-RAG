import Foundation

// MARK: - 空闲调度器（RSI 方案 v3：空闲后台 · 用户交互即抢占）
// 调度契约：
// ① 触发：距最近一次用户交互 ≥ triggerIdleMinutes，且距上一周期结束
//    ≥ minCycleIntervalMinutes（防高频空转），才允许启动周期；
// ② 抢占：周期执行期间发生用户交互 ⇒ 调度器时间戳变化，编排器在每个
//    探针边界检测并暂停（保存检查点，下次空闲续跑）；
// ③ 检查点：只落在探针边界——已跑完的探针轨迹整体落账，
//    恢复时跳过已完成探针，从挖掘阶段继续。
// 状态为内存态（进程内）；时间戳持久化到 ledger/scheduler_state.json
// 供跨启动恢复（应用重启后按上次交互时间判断是否空闲）。

public final class IdleScheduler: Sendable {
    private let state: LockedState
    private let triggerIdleMinutes: Int
    private let minCycleIntervalMinutes: Int

    private final class LockedState: @unchecked Sendable {
        private let lock = NSLock()
        private var _lastInteractionAt: Date?
        private var _lastCycleEndAt: Date?

        func read() -> (lastInteraction: Date?, lastCycleEnd: Date?) {
            lock.lock(); defer { lock.unlock() }
            return (_lastInteractionAt, _lastCycleEndAt)
        }

        func noteInteraction(_ date: Date) {
            lock.lock(); defer { lock.unlock() }
            _lastInteractionAt = date
        }

        func markCycleEnd(_ date: Date) {
            lock.lock(); defer { lock.unlock() }
            _lastCycleEndAt = date
        }

        func reset(lastInteraction: Date?, lastCycleEnd: Date?) {
            lock.lock(); defer { lock.unlock() }
            _lastInteractionAt = lastInteraction
            _lastCycleEndAt = lastCycleEnd
        }
    }

    /// 生产调度状态文件。测试进程使用默认路径时必须跳过落盘，
    /// 否则定向测试会把 lastCycleEnd 写成当前时间，导致 App 侧误判 60 分钟冷却。
    public static var defaultStateFile: URL {
        RSIWorkspace.directory("ledger").appendingPathComponent("scheduler_state.json")
    }

    private static var isTestProcess: Bool {
        let env = ProcessInfo.processInfo.environment
        let processName = ProcessInfo.processInfo.processName.lowercased()
        return env["XCTestConfigurationFilePath"] != nil
            || env["XCTestBundlePath"] != nil
            || NSClassFromString("XCTestCase") != nil
            || processName.contains("xctest")
            || Bundle.main.bundlePath.hasSuffix(".xctest")
    }

    public init(triggerIdleMinutes: Int, minCycleIntervalMinutes: Int,
                stateFile: URL = IdleScheduler.defaultStateFile) {
        self.triggerIdleMinutes = triggerIdleMinutes
        self.minCycleIntervalMinutes = minCycleIntervalMinutes
        let loaded = Self.loadState(from: stateFile)
        self.state = LockedState()
        self.state.reset(lastInteraction: loaded.lastInteraction,
                         lastCycleEnd: loaded.lastCycleEnd)
    }

    // MARK: 事件

    /// 用户交互发生：抢占信号 + 空闲计时归零。
    public func noteUserInteraction(at date: Date = Date()) {
        state.noteInteraction(date)
    }

    /// 周期结束（含中断）：防高频空转的间隔锚点。
    public func markCycleEnded(at date: Date = Date()) {
        state.markCycleEnd(date)
    }

    // MARK: 查询

    /// 最近一次交互时间（编排器据此检测周期执行期间的抢占）。
    public var lastInteractionAt: Date? {
        state.read().lastInteraction
    }

    /// 是否已空闲（无交互记录视为自应用启动即空闲）。
    public func isIdle(at date: Date = Date()) -> Bool {
        guard let last = state.read().lastInteraction else { return true }
        return date.timeIntervalSince(last) >= Double(triggerIdleMinutes) * 60
    }

    /// 是否允许启动新周期：空闲 且 距上一周期结束满足最小间隔。
    public func canStartCycle(at date: Date = Date()) -> Bool {
        guard isIdle(at: date) else { return false }
        guard let lastEnd = state.read().lastCycleEnd else { return true }
        return date.timeIntervalSince(lastEnd) >= Double(minCycleIntervalMinutes) * 60
    }

    // MARK: 持久化

    private struct Persisted: Codable {
        var lastInteraction: Date?
        var lastCycleEnd: Date?
    }

    private static func loadState(from url: URL) -> Persisted {
        guard let data = try? Data(contentsOf: url),
              let state = try? JSONDecoder().decode(Persisted.self, from: data) else {
            return Persisted(lastInteraction: nil, lastCycleEnd: nil)
        }
        return state
    }

    /// 落盘时间戳（编排器在周期结束/检查点时调用）。
    public func persist(to url: URL = IdleScheduler.defaultStateFile) {
        // XCTest 进程 + 默认生产路径 ⇒ 不写用户真实调度状态。
        // 显式传入临时路径的持久化测试不受影响。
        guard !Self.isTestProcess || url != Self.defaultStateFile else { return }
        let (interaction, end) = state.read()
        let persisted = Persisted(lastInteraction: interaction, lastCycleEnd: end)
        guard let data = try? JSONEncoder().encode(persisted) else { return }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                 withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
    }
}

// MARK: - 周期检查点（探针边界续跑）

/// 周期中断时的检查点：已完成的探针轨迹整体落账；
/// 恢复时跳过已完成探针，从挖掘阶段继续。
public struct CycleCheckpoint: Codable, Sendable {
    public var cycle: Int
    /// 已跑完的轨迹（含通过/失败判定）。
    public var trajectories: [Trajectory]
    /// 已跑完的探针 id（用于恢复时跳过）。
    public var completedProbeIds: [String]
    public var savedAt: String

    public init(cycle: Int, trajectories: [Trajectory],
                completedProbeIds: [String], savedAt: String) {
        self.cycle = cycle
        self.trajectories = trajectories
        self.completedProbeIds = completedProbeIds
        self.savedAt = savedAt
    }
}

public enum CycleCheckpointStore {
    public static func file(root: URL, cycle: Int) -> URL {
        root.appendingPathComponent("ledger/checkpoint_cycle_\(cycle).json")
    }

    public static func save(_ checkpoint: CycleCheckpoint, root: URL) throws {
        let url = file(root: root, cycle: checkpoint.cycle)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try JSONEncoder().encode(checkpoint).write(to: url, options: .atomic)
    }

    public static func load(cycle: Int, root: URL) throws -> CycleCheckpoint? {
        let url = file(root: root, cycle: cycle)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        return try? JSONDecoder().decode(CycleCheckpoint.self,
                                         from: Data(contentsOf: url))
    }

    public static func remove(cycle: Int, root: URL) {
        try? FileManager.default.removeItem(at: file(root: root, cycle: cycle))
    }
}
