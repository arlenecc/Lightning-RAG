import Foundation

// MARK: - 探针轨迹日志（L1 原始轨迹持久化）
// 每次探针执行产出的 Trajectory 以一条 JSONL 追加到当日文件
// （ledger/trajectories/yyyy-MM-dd.jsonl）。用途：离线评估（通过率趋势 /
// 判别力 / holdout 对照）、失败挖掘复盘与跨周期回验取证。
//
// 设计要点（与 ToolCallLog 同构的纯旁路观测）：
// - 串行队列写盘，失败静默忽略，绝不影响周期推进；
// - 每条轨迹自带 probeId / harnessVersion / rep / check 结果，自包含可离线分析；
// - 每日一个文件，30 天滚动清理。

public final class TrajectoryLog: @unchecked Sendable {

    /// 日志保留天数（与 ToolCallLog 一致）。
    public static let retentionDays = 30

    /// 测试隔离用：覆盖日志根目录（默认 nil = RSI 根下的 ledger/trajectories）。
    /// 仅测试代码设置；生产路径始终走 RSIWorkspace。
    public static var directoryOverride: URL? {
        get { lock.lock(); defer { lock.unlock() }; return _directoryOverride }
        set { lock.lock(); defer { lock.unlock() }; _directoryOverride = newValue }
    }
    private static var _directoryOverride: URL?
    private static let lock = NSLock()

    private static let queue = DispatchQueue(label: "base-agent.rsi.trajlog")
    private static let encoder = JSONEncoder()
    /// 单条工具输出的持久化上限：完整数据已在 toolcalls 日志（1MB 封顶），
    /// 轨迹副本只保留复盘所需摘要，避免双份全量数据放大磁盘占用。
    private static let maxToolFieldChars = 2_000
    /// 单个交付物内容的持久化上限。
    private static let maxDeliverableChars = 4_000
    private static let dayFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        return f
    }()

    private static var logDirectory: URL {
        lock.lock(); defer { lock.unlock() }
        return _directoryOverride ?? RSIWorkspace.ledger
    }

    /// XCTest 进程检测：测试未显式设置目录覆盖时，绝不能写入用户的真实账本。
    /// 之前 RSI 集成测试会以真实 RSIWorkspace 为根执行探针，导致 `fp-a`、
    /// `p-in` 等测试探针轨迹混入生产 ledger，污染评估与失败挖掘。
    static var isTestProcess: Bool {
        ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil
            || NSClassFromString("XCTestCase") != nil
    }

    private static var hasDirectoryOverride: Bool {
        lock.lock(); defer { lock.unlock() }
        return _directoryOverride != nil
    }

    /// 追加一条探针轨迹（旁路观测；失败静默）。
    public static func append(_ trajectory: Trajectory) {
        // 测试隔离默认值：未覆写目录 + XCTest 进程 ⇒ 不落盘。
        guard hasDirectoryOverride || !isTestProcess else { return }
        let bounded = boundedCopy(trajectory)
        queue.async {
            let day = dayFormatter.string(from: Date())
            guard let data = try? encoder.encode(bounded) else {
                RSIObservability.noteWriteFailure(sink: "trajectories",
                                                  message: "轨迹编码失败")
                return
            }
            var line = Data(data)
            line.append(0x0A)
            let file = logDirectory.appendingPathComponent("trajectories/\(day).jsonl")
            do {
                try FileManager.default.createDirectory(
                    at: file.deletingLastPathComponent(),
                    withIntermediateDirectories: true)
                if !FileManager.default.fileExists(atPath: file.path) {
                    try Data().write(to: file)
                    purgeExpiredLogs(today: day)
                }
                let handle = try FileHandle(forWritingTo: file)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: line)
            } catch {
                // 落盘失败不影响周期推进，但必须留痕（挖掘/回验依赖轨迹）。
                RSIObservability.noteWriteFailure(sink: "trajectories", error: error)
            }
        }
    }

    /// 等待所有已提交写入落盘（串行队列屏障）。
    public static func flush() {
        queue.sync {}
    }

    /// 有界副本：工具参数/输出/错误与交付物按上限截断后落盘。
    /// 截断只影响轨迹日志；完整记录仍在 toolcalls 日志中可查。
    static func boundedCopy(_ trajectory: Trajectory) -> Trajectory {
        var copy = trajectory
        copy.toolCalls = trajectory.toolCalls.map { call in
            var c = call
            if c.output.count > maxToolFieldChars {
                c.output = String(c.output.prefix(maxToolFieldChars))
                c.truncated = true
            }
            if c.error.count > maxToolFieldChars {
                c.error = String(c.error.prefix(maxToolFieldChars))
            }
            if c.arguments.count > maxToolFieldChars {
                c.arguments = String(c.arguments.prefix(maxToolFieldChars))
            }
            return c
        }
        copy.deliverables = trajectory.deliverables.mapValues {
            $0.count > maxDeliverableChars
                ? String($0.prefix(maxDeliverableChars)) : $0
        }
        return copy
    }

    /// 新文件首次写入时清理超期日志（只删 `yyyy-MM-dd.jsonl` 格式且超期的文件）。
    private static func purgeExpiredLogs(today: String) {
        guard let cutoff = Calendar.current.date(byAdding: .day,
                                                 value: -retentionDays,
                                                 to: Date()) else { return }
        let dir = logDirectory.appendingPathComponent("trajectories")
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(at: dir,
                                                      includingPropertiesForKeys: [.contentModificationDateKey]) else {
            return
        }
        let pattern = #"^\d{4}-\d{2}-\d{2}\.jsonl$"#
        for file in files {
            guard file.lastPathComponent.range(of: pattern, options: .regularExpression) != nil,
                  let date = (try? file.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate,
                  date < cutoff else { continue }
            try? fm.removeItem(at: file)
        }
    }
}
