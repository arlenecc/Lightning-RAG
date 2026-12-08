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
    public static var directoryOverride: URL?

    private static let queue = DispatchQueue(label: "base-agent.rsi.trajlog")
    private static let encoder = JSONEncoder()
    private static let dayFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        return f
    }()

    private static var logDirectory: URL {
        directoryOverride ?? RSIWorkspace.ledger
    }

    /// 追加一条探针轨迹（旁路观测；失败静默）。
    public static func append(_ trajectory: Trajectory) {
        queue.async {
            let day = dayFormatter.string(from: Date())
            guard let data = try? encoder.encode(trajectory) else { return }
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
                // 落盘失败静默：轨迹日志是旁路，不影响周期推进。
            }
        }
    }

    /// 等待所有已提交写入落盘（串行队列屏障）。
    public static func flush() {
        queue.sync {}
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
