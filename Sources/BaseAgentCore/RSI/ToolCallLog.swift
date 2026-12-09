import Foundation

// MARK: - 全量工具调用日志
// 除 shell_run / code_run（另有 ShellOutputLog 原始字节旁路）之外的全部工具调用，
// 在这里以统一结构落盘：每次调用一条 JSONL，包含完整参数、完整输出、错误与指标。
// 用途：RSI 的 L1 原始轨迹（真实会话挖掘 + 探针轨迹复用），以及离线诊断。
//
// 设计要点（纯旁路观测）：
// - 与 AgentTrace 同构：串行队列写盘，失败静默忽略，绝不影响主循环；
// - 挂钩点唯一（Agent.dispatch 末尾），批内幂等复用/取消/拒绝/解析失败全覆盖；
// - @TaskLocal 的 RSIRun.context 提供 probe 会话标签（探针执行自动归属）；
// - 单条输出 1MB 封顶并置 truncated；每日一个文件，30 天滚动清理。

public final class ToolCallLog: @unchecked Sendable {

    /// 单条记录的 output 上限（防止失控工具输出撑爆磁盘；超过即截断并标 truncated）。
    public static let maxOutputCharsPerRecord = 1 * 1024 * 1024
    /// 日志保留天数。
    public static let retentionDays = 30

    private static let queue = DispatchQueue(label: "base-agent.rsi.toollog")
    /// 测试隔离用：覆盖日志根目录（默认 nil = RSI 根下的 ledger）。
    /// 仅测试代码设置；生产路径始终走 RSIWorkspace。
    public static var directoryOverride: URL?
    private static let lock = NSLock()

    private static var logDirectory: URL {
        lock.lock(); defer { lock.unlock() }
        return directoryOverride ?? RSIWorkspace.ledger
    }

    /// XCTest 进程检测：测试未显式设置目录覆盖时，绝不写入用户真实账本。
    static var isTestProcess: Bool {
        ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil
            || NSClassFromString("XCTestCase") != nil
    }

    private static var hasDirectoryOverride: Bool {
        lock.lock(); defer { lock.unlock() }
        return directoryOverride != nil
    }
    private static let iso: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f
    }()
    private static let dayFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        return f
    }()
    private static let encoder = JSONEncoder()
    private static var cachedDay = ""
    private static var cachedDirectory: URL?
    private static var cachedHandle: FileHandle?

    /// 记录一批工具调用的完整结果（在 dispatch 末尾一次性调用，顺序与 calls 一致）。
    public static func recordBatch(_ calls: [ToolCall],
                                   results: [ToolResult],
                                   durationsMs: [Int]? = nil) {
        guard calls.count == results.count, !calls.isEmpty else { return }
        // nil 上下文 = 用户会话（探针执行由 ProbeExecutor 显式打标）。
        let context = RSIRun.context ?? RSIRunContext(kind: .user)
        for (index, call) in calls.enumerated() {
            let result = results[index]
            let visibleArgs = call.arguments.filter { !$0.key.hasPrefix("_") }
            var record = ToolCallRecord(
                ts: iso.string(from: Date()),
                traceId: AgentTrace.current?.traceId,
                name: call.name,
                arguments: JSONValue.object(visibleArgs).jsonString(),
                success: result.success,
                output: result.output,
                error: result.error,
                errorKind: result.errorKind?.rawValue,
                metrics: result.metrics,
                durationMs: durationsMs?[index] ?? 0,
                sessionKind: context.kind.rawValue,
                probeId: context.probeId,
                harnessVersion: context.harnessVersion,
                rep: context.rep)
            if record.output.count > maxOutputCharsPerRecord {
                record.output = String(record.output.prefix(maxOutputCharsPerRecord))
                record.truncated = true
            }
            write(record, context: context)
        }
    }

    /// 直接写入一条记录（探针执行器等场景可用；context 由 RSIRun.context 提供）。
    public static func record(_ record: ToolCallRecord) {
        var enriched = record
        let context = RSIRun.context ?? RSIRunContext(kind: .user)
        if enriched.sessionKind == nil { enriched.sessionKind = context.kind.rawValue }
        if enriched.probeId == nil { enriched.probeId = context.probeId }
        if enriched.harnessVersion == nil { enriched.harnessVersion = context.harnessVersion }
        if enriched.rep == nil { enriched.rep = context.rep }
        write(enriched, context: context)
    }

    // MARK: 读回（RSI 自观测：探针轨迹与用户轨迹的统一来源）

    /// 等待所有已提交写入落盘（串行队列屏障）。
    public static func flush() {
        queue.sync {}
    }

    /// 读取一次探针执行的归属记录（当天 + 昨天两个日志文件，按 probeId+rep 过滤）。
    /// `since` 用于排除同一天内更早周期/更早 rep 的旧记录：
    /// 同一 probeId+rep 在同一天可能多次执行（跨周期重跑），
    /// 时间戳边界保证只读回本次运行的轨迹。
    public static func records(probeId: String, rep: Int,
                               since: Date? = nil) -> [ToolCallRecord] {
        let today = dayFormatter.string(from: Date())
        var days = [today]
        if let yesterday = Calendar.current.date(byAdding: .day, value: -1, to: Date()) {
            days.append(dayFormatter.string(from: yesterday))
        }
        let cutoff = since.map { iso.string(from: $0) }
        return readDays(days).filter {
            $0.sessionKind == RSIRunContext.SessionKind.probe.rawValue
                && $0.probeId == probeId && ($0.rep ?? 0) == rep
                && (cutoff == nil || $0.ts >= cutoff!)
        }
    }

    /// 读取用户会话的工具调用记录（sessionKind == user；ts >= since，按文件顺序）。
    public static func userRecords(since: Date? = nil,
                                   limit: Int = 2000) -> [ToolCallRecord] {
        let today = dayFormatter.string(from: Date())
        var days = [today]
        if let yesterday = Calendar.current.date(byAdding: .day, value: -1, to: Date()) {
            days.append(dayFormatter.string(from: yesterday))
        }
        let all = readDays(days).filter {
            $0.sessionKind == RSIRunContext.SessionKind.user.rawValue
        }
        guard let since else { return Array(all.suffix(limit)) }
        let cutoff = iso.string(from: since)
        return Array(all.filter { $0.ts >= cutoff }.suffix(limit))
    }

    /// 读取若干天的全部 JSONL 记录（按文件顺序；坏行静默跳过）。
    private static func readDays(_ days: [String]) -> [ToolCallRecord] {
        flush()
        let dir = logDirectory.appendingPathComponent("toolcalls")
        var out: [ToolCallRecord] = []
        // 解码器整体复用：日志行数可达数千条，逐行新建 JSONDecoder 开销可观。
        let decoder = JSONDecoder()
        for day in days {
            let url = dir.appendingPathComponent("\(day).jsonl")
            guard let data = try? Data(contentsOf: url) else { continue }
            for line in data.split(separator: 0x0A) {
                guard !line.isEmpty,
                      let rec = try? decoder.decode(ToolCallRecord.self,
                                                    from: Data(line)) else {
                    continue
                }
                out.append(rec)
            }
        }
        return out
    }

    // MARK: 落盘

    private static func write(_ record: ToolCallRecord, context: RSIRunContext?) {
        // 写盘前统一脱敏；探针/内核拿到的原始 ToolResult 不受影响。
        let safe = redacted(record)
        queue.async {
            // 测试隔离默认值：未覆写目录 + XCTest 进程 ⇒ 不落盘。
            guard hasDirectoryOverride || !isTestProcess else { return }
            let now = Date()
            let day = dayFormatter.string(from: now)
            guard let data = try? encoder.encode(safe) else {
                RSIObservability.noteWriteFailure(
                    sink: "toolcalls",
                    message: "记录编码失败（字段可能超出 Codable 契约）")
                return
            }
            var line = Data(data)
            line.append(0x0A)
            do {
                if day != cachedDay {
                    purgeExpiredLogs(today: day)
                }
                let handle = try openHandle(for: day)
                try handle.seekToEnd()
                try handle.write(contentsOf: line)
            } catch {
                try? cachedHandle?.close()
                cachedHandle = nil
                RSIObservability.noteWriteFailure(sink: "toolcalls",
                                                  error: error)
            }
        }
    }

    private static func redacted(_ record: ToolCallRecord) -> ToolCallRecord {
        var copy = record
        copy.arguments = LogRedactor.redact(copy.arguments)
        copy.output = LogRedactor.redact(copy.output)
        copy.error = LogRedactor.redact(copy.error)
        return copy
    }

    private static func openHandle(for day: String) throws -> FileHandle {
        let dir = logDirectory
        if day == cachedDay, let handle = cachedHandle, cachedDirectory == dir {
            return handle
        }
        try? cachedHandle?.close()
        cachedHandle = nil
        let file = dir.appendingPathComponent("toolcalls/\(day).jsonl")
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: file.path) {
            try Data().write(to: file)
        }
        let handle = try FileHandle(forWritingTo: file)
        cachedHandle = handle
        cachedDirectory = dir
        cachedDay = day
        return handle
    }

    /// 每天首次写入时清理超期日志（只删 `yyyy-MM-dd.jsonl` 格式且超期的文件）。
    private static func purgeExpiredLogs(today: String) {
        guard let cutoff = Calendar.current.date(byAdding: .day,
                                                 value: -retentionDays,
                                                 to: Date()) else { return }
        let dir = logDirectory.appendingPathComponent("toolcalls")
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

// MARK: - 旁路观测写盘失败的可观测性

/// 工具日志 / 轨迹日志写盘失败时的诊断出口（节流：每个 sink 10 分钟最多一条）。
///
/// 写盘失败**仍然不影响主流程**（旁路观测的既有约定不变），但不能完全静默：
/// 失败挖掘、预测回验、离线评估都依赖这些日志，长期写不进去会让 RSI
/// 「看起来在跑、实际没有素材」，而且没有任何线索可查。
enum RSIObservability {
    /// 同一 sink 的告警最小间隔（秒）。
    static let throttleSeconds: Double = 600

    private static let lock = NSLock()
    private static var lastWarned: [String: Date] = [:]

    static func noteWriteFailure(sink: String, error: Error) {
        noteWriteFailure(sink: sink, message: error.localizedDescription)
    }

    static func noteWriteFailure(sink: String, message: String) {
        lock.lock()
        let now = Date()
        if let last = lastWarned[sink], now.timeIntervalSince(last) < throttleSeconds {
            lock.unlock()
            return
        }
        lastWarned[sink] = now
        lock.unlock()
        let detail = "\(sink) 写盘失败：\(message)"
        AgentTrace.record(phase: "rsi_log_write_failed", detail: detail)
        AgentLog.warning("[rsi] \(detail)（旁路观测，不影响主流程；但失败挖掘与"
            + "预测回验会缺少素材，请检查磁盘空间与目录权限）")
    }
}
