import Foundation

/// 结构化 agent trace：一次请求一个 trace id，逐轮落盘 JSONL。
///
/// 纯旁路观测：不参与消息渲染、不修改任何 prompt/工具 schema、不触发
/// `invalidateKVCache`。通过 `@TaskLocal` 按请求隔离（与 AgentLog.taskSink
/// 同构）；写盘全部在一条串行队列上完成，失败静默忽略，绝不影响主循环。
public struct TraceEvent: Codable, Sendable {
    public var ts: String
    public var traceId: String
    public var turn: Int
    public var phase: String
    public var durationMs: Int
    public var tokensIn: Int
    public var tokensOut: Int
    public var stopReason: String?
    public var detail: String?
}

public final class AgentTrace: @unchecked Sendable {
    public let traceId: String
    public let enabled: Bool

    private static let queue = DispatchQueue(label: "base-agent.trace")
    private static let directory: URL = {
        let base = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent("Logs/Lightning-RAG/traces", isDirectory: true)
    }()
    // 以下状态只由 queue 访问，避免 formatter 的数据竞争与每条事件重复开关文件。
    private static let iso: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f
    }()
    private static let dayFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd"
        return f
    }()
    private static var cachedDay = ""
    private static var cachedHandle: FileHandle?
    // 编码器无状态且只在 queue 上访问：复用实例，避免每条事件重复分配。
    private static let encoder = JSONEncoder()

    @TaskLocal public static var current: AgentTrace?

    private init(traceId: String, enabled: Bool) {
        self.traceId = traceId
        self.enabled = enabled
    }

    /// 生成本次请求的 trace id，并在 `body` 执行期间把它挂到任务上下文。
    public static func withNewTrace<T>(enabled: Bool = true,
                                       _ body: () async -> T) async -> T {
        let id = "\(UUID().uuidString.prefix(8))"
        return await withNewTrace(id: id, enabled: enabled, body)
    }

    public static func withNewTrace<T>(id: String, enabled: Bool = true,
                                       _ body: () async -> T) async -> T {
        let trace = AgentTrace(traceId: id, enabled: enabled)
        return await $current.withValue(trace) { await body() }
    }

    /// 旁路记录一条事件；无当前 trace 或开关关闭时 no-op。
    public static func record(turn: Int = 0, phase: String, durationSeconds: Double = 0,
                              tokensIn: Int = 0, tokensOut: Int = 0,
                              stopReason: String? = nil, detail: String? = nil) {
        guard let trace = current, trace.enabled else { return }
        queue.async {
            let now = Date()
            let event = TraceEvent(ts: iso.string(from: now), traceId: trace.traceId,
                                   turn: turn, phase: phase,
                                   durationMs: Int(durationSeconds * 1000),
                                   tokensIn: tokensIn, tokensOut: tokensOut,
                                   stopReason: stopReason, detail: detail)
            guard let data = try? encoder.encode(event) else { return }
            var line = Data(data)
            line.append(0x0A)
            do {
                let handle = try openHandle(for: dayFormatter.string(from: now))
                try handle.seekToEnd()
                try handle.write(contentsOf: line)
            } catch {
                // 观测数据丢失不影响主流程；下次事件重试打开文件。
                try? cachedHandle?.close()
                cachedHandle = nil
            }
        }
    }

    /// 只在日期变化（或首次）时创建目录与句柄；仅在 queue 上调用。
    private static func openHandle(for day: String) throws -> FileHandle {
        if day == cachedDay, let handle = cachedHandle { return handle }
        try? cachedHandle?.close()
        cachedHandle = nil
        try FileManager.default.createDirectory(at: directory,
                                                withIntermediateDirectories: true)
        let file = directory.appendingPathComponent("\(day).jsonl")
        if !FileManager.default.fileExists(atPath: file.path) {
            try Data().write(to: file)
        }
        let handle = try FileHandle(forWritingTo: file)
        cachedHandle = handle
        cachedDay = day
        return handle
    }
}
