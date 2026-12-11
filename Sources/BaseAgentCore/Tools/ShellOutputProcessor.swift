import Foundation

// MARK: - 调用描述与处理结果

/// 一次 `shell_run` / `code_run` 执行的原始素材。
/// `stdout`/`stderr` 是 `BoundedOutputCollector` 顺序累积的**完整**进程输出
/// （仅在触发 4MB 内存安全网时保留前缀并显式标注），中间不再有 head/tail 丢弃；
/// 全量原始字节另由 `ShellOutputLog` 在进程读取时旁路落盘，不经过这里。
public struct ShellInvocation: Sendable {
    public var tool: String
    public var command: String
    public var stdout: String
    public var stderr: String
    public var exitCode: Int32?
    public var duration: TimeInterval
    public var timedOut: Bool
    public var cancelled: Bool
    public var workspace: String
    /// 调用方附加的既有提示（code_run 的「无输出 / 无完成计数」防幻觉提示等）。
    public var notes: [String]

    public init(tool: String, command: String, stdout: String, stderr: String,
                exitCode: Int32?, duration: TimeInterval, timedOut: Bool,
                cancelled: Bool, workspace: String, notes: [String] = []) {
        self.tool = tool
        self.command = command
        self.stdout = stdout
        self.stderr = stderr
        self.exitCode = exitCode
        self.duration = duration
        self.timedOut = timedOut
        self.cancelled = cancelled
        self.workspace = workspace
        self.notes = notes
    }
}

public struct ShellProcessedResult: Sendable {
    /// 直接进入上下文的结构化文本（已按预算压缩）。
    public let rendered: String
    /// 本次调用在全量日志里的段 id，可用 file_tools(op="search") 定位。
    public let logId: String
    /// 相对 workspace 的日志文件路径，如 `logs/2026-11-30.log`。
    public let logPath: String
    /// 本段在日志文件中的全局行号（1-based 闭区间）；0 表示行号不可用。
    /// 有了它，模型可直接 `sed -n 'A,Bp'`，不必先 grep 猜行号，
    /// 也不受 `file_tools(op="read")` 只能读文件前缀的限制。
    public let logStartLine: Int
    public let logEndLine: Int
    public let classification: String
    public let shownLines: Int
    public let omittedLines: Int
}

// MARK: - 全量日志（旁路落盘）

/// 进程读取时把 stdout/stderr 的**原始字节**旁路写入临时文件，执行结束后
/// 逐行规范化并作为一个带 id 的段追加到 `<workspace>/logs/<yyyy-MM-dd>.log`。
///
/// 这样上下文里只留压缩后的片段，模型仍可用 `file_tools(op="read"/"search")`
/// 按 id 回查任何一行原始输出；同时内存占用与输出体积无关。
///
/// 设计取舍：日志**写入**直接用 Foundation 的 `FileHandle` 完成，没有再套一层
/// `file_tools(op="write")`。原因有三：① 写的是流式原始字节，`file_tools` 的
/// 字符串参数会把二进制/超长输出放大成一次巨大的工具调用；② 工具内部递归调用
/// 另一工具会绕过权限/确认链，还可能被 `registry.isUnattended` 之类的守卫拦下；
/// ③ `file_tools` 的价值在回查侧，日志是普通 UTF-8 文本，`read`/`search` 都能读。
/// 换言之，「用 file_tools 落盘」改为「用 file_tools 回查」，功能等价且更可靠。
/// 注意：最终日志不是字节级原始副本 —— 保留全部内容行，但逐行去除了 ANSI、
/// `\r` 进度中间帧与控制字符，且每路硬顶 `maxBytesPerStream` 字节。
public final class ShellOutputLog: @unchecked Sendable {
    public enum Channel: Int, Sendable {
        case stdout = 0
        case stderr = 1
    }

    /// 单路日志字节上限：防止失控进程把磁盘写爆；超出的部分在段头显式标注。
    public static let maxBytesPerStream = 4 * 1024 * 1024
    /// 同一天的日志文件被并发追加时共用的锁（只保护「整段追加」的边界）。
    private static let dailyFileLock = NSLock()
    /// 各日志文件当前累计行数（由 `dailyFileLock` 保护）。若每次 finalize 都
    /// 重新扫一遍历史日志，一天上百次调用会退化成 O(n²) 的顺序读。
    /// 进程重启后字典为空，首次追加时扫一次即可恢复。
    private static var dailyLineCounts: [String: Int] = [:]

    private let lock = NSLock()
    private let tempDirectory: URL
    private let tempFiles: [URL]
    private var handles: [FileHandle?] = [nil, nil]
    private var filesReady = false
    private var byteCounts = [0, 0]
    private var truncated = [false, false]
    private var finalized = false
    /// 本段在日志文件中的全局行号范围；finalize 成功后可读取。
    private var lineRange: ClosedRange<Int>?

    private let workspace: String
    private let tool: String
    private let command: String
    private let startedAt: Date
    public let id: String

    public init(workspace: String, tool: String, command: String, date: Date = Date()) {
        self.workspace = workspace
        self.tool = tool
        self.command = command
        self.startedAt = date
        self.id = Self.makeId(date)

        // 临时文件延迟到第一次真正读到输出时才创建：高频 shell_run 的空输出
        // 调用不该每次都做 4 次文件系统操作。
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("base-agent-cmd-log-\(UUID().uuidString)", isDirectory: true)
        self.tempDirectory = dir
        self.tempFiles = [dir.appendingPathComponent("stdout.bin"),
                          dir.appendingPathComponent("stderr.bin")]
    }

    /// 任何未 finalize 的路径（工具抛错、进程启动失败等）都在这里兜底清理，
    /// 避免每次调用遗留两个空临时文件。
    deinit {
        guard !finalized else { return }
        for handle in handles { try? handle?.close() }
        try? FileManager.default.removeItem(at: tempDirectory)
    }

    private func ensureFilesLocked() {
        guard !filesReady else { return }
        filesReady = true
        try? FileManager.default.createDirectory(at: tempDirectory,
                                                  withIntermediateDirectories: true)
        for file in tempFiles where !FileManager.default.fileExists(atPath: file.path) {
            FileManager.default.createFile(atPath: file.path, contents: nil)
        }
        handles = [try? FileHandle(forWritingTo: tempFiles[0]),
                   try? FileHandle(forWritingTo: tempFiles[1])]
    }

    /// 由 `ToolProcessRunner` 在读管道时调用（原始字节，含 ANSI 与 \r）。
    public func append(_ data: Data, channel: Channel) {
        guard !data.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        guard !finalized else { return }
        ensureFilesLocked()
        let index = channel.rawValue
        let room = max(0, Self.maxBytesPerStream - byteCounts[index])
        guard room > 0 else {
            truncated[index] = true
            return
        }
        let chunk = data.prefix(room)
        if chunk.count < data.count { truncated[index] = true }
        handles[index]?.write(Data(chunk))
        byteCounts[index] += chunk.count
    }

    /// 关闭临时文件，把完整输出写成日志文件中的一段。
    ///
    /// 性能要点：不把 4MB×2 的原始输出一次性转成 String，也不拼一个 8MB 的
    /// segment 字符串。先在锁外按行流式规范化到一个临时段文件，再持全局锁把该
    /// 段文件分块追加到当天日志 —— 内存峰值约一个 64KB 块，锁内只有磁盘 I/O。
    /// - Returns: `(id, 相对 workspace 的日志路径)`；写盘失败时路径为空串。
    public func finalize(exitCode: Int32?, duration: TimeInterval,
                         timedOut: Bool, cancelled: Bool) -> (id: String, path: String) {
        lock.lock()
        guard !finalized else {
            lock.unlock()
            return (id, "")
        }
        finalized = true
        if filesReady {
            for handle in handles { try? handle?.close() }
            handles = [nil, nil]
        }
        let flags = truncated
        lock.unlock()

        guard !workspace.isEmpty else {
            try? FileManager.default.removeItem(at: tempDirectory)
            return (id, "")
        }

        let day = Self.dayFormatter.string(from: startedAt)
        let relative = "logs/\(day).log"
        let dir = (workspace as NSString).appendingPathComponent("logs")
        let file = (dir as NSString).appendingPathComponent("\(day).log")

        var header = ""
        header += "===== [cmd-log id=\(id)] =====\n"
        header += "tool: \(tool)\n"
        header += "command: \(Self.oneLine(command, limit: 2_000))\n"
        header += "started: \(Self.timestampFormatter.string(from: startedAt))\n"
        header += "duration: \(String(format: "%.2f", duration))s\n"
        header += "exit_code: \(exitCode.map(String.init) ?? "nil(进程未被回收)")\n"
        header += "status: \(Self.status(exitCode: exitCode, timedOut: timedOut, cancelled: cancelled))\n"
        for (index, label) in ["stdout", "stderr"].enumerated() {
            header += "\(label)_bytes: \(Self.byteSize(tempFiles[index]))"
            if flags[index] {
                header += " [已达 \(Self.maxBytesPerStream) 字节上限，尾部原始字节被截断]"
            }
            header += "\n"
        }

        // 空输出调用从未走过 ensureFilesLocked，临时目录此时还不存在；
        // 但即便没有内容也要写出一个合法的空段，否则回查 hint 会谎报「日志不可用」。
        try? FileManager.default.createDirectory(at: tempDirectory,
                                                  withIntermediateDirectories: true)
        let segmentURL = tempDirectory.appendingPathComponent("segment.log")
        FileManager.default.createFile(atPath: segmentURL.path, contents: nil)
        guard let segment = try? FileHandle(forWritingTo: segmentURL) else {
            try? FileManager.default.removeItem(at: tempDirectory)
            return (id, "")
        }
        segment.write(Data(header.utf8))
        var lineCounts = [0, 0]
        for (index, label) in ["stdout", "stderr"].enumerated() {
            segment.write(Data("----- \(label) -----\n".utf8))
            lineCounts[index] = Self.streamNormalizedLines(from: tempFiles[index], to: segment)
        }
        var footer = "stats: stdout_lines=\(lineCounts[0]) / stderr_lines=\(lineCounts[1])\n"
        footer += "===== [/cmd-log id=\(id)] =====\n\n"
        segment.write(Data(footer.utf8))
        try? segment.close()

        var written = true
        Self.dailyFileLock.lock()
        defer { Self.dailyFileLock.unlock() }
        do {
            try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            let created = !FileManager.default.fileExists(atPath: file)
            if created {
                FileManager.default.createFile(atPath: file, contents: nil)
                Self.dailyLineCounts[file] = 0
                // 当天文件首次创建时顺带清理过期日志：每天一个文件、
                // 每段最多 8MB，无保留期会无限膨胀。
                Self.purgeExpiredLogs(in: dir, now: startedAt)
            }
            let target = try FileHandle(forWritingTo: URL(fileURLWithPath: file))
            defer { try? target.close() }
            target.seekToEndOfFile()
            // 行号是「按 id 回查」最可靠的坐标：即便当天日志超过
            // file_tools(op="search") 的 2MB 上限、或超过 file_read 的
            // 20 万字符前缀，shell_run 的 sed -n 'A,Bp' 仍能精确取回本段。
            let prior = Self.dailyLineCounts[file]
                ?? Self.lineCount(of: URL(fileURLWithPath: file))
            let added = Self.lineCount(of: segmentURL)
            let source = try FileHandle(forReadingFrom: segmentURL)
            defer { try? source.close() }
            while true {
                let chunk = (try? source.read(upToCount: 64 * 1024)) ?? Data()
                if chunk.isEmpty { break }
                target.write(chunk)
            }
            Self.dailyLineCounts[file] = prior + added
            lock.lock()
            lineRange = (prior + 1)...max(prior + 1, prior + added)
            lock.unlock()
        } catch {
            written = false
        }
        try? FileManager.default.removeItem(at: tempDirectory)
        return (id, written ? relative : "")
    }

    /// finalize 后的段行号范围（1-based）。供 `render` 生成可直接执行的回查命令。
    public func resolvedLineRange() -> ClosedRange<Int>? {
        lock.lock()
        defer { lock.unlock() }
        return lineRange
    }

    /// 日志保留天数：超过该天数的 `logs/yyyy-MM-dd.log` 在每天首次写段时删除。
    private static let retentionDays = 7

    /// 清理过期日志。只在当天文件首次创建时调用（频率极低），
    /// 失败静默——清理是尽力而为，绝不能因清理异常中断日志写入。
    /// 文件名不是 `yyyy-MM-dd.log` 的文件一律跳过，避免误删无关文件。
    private static func purgeExpiredLogs(in dir: String, now: Date) {
        guard let cutoff = Calendar.current.date(byAdding: .day,
                                                 value: -retentionDays, to: now),
              let names = try? FileManager.default.contentsOfDirectory(atPath: dir) else {
            return
        }
        for name in names where name.hasSuffix(".log") {
            let stem = String(name.dropLast(4))
            guard let fileDate = dayFormatter.date(from: stem),
                  fileDate < cutoff else { continue }
            let path = (dir as NSString).appendingPathComponent(name)
            try? FileManager.default.removeItem(atPath: path)
            Self.dailyLineCounts.removeValue(forKey: path)
        }
    }

    /// 流式统计行数：逐块数 `\n`，不把整个文件读成 String。
    /// 日志段与日志文件的每一行都以 `\n` 结尾，故换行数 == 行数。
    private static func lineCount(of url: URL) -> Int {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return 0 }
        defer { try? handle.close() }
        var count = 0
        while true {
            let chunk = (try? handle.read(upToCount: 64 * 1024)) ?? Data()
            if chunk.isEmpty { break }
            for byte in chunk where byte == 0x0A { count += 1 }
        }
        return count
    }

    private static func byteSize(_ url: URL) -> Int {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        return (attrs?[.size] as? NSNumber)?.intValue ?? 0
    }

    /// 按行流式读原始字节 → 逐行规范化（去 ANSI / \r 进度中间帧 / 控制字符，
    /// 但**不做**行尾 trim 与空行压缩，保证日志里保留全部内容行）→ 写段文件。
    private static func streamNormalizedLines(from url: URL, to handle: FileHandle) -> Int {
        guard let source = try? FileHandle(forReadingFrom: url) else { return 0 }
        defer { try? source.close() }
        var pending = Data()
        pending.reserveCapacity(16 * 1024)
        var count = 0
        let maxLineBytes = 1024 * 1024
        while true {
            let chunk = (try? source.read(upToCount: 64 * 1024)) ?? Data()
            if chunk.isEmpty { break }
            var start = chunk.startIndex
            var cursor = start
            while cursor < chunk.endIndex {
                if chunk[cursor] == 0x0A {
                    pending.append(contentsOf: chunk[start..<cursor])
                    flushLine(&pending, to: handle)
                    count += 1
                    cursor = chunk.index(after: cursor)
                    start = cursor
                } else {
                    cursor = chunk.index(after: cursor)
                }
            }
            if start < chunk.endIndex {
                pending.append(contentsOf: chunk[start..<chunk.endIndex])
            }
            // 病态单行（MB 级 JSON 无换行）：强制切行，避免内存无限增长。
            if pending.count > maxLineBytes {
                flushLine(&pending, to: handle)
                count += 1
            }
        }
        if !pending.isEmpty {
            flushLine(&pending, to: handle)
            count += 1
        }
        return count
    }

    private static func flushLine(_ buffer: inout Data, to handle: FileHandle) {
        defer { buffer.removeAll(keepingCapacity: true) }
        let cleaned = ShellOutputProcessor.normalizeLineForLog(
            String(decoding: buffer, as: UTF8.self))
        handle.write(Data((cleaned + "\n").utf8))
    }

    /// 进程未启动等场景：直接清理，不留临时文件、不写日志段。
    public func discard() {
        lock.lock()
        defer { lock.unlock() }
        guard !finalized else { return }
        finalized = true
        for handle in handles { try? handle?.close() }
        handles = [nil, nil]
        try? FileManager.default.removeItem(at: tempDirectory)
    }

    private static func oneLine(_ text: String, limit: Int) -> String {
        let flat = text.replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ⏎ ")
            .replacingOccurrences(of: "\t", with: " ")
        return flat.count > limit ? String(flat.prefix(limit)) + " …[命令过长已截断]" : flat
    }

    private static func status(exitCode: Int32?, timedOut: Bool, cancelled: Bool) -> String {
        if cancelled { return "cancelled" }
        if timedOut { return "timeout" }
        guard let exitCode else { return "no-exit-code" }
        return exitCode == 0 ? "ok" : "failed(\(exitCode))"
    }

    private static func makeId(_ date: Date) -> String {
        let stamp = idFormatter.string(from: date)
        let suffix = UUID().uuidString.replacingOccurrences(of: "-", with: "")
        return "\(stamp)-\(String(suffix.prefix(6)).uppercased())"
    }

    private static let idFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        return f
    }()

    private static let dayFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd"
        return f
    }()

    private static let timestampFormatter: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        // 与按本地日期命名的日志文件名保持一致，避免跨时区边界出现
        // 「文件名 11-30 / 段内时间 11-29T16:00Z」这种看似矛盾的错位。
        f.timeZone = .current
        return f
    }()
}

// MARK: - 处理器

/// `shell_run` / `code_run` 输出进入上下文前的分类压缩链：
/// 规范化 → 分类 → 类型/退出码专用抽取 → 显著性过滤 → 折叠去重 → 通用兜底 → 结构化渲染。
public enum ShellOutputProcessor {

    /// 通用兜底的正文预算（head 1000 / tail 3000 / 锚点窗口 4000）。
    /// 20K 兜底在大输出下显著拖慢模型响应，收紧到 8K：被裁内容仍可按
    /// log_id 回查，不丢信息。
    public static let contextBudget = 8_000
    /// 总输出不超过该字符数时直接返回，不做压缩。
    public static let directReturnLimit = 5_000
    /// 超过该字符数的输出跳过逐行体裁/显著性扫描，直接走采样降级。
    /// 采集层安全网是 4MB：全量交给本处理器时，40 万行 × 逐行正则
    /// （critical/summary/stats/logLevel…）会累计成数秒纯 CPU 卡顿；
    /// 1M 字符（约 10 万行）以下的全扫仍 <1s，超过才降级。
    public static let hugeOutputThreshold = 1_000_000
    /// 已处理结果在内核 L0 处的豁免上限（正文兜底 8000 + 外壳/notes 余量）。
    public static let l0ExemptCap = 24_000
    /// 单行渲染上限，防止单行 MB 级 JSON 把预算吃光。
    private static let maxRenderedLineChars = 2_000
    /// 结构化结果里正文段的起止标记（`fitToBudget` 靠它们保住外壳与回查信息）。
    static let bodyMarker = "----- 输出（规范化后，带行号）-----\n"
    static let metaMarker = "\n----- 元信息 -----\n"

    /// 按内核动态预算对「已经结构化」的结果做二次收紧：只裁正文，
    /// 保留 `exit_code / 行数 / log_id / hint / 状态` 等外壳与回查信息，
    /// 并插入显式省略标记。这样既不破坏结构、不静默丢掉重要提示，
    /// 又能让 shell/code 结果重新纳入 `remainingForTool()` 的段内均摊预算，
    /// 避免大结果撑爆 RAW 区触发提前折叠 / invalidateKV。
    public static func fitToBudget(_ rendered: String, maxChars: Int) -> String {
        guard maxChars > 0, rendered.count > maxChars else { return rendered }
        // 正文是命令输出，可能恰好含 `----- 元信息 -----`（cat 一份日志/文档
        // 就会遇到）。必须**从尾部**找最后一个标记：正向找会把真正的 footer
        // 当成正文裁掉，连带丢掉 log_id / hint / 状态信息。
        guard let bodyRange = rendered.range(of: bodyMarker),
              let metaRange = rendered.range(of: metaMarker, options: .backwards,
                                             range: bodyRange.upperBound..<rendered.endIndex) else {
            let marker = "\n… [输出预算收紧：\(rendered.count) → \(maxChars) 字符] …\n"
            let head = max(0, (maxChars - marker.count) / 2)
            let tail = max(0, maxChars - marker.count - head)
            return String(rendered.prefix(head)) + marker + String(rendered.suffix(tail))
        }
        let header = String(rendered[..<bodyRange.upperBound])
        let body = String(rendered[bodyRange.upperBound..<metaRange.lowerBound])
        let fullFooter = String(rendered[metaRange.lowerBound...])
        let marker = "\n… [输出预算 \(maxChars) 字符：正文已省略部分，完整输出按 log_id 回查] …\n"

        var footer = fullFooter
        var allowed = maxChars - header.count - footer.count - marker.count
        if allowed < 160 {
            footer = compactFooter(fullFooter)
            allowed = maxChars - header.count - footer.count - marker.count
        }
        if allowed <= 0 {
            // 预算极紧（remainingForTool 最低 600）：正文可以全丢，但退出状态、
            // log_id 与「可回查」提示必须留下，否则模型既判不了成败也查不到原文。
            let allLines = (header + footer).split(separator: "\n").map(String.init)
            let exitLine = String((allLines.first(where: { $0.hasPrefix("exit_code:") }) ?? "")
                .prefix(160))
            let idLine = allLines.first(where: { $0.hasPrefix("log_id:") }) ?? ""
            // 状态行可能很长（TIMEOUT / KILLED / CANCELLED 叠加）；先截短再按预算
            // 从末尾逐条丢弃，保证 exit_code 与 log_id 永远排在正文省略标记之前。
            let statusLines = allLines.filter { $0.contains("[状态]") }
                .map { String($0.prefix(120)) }
            func minimal(_ statuses: [String]) -> String {
                var s = "===== 命令结果（输出预算收紧）=====\n"
                if !exitLine.isEmpty { s += exitLine + "\n" }
                for line in statuses { s += line + "\n" }
                if !idLine.isEmpty { s += idLine + "\n" }
                s += bodyMarker
                s += "… [正文已按输出预算省略；完整输出请按 log_id 回查] …\n"
                s += "===== /命令结果 =====\n"
                return s
            }
            var kept = statusLines
            var text = minimal(kept)
            while text.count > maxChars, !kept.isEmpty {
                kept.removeLast()
                text = minimal(kept)
            }
            return text.count <= maxChars ? text : String(text.prefix(maxChars))
        }
        let head = allowed * 2 / 3
        let tail = allowed - head
        return header + String(body.prefix(head)) + marker + String(body.suffix(tail)) + footer
    }

    /// 预算极紧时只保留最有价值的回查/状态信息，不保留冗长 hint。
    private static func compactFooter(_ footer: String) -> String {
        var keep: [String] = []
        for line in footer.split(separator: "\n") {
            let text = String(line)
            if text.hasPrefix("log_id:") || text.hasPrefix("log_file:")
                || text.contains("[状态]") || text.hasPrefix("[note] [状态]") {
                keep.append(text)
            }
        }
        keep.append("hint: 正文已按输出预算收紧；完整输出请用 file_tools / shell_run 按 log_id 回查。")
        keep.append("===== /命令结果 =====")
        return metaMarker + keep.joined(separator: "\n") + "\n"
    }

    // MARK: 公开入口

    public static func process(_ invocation: ShellInvocation,
                               log: ShellOutputLog) -> ShellProcessedResult {
        let logged = log.finalize(exitCode: invocation.exitCode,
                                  duration: invocation.duration,
                                  timedOut: invocation.timedOut,
                                  cancelled: invocation.cancelled)
        let lineRange = log.resolvedLineRange()
        let norm = normalizePair(stdout: invocation.stdout, stderr: invocation.stderr)
        let lines = indexLines(norm)
        let segments = commandSegments(invocation.command)
        let programs = segments.compactMap { $0.first }
        let total = norm.totalChars
        let direct = total <= directReturnLimit
        // 超大规模输出：detectGenre 的逐行日志流判定与 buildSelection/genericFallback
        // 的逐行锚点过滤都是全量正则扫描，4MB 输入会累计数秒 CPU；降级为采样。
        let huge = !direct && total > hugeOutputThreshold
        let genre = huge ? .none : detectGenre(norm: norm)
        let cls = classify(invocation: invocation, norm: norm,
                           genre: genre, segments: segments)

        var selection: Selection
        var notes: [String] = invocation.notes
        if captureWasTruncated(invocation) {
            notes.append("[采集安全网] 单路输出超过 "
                + "\(ToolSupport.maxOutputChars) 字符，后续内容未进入处理器；"
                + "完整输出在日志段中（每路上限 \(ShellOutputLog.maxBytesPerStream / 1024 / 1024)MB，"
                + "超出会在段头标注），必须按 log_id 回查。正常输出不会触发此上限。")
        }
        if direct {
            selection = Selection(kept: Set(lines.indices))
            notes.append("[直返] 总输出 \(total) 字符 ≤ \(directReturnLimit)，未做压缩；仅完成规范化。")
        } else if huge {
            selection = samplingFallback(lines, notes: &notes)
            notes.append(fallbackNote(for: cls))
        } else {
            (selection, notes) = buildSelection(invocation: invocation, norm: norm,
                                                lines: lines, cls: cls, genre: genre,
                                                programs: programs, notes: notes)
        }

        var body = renderBody(lines, selection)
        if body.count > contextBudget {
            selection = genericFallback(lines, cls: cls, notes: &notes)
            notes.append(fallbackNote(for: cls))
            body = renderBody(lines, selection)
        }
        if body.count > contextBudget {
            // 保头尾截断：三段预算（head+anchor+tail）叠上行号前缀的渲染放大
            // 后必然略超 8000，一刀切 prefix 会恰好砍掉 tail 段——尾部是最新
            // 状态与错误信息，必须保住。
            let marker = "\n… [正文达到 \(contextBudget) 字符预算，中间省略；完整输出见 log_id] …"
            let headChars = max(0, (contextBudget - marker.count) / 2)
            let tailChars = max(0, contextBudget - marker.count - headChars)
            body = String(body.prefix(headChars)) + marker + String(body.suffix(tailChars))
            notes.append("[正文硬顶] 渲染后正文仍超过 \(contextBudget) 字符，已按字符数保头尾截断；"
                + "「已显示/省略」是行级选中统计，与这段字符级截断叠加，"
                + "实际展示行数以正文为准，完整内容按 log_id 回查。")
        }

        var rendered = render(invocation: invocation, norm: norm, cls: cls, genre: genre,
                              lines: lines, selection: selection, body: body,
                              notes: notes, logId: logged.id, logPath: logged.path,
                              logStartLine: lineRange?.lowerBound ?? 0,
                              logEndLine: lineRange?.upperBound ?? 0,
                              direct: direct)
        // 硬保证：外壳 + notes 再多也不能让总长越过 L0 豁免上限，
        // 否则内核 headTail 会把尾部的 log_id/hint 二次裁掉、模型无从回查。
        rendered = fitToBudget(rendered, maxChars: l0ExemptCap)
        return ShellProcessedResult(
            rendered: rendered,
            logId: logged.id,
            logPath: logged.path,
            logStartLine: lineRange?.lowerBound ?? 0,
            logEndLine: lineRange?.upperBound ?? 0,
            classification: cls.rawValue,
            shownLines: selection.kept.count,
            omittedLines: max(0, lines.count - selection.kept.count))
    }

    /// `BoundedOutputCollector.value()` 只在触发 4MB 内存安全网时插入此标记；
    /// 正常输出完整进入处理器。命中时仍要明确提示模型「后段未进入上下文」。
    static func captureWasTruncated(_ invocation: ShellInvocation) -> Bool {
        let marker = "后续内容未采集"
        return invocation.stdout.contains(marker) || invocation.stderr.contains(marker)
    }

    private static func fallbackNote(for cls: OutputClass) -> String {
        switch cls {
        case .data, .gitData:
            return "[通用兜底·数据型] 输出超过 \(contextBudget) 字符预算，"
                + "已保留 head 1000 / tail 3000 / 结构锚点窗口 4000；"
                + "中间内容是「按预算截断」而非语义删减，未展示部分必须按 log_id 回查，"
                + "不要据此认为数据只有头尾。"
        case .log, .effect, .generic:
            return "[通用兜底] 已按 \(contextBudget) 字符预算重排："
                + "head 1000 / tail 3000 / 锚点窗口 4000。"
        }
    }

    // MARK: 规范化（供日志侧复用）

    struct NormalizedOutput {
        let text: String
        let progressLines: Int
    }

    /// 去 ANSI 转义、处理 `\r` 进度覆盖、清除控制字符、紧凑化空白。
    /// 返回 `(清洗后的文本, 被折叠的进度行数)`。
    static func normalize(_ text: String) -> NormalizedOutput {
        guard !text.isEmpty else { return NormalizedOutput(text: "", progressLines: 0) }
        let withoutANSI = stripANSI(text)
        let crFree = withoutANSI.replacingOccurrences(of: "\r\n", with: "\n")
        var result: [String] = []
        var folded = 0
        for rawLine in crFree.split(separator: "\n", omittingEmptySubsequences: false) {
            let segments = String(rawLine).split(separator: "\r", omittingEmptySubsequences: false)
            if segments.count > 1 {
                folded += segments.count - 1
                // 进度条覆盖：只保留最后一次覆写后的最终状态。
                let last = segments.last(where: { !$0.trimmingCharacters(in: .whitespaces).isEmpty })
                    ?? segments.last ?? ""
                result.append(String(last))
            } else {
                result.append(String(rawLine))
            }
        }
        let cleaned: [String] = result.map {
            stripControlCharacters($0).trimmingCharacters(in: CharacterSet(charactersIn: " \t"))
        }
        // 2 行及以上连续空行压成 1 行（格式紧凑，不删任何有内容的行）。
        var compact: [String] = []
        var blankRun = 0
        for line in cleaned {
            if line.isEmpty {
                blankRun += 1
                if blankRun <= 1 { compact.append("") }
            } else {
                blankRun = 0
                compact.append(line)
            }
        }
        while compact.last?.isEmpty == true { compact.removeLast() }
        return NormalizedOutput(text: compact.joined(separator: "\n"), progressLines: folded)
    }

    /// 日志落盘侧的逐行规范化：只去 ANSI / `\r` 进度中间帧 / 控制字符，
    /// **不** trim 行尾空白、不压空行、不丢尾部空行 —— 保证「全量日志」不丢信息。
    static func normalizeLineForLog(_ line: String) -> String {
        let noANSI = stripANSI(line)
        let segments = noANSI.split(separator: "\r", omittingEmptySubsequences: false)
        let last = segments.last(where: { !$0.trimmingCharacters(in: .whitespaces).isEmpty })
            ?? segments.last ?? ""
        return stripControlCharacters(String(last))
    }

    static func stripANSI(_ text: String) -> String {
        // 快速路径：绝大多数行没有 ESC，避免为每行构造 scalar 数组。
        guard text.unicodeScalars.contains(where: { $0.value == 0x1B }) else { return text }
        let scalars = Array(text.unicodeScalars)
        var out: [Unicode.Scalar] = []
        out.reserveCapacity(scalars.count)
        var i = 0
        while i < scalars.count {
            guard scalars[i].value == 0x1B else {
                out.append(scalars[i])
                i += 1
                continue
            }
            i += 1
            guard i < scalars.count else { break }
            let intro = scalars[i].value
            if intro == 0x5B {                    // ESC [  CSI
                i += 1
                while i < scalars.count, !(scalars[i].value >= 0x40 && scalars[i].value <= 0x7E) {
                    i += 1
                }
                if i < scalars.count { i += 1 }
            } else if intro == 0x5D {             // ESC ]  OSC
                i += 1
                while i < scalars.count {
                    if scalars[i].value == 0x07 { i += 1; break }
                    if scalars[i].value == 0x1B {
                        i += 1
                        if i < scalars.count, scalars[i].value == 0x5C { i += 1 }
                        break
                    }
                    i += 1
                }
            } else if intro >= 0x20 && intro <= 0x2F {  // ESC ( B 之类的字符集选择
                i += 2
            } else {
                i += 1
            }
        }
        var view = String.UnicodeScalarView()
        for scalar in out { view.append(scalar) }
        return String(view)
    }

    static func stripControlCharacters(_ line: String) -> String {
        // 快速路径：无控制字符时原样返回，避免逐行重建 UnicodeScalarView。
        guard line.unicodeScalars.contains(where: { Self.isControlScalar($0.value) }) else {
            return line
        }
        var view = String.UnicodeScalarView()
        for scalar in line.unicodeScalars where !Self.isControlScalar(scalar.value) {
            view.append(scalar)
        }
        return String(view)
    }

    private static func isControlScalar(_ v: UInt32) -> Bool {
        if v == 0x0A || v == 0x09 { return false }   // 换行/制表要保留
        if v < 0x20 || (v >= 0x7F && v <= 0x9F) { return true }
        return v == 0x200B || v == 0x200E || v == 0x200F || v == 0xFEFF
    }

    // MARK: 内部模型

    enum OutputClass: String {
        case data = "DATA"
        case log = "LOG"
        case effect = "EFFECT"
        case gitData = "GIT_DATA"
        case generic = "GENERIC"
    }

    enum Genre: String {
        case traceback, jvm, pytest, cargo, gotest, jest, compile, diff, json, log, install, dataframe, none
    }

    struct NormalizedPair {
        let stdout: String
        let stderr: String
        let stdoutLines: [String]
        let stderrLines: [String]
        let progressLines: Int
        let totalChars: Int
    }

    struct IndexedLine {
        let index: Int
        let number: Int
        let channel: ShellOutputLog.Channel
        let text: String
    }

    struct Selection {
        var kept: Set<Int> = []
        var annotations: [Int: [String]] = [:]
    }

    private static func normalizePair(stdout: String, stderr: String) -> NormalizedPair {
        let out = normalize(stdout)
        let err = normalize(stderr)
        return NormalizedPair(
            stdout: out.text, stderr: err.text,
            stdoutLines: splitLines(out.text), stderrLines: splitLines(err.text),
            progressLines: out.progressLines + err.progressLines,
            totalChars: out.text.count + err.text.count)
    }

    private static func splitLines(_ text: String) -> [String] {
        guard !text.isEmpty else { return [] }
        var lines = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        while lines.last?.isEmpty == true { lines.removeLast() }
        return lines
    }

    private static func indexLines(_ norm: NormalizedPair) -> [IndexedLine] {
        var result: [IndexedLine] = []
        result.reserveCapacity(norm.stdoutLines.count + norm.stderrLines.count)
        for (i, text) in norm.stdoutLines.enumerated() {
            result.append(IndexedLine(index: result.count, number: i + 1,
                                      channel: .stdout, text: text))
        }
        for (i, text) in norm.stderrLines.enumerated() {
            result.append(IndexedLine(index: result.count, number: i + 1,
                                      channel: .stderr, text: text))
        }
        return result
    }

    // MARK: 正则词典

    private enum Patterns {
        static let critical = make(
            #"(Traceback \(most recent call last\)|Exception|Error:|error\[E\d+\]|error:"#
            + #"|fatal error:|FAILED|--- FAIL:|panicked at|AssertionError|Segmentation fault"#
            + #"|Killed|OutOfMemory|OOMKilled|Permission denied|No such file|command not found"#
            + #"|undefined reference|cannot find|ModuleNotFoundError|npm ERR!|ERR!"#
            + #"|panic:|^E\s+|WARNING|warning:|File \"|error: cannot|fatal:|FAIL|Assertion)"#)
        static let summary = make(
            #"(^\s*=+ .*(passed|failed|error).* =+\s*$|^test result:|^\s*Tests:\s"#
            + #"|^(ok|FAIL)\s+\S+|\b\d+ (passed|failed|skipped|warnings?|errors?)\b"#
            + #"|^(BUILD SUCCESS|BUILD FAILURE|Finished|Done in|Compiled)"#
            + #"|Successfully installed|added \d+ packages|^\[.*\]\s+\d+ (installed|packages))"#)
        static let libFrame = make(
            #"(site-packages|dist-packages|/usr/lib/python|node_modules"#
            + #"|/rustc/|\.cargo/registry|/go/pkg/mod)"#)
        static let stats = make(
            #"\b\d+ (passed|failed|skipped|warnings?|errors?|packages?|installed|tests?|files?)\b"#
            + #"|Successfully installed|Done in|Compiled|Finished|BUILD (SUCCESS|FAILURE)"#)
        static let passed = make(
            #"(PASSED|^\s*ok\s+\d+|^\s*✓|^\s*✔|passed\b|\bPASS\b|^\s*test .* \.\.\. ok)"#)
        static let progress = make(
            #"(\d{1,3}%|Collecting |Downloading |Using cached |Requirement already satisfied"#
            + #"|^\s*[|/\\\-]+\s*$|^\s*\[[=#>\s.]{4,}\])"#)
        static let logLevel = make(
            #"^(TRACE|DEBUG|INFO)\b|^\[(TRACE|DEBUG|INFO)\]"#)
        /// 日志流体裁的「逐行」判据：日期后面必须带时间（或方括号时间戳/级别前缀），
        /// 否则「每行以日期开头的 CSV」会被当成日志流，成功退出时只剩头尾十几行、
        /// 中间上百分数据行被误删。
        static let logLine = make(
            #"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|^\[\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}"#
            + #"|^(INFO|WARN|DEBUG|ERROR|TRACE)\b|^\[(INFO|WARN|DEBUG|ERROR|TRACE)\]"#)
        /// 数据型/补丁型输出的骨架锚点：超预算时至少要能看见 diff 的文件头与 hunk，
        /// 否则 head+tail 会让人误以为补丁只有头尾两段。
        static let structure = make(
            #"^diff --git |^@@ -\d+|^commit [0-9a-f]{7,}|^index |^\+\+\+ |^--- a/"#)
        static let killed = make(
            #"(Killed|SIGKILL|signal 9|OutOfMemory|OOMKilled|Cannot allocate memory"#
            + #"|std::bad_alloc|bad_alloc|MemoryError|Terminated)"#)
        static let templateTime = make(#"\b\d{4}-\d{2}-\d{2}[T ][0-9:.+Z-]+\b"#)
        static let templateVersion = make(#"\b\d+(?:\.\d+){1,}\b"#)
        static let templateUUID = make(#"\b[0-9a-fA-F]{8}-[0-9a-fA-F-]{16,}\b"#)
        static let templateHex = make(#"0x[0-9a-fA-F]+"#)
        static let templatePath = make(#"(?:/[\w.\-]+){2,}"#)
        static let templateQuote = make(#""[^"]*"|'[^']*'"#)
        // 纯数字串整体替换：`12ms` / `file_1` / `99%` 都属于变量部分，
        // 不能用 \b\d+\b（数字后紧跟字母时没有词边界，会漏掉）。
        static let templateNumber = make(#"\d+"#)
        static let templateSpace = make(#"\s+"#)

        /// JSON / 日志流不在这里按「任意一行命中」判定：前者要求首行可解析，
        /// 后者要求多行占比达标，否则 `[INFO]` 行或 CSV 日期行会大面积误判。
        static let strongGenres: [(Genre, NSRegularExpression?)] = [
            (.traceback, make(#"Traceback \(most recent call last\):"#)),
            (.jvm, make(#"Exception in thread|^\s+at [\w.$]+\([\w.]+:\d+\)"#)),
            (.pytest, make(#"=+ test session starts|=+ \d+ (failed|passed)"#)),
            (.cargo, make(#"^test result: |^error\[E\d+\]|panicked at"#)),
            (.gotest, make(#"^--- FAIL:|^FAIL\s+\S+|^ok\s+\S+\s"#)),
            (.jest, make(#"Tests:\s+\d+ (failed|passed)"#)),
            (.compile, make(#"^\S+:\d+:\d+: (error|warning):"#)),
            (.diff, make(#"^diff --git |^@@ -\d+"#)),
        ]

        private static func make(_ pattern: String) -> NSRegularExpression? {
            try? NSRegularExpression(pattern: pattern,
                                     options: [.caseInsensitive, .anchorsMatchLines])
        }
    }

    private static func hits(_ re: NSRegularExpression?, in text: String) -> Bool {
        guard let re else { return false }
        return re.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    private static func replacing(_ re: NSRegularExpression?, in text: String,
                                  with template: String) -> String {
        guard let re else { return text }
        return re.stringByReplacingMatches(in: text,
                                           range: NSRange(text.startIndex..., in: text),
                                           withTemplate: template)
    }

    // MARK: 命令解析与分类

    static let dataCommands: Set<String> = [
        "ls", "dir", "vdir", "tree", "pwd", "echo", "printf", "cat", "bat", "head", "tail",
        "nl", "wc", "stat", "file", "find", "fd", "grep", "rg", "ag", "ack", "jq", "yq",
        "env", "printenv", "which", "whereis", "type", "readlink", "realpath", "basename",
        "dirname", "date", "whoami", "id", "uname", "hostname", "df", "du", "ps",
        "md5sum", "sha256sum",
        // 回查/精确取行类：hint 明确让模型用 sed -n / awk / grep 从日志取回原文，
        // 若不在 DATA 集合里，回查结果会被当 GENERIC 激进压缩 + 模板折叠成 xN，
        // 等于「回查链路把自己要取回的内容又压没了」。
        "sed", "awk", "gawk", "cut", "tr", "uniq", "paste", "column", "comm", "join",
        "sort", "od", "xxd", "strings", "iconv", "diff", "tee", "less", "more",
    ]
    /// 已由调用方明确指定行范围/模式的取行命令：输出就是答案本身，
    /// 即便内容看起来像日志流也不许被 `.log` 体裁覆写成激进压缩。
    /// `cat`/`tail`/`head` 不在此列 —— 它们常被用来「浏览日志」，仍按 LOG 抽取。
    private static let verbatimCommands: Set<String> =
        ["sed", "awk", "gawk", "grep", "rg", "ag", "ack", "jq", "yq",
         "cut", "tr", "uniq", "paste", "comm", "join", "sort", "strings", "iconv"]
    static let logCommands: Set<String> = [
        "pytest", "jest", "vitest", "cargo", "go", "make", "cmake", "ninja", "gcc", "clang",
        "tsc", "webpack", "vite", "eslint", "ruff", "mypy", "clippy", "npm", "pnpm", "yarn",
        "pip", "poetry", "mvn", "gradle", "docker", "kubectl", "terraform", "ansible",
    ]
    static let effectCommands: Set<String> = [
        "mkdir", "touch", "rm", "cp", "mv", "chmod", "chown", "ln", "cd", "export",
        "source", "true",
    ]
    static let gitDataCommands: Set<String> = [
        "status", "diff", "log", "show", "branch", "tag", "ls-files", "blame", "remote", "config",
    ]
    private static let wrappers: Set<String> =
        ["sudo", "env", "time", "command", "nohup", "nice", "builtin", "xargs", "uv", "npx"]
    private static let installers: Set<String> =
        ["pip", "pip3", "npm", "pnpm", "yarn", "poetry", "mvn", "gradle", "apt", "brew"]

    /// 单条命令的词法切分（引号感知，不把引号里的 `|`/`&&` 当分隔符）。
    static func programTokens(_ command: String) -> [String] {
        var tokens: [String] = []
        var current = ""
        var quote: Character? = nil
        for ch in command {
            if let q = quote {
                if ch == q { quote = nil } else { current.append(ch) }
            } else if ch == "\"" || ch == "'" {
                quote = ch
            } else if ch == " " || ch == "\t" {
                if !current.isEmpty { tokens.append(current); current = "" }
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty { tokens.append(current) }

        while let first = tokens.first {
            let base = (first as NSString).lastPathComponent
            if wrappers.contains(base) { tokens.removeFirst(); continue }
            // 只丢真正的 `FOO=bar` 环境赋值；普通命令名不能被误判成赋值。
            if first.contains("="), !first.hasPrefix("-"),
               Set(first.prefix(while: { $0 != "=" })).allSatisfy({
                   $0.isLetter || $0.isNumber || $0 == "_"
               }) { tokens.removeFirst(); continue }
            break
        }
        // python -m pytest / python3 -m pip install 之类：把 -m 后的模块当程序。
        if let first = tokens.first, (first as NSString).lastPathComponent.hasPrefix("python"),
           tokens.count >= 3, tokens[1] == "-m" {
            return [(tokens[2] as NSString).lastPathComponent] + Array(tokens.dropFirst(3))
        }
        return tokens.map { ($0 as NSString).lastPathComponent }
    }

    /// 把一条 shell 命令按 `;` / `&&` / `||` / `|` / 换行拆成所有执行段。
    /// 只看第一段会犯大错：`mkdir x && pytest -q` 若判成 EFFECT，
    /// 成功时就会把整份测试输出折叠成一行确认。
    static func commandSegments(_ command: String) -> [[String]] {
        var pieces: [String] = []
        var buffer = ""
        var quote: Character? = nil
        func flush() {
            let text = buffer.trimmingCharacters(in: .whitespaces)
            if !text.isEmpty { pieces.append(text) }
            buffer = ""
        }
        let chars = Array(command)
        var i = 0
        while i < chars.count {
            let ch = chars[i]
            if let q = quote {
                buffer.append(ch)
                if ch == q { quote = nil }
                i += 1
                continue
            }
            if ch == "\"" || ch == "'" {
                quote = ch
                buffer.append(ch)
                i += 1
                continue
            }
            if ch == "\n" || ch == ";" {
                flush()
                i += 1
                continue
            }
            if ch == "|" || ch == "&" {
                flush()
                while i < chars.count,
                      chars[i] == "|" || chars[i] == "&" || chars[i] == " " || chars[i] == "\t" {
                    i += 1
                }
                continue
            }
            buffer.append(ch)
            i += 1
        }
        flush()
        return pieces.map { programTokens($0) }.filter { !$0.isEmpty }
    }

    static func commandPrograms(_ command: String) -> [String] {
        commandSegments(command).compactMap { $0.first }
    }

    static func detectGenre(norm: NormalizedPair) -> Genre {
        let text = norm.stdout + "\n" + norm.stderr
        // 强特征优先：这些体裁有明确标志，不会误判。
        for (genre, re) in Patterns.strongGenres where hits(re, in: text) { return genre }
        // JSON：必须首行以 {/[ 开头且真的能解析。不能因为日志里的 `[INFO]`
        // 这类方括号行就判成 JSON（否则日志流体裁永远识别不到、INFO 行也不折叠）。
        let firstNonEmpty = norm.stdoutLines.first(where: {
            !$0.trimmingCharacters(in: .whitespaces).isEmpty
        })?.trimmingCharacters(in: .whitespaces) ?? ""
        if let first = firstNonEmpty.first, first == "{" || first == "[",
           let data = norm.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
            .data(using: .utf8),
           (try? JSONSerialization.jsonObject(with: data)) != nil {
            return .json
        }
        // 日志流：要求足够多行带时间戳/级别前缀，避免 CSV 首行日期之类误判。
        let logLike = norm.stdoutLines.filter { hits(Patterns.logLine, in: $0) }.count
            + norm.stderrLines.filter { hits(Patterns.logLine, in: $0) }.count
        let allLines = max(1, norm.stdoutLines.count + norm.stderrLines.count)
        if logLike >= 5, logLike * 10 >= allLines * 3 { return .log }
        if looksLikeDataFrame(norm.stdoutLines) { return .dataframe }
        return .none
    }

    static func classify(invocation: ShellInvocation, norm: NormalizedPair,
                         genre: Genre, segments: [[String]]) -> OutputClass {
        let errorish: Set<Genre> = [.traceback, .jvm, .pytest, .cargo, .gotest, .jest, .compile]
        if invocation.tool == "code_run" {
            // code_run 的输出通常就是答案；脚本自己打印的时间戳流仍按 DATA 直返，
            // 只有明确的测试/编译/异常日志才按 LOG 抽取。
            return errorish.contains(genre) ? .log : .data
        }
        // 精确取行/回查命令优先于**所有判定**：回查最常见的目标恰恰是
        // 错误段，内容必然命中 Traceback / FAIL / error 等 errorish 体裁，
        // 若被体裁抢先就会被激进压缩，等于回查不到原文。
        // 限定「整条命令都是取行/只读数据类」，避免 `pytest | sed -n ...`
        // 这类真实测试输出被误判成 DATA 而不压缩。
        let programs = segments.compactMap { $0.first }
        let hasVerbatim = programs.contains { verbatimCommands.contains($0) }
        let verbatimOnly = hasVerbatim && programs.allSatisfy {
            !logCommands.contains($0)
                && (verbatimCommands.contains($0) || dataCommands.contains($0))
        }
        if verbatimOnly { return .data }

        // 命令集判定优先于**一切体裁判定**：DATA 集合的定义是「输出即答案，
        // 禁止语义删减」。`cat app.log`、`tail -n 200 app.log`、
        // `head traceback.txt` 等 DATA 命令的输出必须整份保留，
        // 不能因为内容像日志流/错误栈就被当 LOG 激进压缩
        // （超预算时仍走 genericFallback head/tail 兜底，有标记可回查）。
        var hasLog = false, hasData = false, hasEffect = false, hasGitData = false
        for tokens in segments {
            guard let first = tokens.first else { continue }
            if first == "git" {
                // 子命令不一定紧跟 git：`git -C dir status` / `git -c x=y log`
                // 都常见。跳过旗标（-C/-c 连带其取值）后取第一个位置参数。
                var i = 1
                while i < tokens.count {
                    let token = tokens[i]
                    if token.hasPrefix("-") {
                        i += token.lowercased() == "-c" ? 2 : 1
                        continue
                    }
                    if gitDataCommands.contains(token) { hasGitData = true }
                    break
                }
                continue
            }
            if logCommands.contains(first) { hasLog = true; continue }
            if dataCommands.contains(first) { hasData = true; continue }
            if effectCommands.contains(first) { hasEffect = true; continue }
        }
        if hasLog { return .log }
        if hasGitData { return .gitData }
        if hasData { return .data }
        if hasEffect { return .effect }
        // 体裁兜底：命令不在任何已知集合时（自定义脚本/CLI）按输出内容判定，
        // 让几万行 INFO/DEBUG 的日志流与错误输出仍能被抽取压缩。
        if errorish.contains(genre) { return .log }
        if genre == .diff { return .gitData }
        if genre == .log { return .log }
        return .generic
    }

    // MARK: 抽取策略

    private static func buildSelection(invocation: ShellInvocation, norm: NormalizedPair,
                                      lines: [IndexedLine], cls: OutputClass, genre: Genre,
                                      programs: [String],
                                      notes: [String]) -> (Selection, [String]) {
        var selection = Selection()
        var notes = notes
        let stdoutEnd = max(0, norm.stdoutLines.count - 1)
        let stderrStart = norm.stdoutLines.count
        let stderrEnd = lines.count - 1
        let stdoutIndices = lines.indices.filter { $0 <= stdoutEnd }
        let stderrIndices = lines.indices.filter { $0 >= stderrStart && $0 <= stderrEnd }

        let critical = Set(lines.indices.filter { hits(Patterns.critical, in: lines[$0].text) })
        let summary = Set(lines.indices.filter { hits(Patterns.summary, in: lines[$0].text) })
        let protect = critical.union(summary)
        let failed = invocation.timedOut || invocation.cancelled || (invocation.exitCode ?? -1) != 0

        func windows(_ anchors: Set<Int>, _ radius: Int) -> Set<Int> {
            var result = Set<Int>()
            for anchor in anchors {
                let lower: Int
                let upper: Int
                if anchor <= stdoutEnd {
                    lower = max(0, anchor - radius)
                    upper = min(stdoutEnd, anchor + radius)
                } else {
                    lower = max(stderrStart, anchor - radius)
                    upper = min(stderrEnd, anchor + radius)
                }
                if lower <= upper { result.formUnion(lower...upper) }
            }
            return result
        }

        func head(_ count: Int) -> Set<Int> { Set(stdoutIndices.prefix(count)) }
        func tail(_ count: Int) -> Set<Int> { Set(lines.indices.suffix(count)) }

        // 大 JSON / dataframe：保留 schema/shape + 头尾样本 + 统计，不灌全量。
        if genre == .json, let jsonLines = summarizeJSON(norm.stdout) {
            selection.kept = head(4).union(tail(4)).union(windows(critical, 3))
            notes.append(contentsOf: jsonLines)
            notes.append("[大 JSON] 仅保留 schema/shape + 头尾样本 + 统计；完整内容见 log_id。")
            return (selection, notes)
        }
        if genre == .dataframe, let frameLines = summarizeDataFrame(norm.stdoutLines) {
            selection.kept = head(6).union(tail(6)).union(windows(critical, 3))
            notes.append(contentsOf: frameLines)
            notes.append("[大表格] 仅保留表头 + 头尾样本行 + 行列统计；完整内容见 log_id。")
            return (selection, notes)
        }

        switch cls {
        case .data:
            selection.kept = Set(lines.indices)
            notes.append("[DATA] 输出即答案：仅做 ANSI 清洗/进度覆盖/格式紧凑，禁止语义删减。")
            if failed {
                selection.kept.formUnion(windows(critical, 3))
                notes.append("[退出码非 0] 额外标出错误锚点 ±3 行窗口。")
            }

        case .gitData:
            selection.kept = Set(lines.indices)
            notes.append("[GIT_DATA] git diff/log/show 等输出默认全量保留（不做语义删减）。")

        case .effect:
            if !failed {
                if norm.stdoutLines.isEmpty && norm.stderrLines.isEmpty {
                    selection.kept = []
                    notes.append("✓ 操作成功：exit_code=0，耗时 "
                        + String(format: "%.2f", invocation.duration) + "s，无输出"
                        + "（折叠为这一行确认）。")
                } else {
                    // `cp -v` / `mv -v` / `source env.sh` 之类会产生有意义输出，
                    // 不能无条件折叠成一行确认，否则「正常需要的输出」被误伤。
                    selection.kept = Set(stderrIndices)
                        .union(Set(stdoutIndices.suffix(12)))
                        .union(windows(critical, 3))
                        .union(summary)
                        .union(Set(lines.indices.filter {
                            hits(Patterns.stats, in: lines[$0].text)
                        }))
                    notes.append("✓ 操作成功（有输出）：保留 stderr 全文 + "
                        + "stdout 尾部 12 行 / 错误锚点 / 统计；"
                        + "未折叠成一行确认，以免丢掉 `cp -v` 之类的结果。")
                }
            } else {
                selection.kept = Set(stderrIndices)
                    .union(windows(critical, 5))
                    .union(head(5)).union(tail(10))
                notes.append("[EFFECT 失败] stderr 全量保留（\(norm.stderrLines.count) 行），"
                    + "stdout 给错误锚点 ±5 行窗口。")
            }

        case .log, .generic:
            if failed {
                // 保守压缩：stderr 近全量，stdout 错误区域给大窗口。
                selection.kept = Set(stderrIndices)
                    .union(windows(critical, 5))
                    .union(windows(summary, 2))
                    .union(summary).union(head(10)).union(tail(25))
                notes.append("[退出码非 0] 保守压缩：stderr 近全量保留；"
                    + "stdout 错误锚点 ±5 行、摘要 ±2 行。")
            } else {
                // 激进压缩：只保留最后几行 + 统计 + 错误/警告。
                selection.kept = summary.union(critical)
                    .union(windows(critical, 3))
                    .union(windows(summary, 2))
                    .union(tail(15)).union(head(3))
                    .union(Set(lines.indices.filter { hits(Patterns.stats, in: lines[$0].text) }))
                notes.append("[exit 0] 激进压缩：只保留错误/警告/摘要/尾部 + 统计信息。")
            }
            applyGenre(invocation: invocation, lines: lines, genre: genre,
                       programs: programs, critical: critical,
                       selection: &selection, notes: &notes, protect: protect,
                       windows: windows)
        }

        // 折叠去重（保护错误/摘要锚点行）。DATA/GIT_DATA 的输出即答案，
        // 禁止任何语义删减，因此只做规范化，不折叠。
        // 非零退出时 stderr 是定位根因的关键证据，整段纳入保护集合，
        // 避免「同模板 xN」把一组各不相同的错误行悄悄吃掉。
        // EFFECT 成功时留下的是 `cp -v` / `mv -v` 之类「每行同模板但对象名不同」
        // 的结果行，模板折叠会把它们压成一行 xN、丢掉具体文件名，故整段跳过。
        var foldProtect = protect
        if failed { foldProtect.formUnion(stderrIndices) }
        let skipFold = cls == .data || cls == .gitData || (cls == .effect && !failed)
        if !skipFold {
            fold(lines: lines, selection: &selection, notes: &notes, protect: foldProtect)
        }
        return (selection, notes)
    }

    private static func applyGenre(invocation: ShellInvocation, lines: [IndexedLine],
                                   genre: Genre, programs: [String], critical: Set<Int>,
                                   selection: inout Selection, notes: inout [String],
                                   protect: Set<Int>,
                                   windows: (Set<Int>, Int) -> Set<Int>) {
        let stderrStart = lines.filter { $0.channel == .stdout }.count
        let stderrIndices = Set(lines.indices.filter { $0 >= stderrStart })

        switch genre {
        case .traceback:
            let lib = Set(lines.indices.filter { hits(Patterns.libFrame, in: lines[$0].text) })
            // `Patterns.critical` 里有 `File "`，导致每一条 traceback 帧都进了
            // protect、库帧永远折不掉（等于这个分支形同虚设）。这里对库帧单独
            // 放行：只保留用户代码帧、摘要行与异常消息。
            let summary = Set(lines.indices.filter { hits(Patterns.summary, in: lines[$0].text) })
            let folded = lib.intersection(selection.kept).subtracting(summary)
            selection.kept.subtract(folded)
            // 异常类型/消息总在 stderr 末尾，必须保留。
            selection.kept.formUnion(Set(lines.indices.suffix(8)).intersection(stderrIndices))
            notes.append("[Python Traceback] 保留异常类型/消息 + 用户代码帧；"
                + "折叠 site-packages 库帧 \(folded.count) 行。")
            // 注释必须挂在「仍会渲染」的行上，否则省略行上的 annotation 永远不显示。
            if let anchor = selection.kept.min() {
                selection.annotations[anchor, default: []].append(
                    "↳ [库帧已折叠 x\(folded.count)] 见 log_id 回查")
            }

        case .pytest, .jest, .gotest, .cargo:
            let passed = Set(lines.indices.filter { hits(Patterns.passed, in: lines[$0].text) })
                .intersection(selection.kept).subtracting(protect)
            selection.kept.subtract(passed)
            notes.append("[测试框架] 折叠通过项 \(passed.count) 行；保留摘要行 + 失败用例详情。")
            // FAILURES / failed 详情区整体保留（有上限，防病态输出）。
            if let start = lines.firstIndex(where: {
                $0.text.contains("FAILURES") || $0.text.contains("Failed tests")
                    || $0.text.contains("FAILURES AND ERRORS")
            }) {
                let end = min(lines.count, start + 200)
                selection.kept.formUnion(start..<end)
                notes.append("[测试框架] 已保留失败用例详情区 out/err 行 \(start + 1)–\(end)。")
            }
            selection.kept.formUnion(windows(critical, 3))

        case .compile:
            let errors = Set(lines.indices.filter {
                let t = lines[$0].text
                return t.contains("error:") || t.contains("error[E") || t.contains("warning:")
            })
            selection.kept.formUnion(windows(errors, 3))
            if let first = errors.min() {
                selection.kept.formUnion(windows(Set([first]), 6))
                notes.append("[编译错误] 首个错误给 ±6 行上下文（根因常在第一个）。")
            }
            notes.append("[编译错误] 保留全部 error/warning 行及其 ±3 行上下文。")

        case .diff:
            selection.kept = Set(lines.indices)
            notes.append("[diff] 补丁内容全量保留。")

        case .log:
            let debug = Set(lines.indices.filter { hits(Patterns.logLevel, in: lines[$0].text) })
                .intersection(selection.kept).subtracting(protect)
            selection.kept.subtract(debug)
            notes.append("[日志流] 折叠 DEBUG/INFO/TRACE \(debug.count) 行；"
                + "保留 WARN/ERROR 与错误锚点上下文。")

        default:
            break
        }

        if programs.contains(where: { installers.contains($0) }) {
            let noise = Set(lines.indices.filter { hits(Patterns.progress, in: lines[$0].text) })
                .intersection(selection.kept).subtracting(protect)
            selection.kept.subtract(noise)
            selection.kept.formUnion(Set(lines.indices.filter {
                hits(Patterns.summary, in: lines[$0].text)
            }))
            notes.append("[安装输出] 折叠 Collecting/Downloading/进度 \(noise.count) 行；"
                + "保留最终结果与错误。")
        }
        _ = invocation
    }

    // MARK: 显著性过滤与通用兜底

    /// 超大规模输出的降级采样：跳过逐行正则全扫，head/tail 按通道预算 +
    /// 锚点按步长抽样（每 64 行查 1 行），把 4MB 级病态输入压到毫秒级。
    /// 信息不丢：全量已落盘日志，hint 与省略标记都可回查。
    private static func samplingFallback(_ lines: [IndexedLine],
                                         notes: inout [String]) -> Selection {
        var selection = Selection()
        let outLines = lines.filter { $0.channel == .stdout }
        let errLines = lines.filter { $0.channel == .stderr }
        let both = !outLines.isEmpty && !errLines.isEmpty
        let headPer = both ? 2_000 : 4_000
        let tailPer = both ? 2_000 : 4_000
        let anchorBudget = 8_000
        func take<S: Sequence>(_ candidates: S, budget: Int) where S.Element == IndexedLine {
            var used = 0
            for line in candidates {
                guard used < budget else { break }
                selection.kept.insert(line.index)
                used += min(line.text.count, maxRenderedLineChars) + 16
            }
        }
        take(outLines, budget: headPer)
        take(errLines, budget: headPer)
        take(outLines.reversed(), budget: tailPer)
        take(errLines.reversed(), budget: tailPer)

        let stderrStart = outLines.count
        var used = 0
        var offset = 0
        while offset < lines.count, used < anchorBudget {
            let line = lines[offset]
            if hits(Patterns.critical, in: line.text)
                || hits(Patterns.summary, in: line.text) {
                let lower = offset <= stderrStart - 1
                    ? max(0, offset - 3) : max(stderrStart, offset - 3)
                let upper = offset <= stderrStart - 1
                    ? min(stderrStart - 1, offset + 3) : min(lines.count - 1, offset + 3)
                if lower <= upper {
                    for index in lower...upper where !selection.kept.contains(index) {
                        selection.kept.insert(index)
                        used += min(lines[index].text.count, maxRenderedLineChars) + 16
                    }
                }
            }
            offset += 64
        }
        notes.append("[超大规模降级] 输出超过 \(hugeOutputThreshold) 字符，跳过逐行体裁/显著性扫描，"
            + "仅保留 head/tail 样本与步长抽样锚点；完整输出见 log_id。")
        return selection
    }

    private static func genericFallback(_ lines: [IndexedLine], cls: OutputClass,
                                        notes: inout [String]) -> Selection {
        var selection = Selection()
        let headBudget = 1_000
        let tailBudget = 3_000
        let anchorBudget = 4_000
        // head/tail 必须按通道分别给预算：原来的 tail 取的是「全部行」的尾部，
        // 一旦 stderr 有内容，stdout 的尾部样本会被整段挤掉（stdout 是数据主体时
        // 恰好丢掉最新结果）。两路都有内容时各分一半，只有一路时用满预算。
        let outLines = lines.filter { $0.channel == .stdout }
        let errLines = lines.filter { $0.channel == .stderr }
        let both = !outLines.isEmpty && !errLines.isEmpty
        let headPer = both ? headBudget / 2 : headBudget
        let tailPer = both ? tailBudget / 2 : tailBudget
        func take<S: Sequence>(_ candidates: S, budget: Int) where S.Element == IndexedLine {
            var used = 0
            for line in candidates {
                guard used < budget else { break }
                selection.kept.insert(line.index)
                used += min(line.text.count, maxRenderedLineChars) + 16
            }
        }
        take(outLines, budget: headPer)
        take(errLines, budget: headPer)
        take(outLines.reversed(), budget: tailPer)
        take(errLines.reversed(), budget: tailPer)
        let structured = cls == .data || cls == .gitData
        let anchors = Set(lines.indices.filter {
            hits(Patterns.critical, in: lines[$0].text)
                || hits(Patterns.summary, in: lines[$0].text)
                || (structured && hits(Patterns.structure, in: lines[$0].text))
        })
        let stderrStart = lines.filter { $0.channel == .stdout }.count
        var used = 0
        for anchor in anchors.sorted() {
            guard used < anchorBudget else { break }
            let lower = anchor <= stderrStart - 1
                ? max(0, anchor - 3) : max(stderrStart, anchor - 3)
            let upper = anchor <= stderrStart - 1
                ? min(stderrStart - 1, anchor + 3) : min(lines.count - 1, anchor + 3)
            guard lower <= upper else { continue }
            let fresh = (lower...upper).filter { !selection.kept.contains($0) }
            if fresh.isEmpty { continue }
            for index in fresh {
                selection.kept.insert(index)
                used += min(lines[index].text.count, maxRenderedLineChars) + 16
            }
        }
        notes.append("[显著性过滤] 锚点命中 \(anchors.count) 行，按 grep -C 3 保留上下文；"
            + "锚点词典含 Rust error[E…]、Go panic:、pytest E 前缀、shell Killed 等生态扩展"
            + (structured ? "，并额外识别 diff/commit/hunk 等结构锚点" : "") + "。")
        return selection
    }

    // MARK: 折叠去重

    private static func fold(lines: [IndexedLine], selection: inout Selection,
                             notes: inout [String], protect: Set<Int>) {
        let ordered = selection.kept.sorted()
        // 1) 连续相同行 → xN。
        var duplicates = 0
        var i = 0
        while i < ordered.count {
            var j = i + 1
            while j < ordered.count,
                  ordered[j] == ordered[j - 1] + 1,
                  lines[ordered[j]].text == lines[ordered[i]].text,
                  !lines[ordered[i]].text.isEmpty { j += 1 }
            let count = j - i
            if count >= 2 {
                for k in (i + 1)..<j { selection.kept.remove(ordered[k]) }
                selection.annotations[ordered[i], default: []].append(
                    "↳ [连续相同行 x\(count)] 后续 \(count - 1) 行已折叠")
                duplicates += count - 1
            }
            i = j
        }

        // 2) 模板相同（只有数字/路径/时间戳不同）的行做轻量 Drain 式聚类。
        // 性能护栏：kept 超过该行数时渲染结果必然超过正文预算（每行至少
        // 1 字符 + 行号前缀），process 会整体重选为通用兜底，聚类成果注定
        // 被丢弃——跳过逐行正则归一化，避免数万行 × 词典正则的无效 CPU。
        var templateFolded = 0
        if selection.kept.count <= 8_000 {
            var groups: [String: [Int]] = [:]
            for index in selection.kept.sorted() {
                guard !protect.contains(index) else { continue }
                let text = lines[index].text
                guard text.count >= 12, text.split(separator: " ").count >= 3 else { continue }
                groups[templateKey(text), default: []].append(index)
            }
            for (key, indices) in groups where indices.count >= 3 {
                let keep = Set(indices.prefix(1))
                for index in indices where !keep.contains(index) {
                    selection.kept.remove(index)
                    templateFolded += 1
                }
                if let first = keep.first {
                    selection.annotations[first, default: []].append(
                        "↳ [同模板 x\(indices.count)] 已折叠 \(indices.count - 1) 行：\(String(key.prefix(160)))")
                }
            }
        }
        if duplicates > 0 || templateFolded > 0 {
            notes.append("[折叠去重] 连续相同行 \(duplicates) 行、同模板行 \(templateFolded) 行已折叠为 xN。")
        }
    }

    static func templateKey(_ line: String) -> String {
        var s = line
        s = replacing(Patterns.templateTime, in: s, with: "<*>")
        s = replacing(Patterns.templateUUID, in: s, with: "<*>")
        s = replacing(Patterns.templateVersion, in: s, with: "<*>")
        s = replacing(Patterns.templateHex, in: s, with: "<*>")
        s = replacing(Patterns.templatePath, in: s, with: "<*>")
        s = replacing(Patterns.templateQuote, in: s, with: "<*>")
        s = replacing(Patterns.templateNumber, in: s, with: "<*>")
        s = replacing(Patterns.templateSpace, in: s, with: " ")
        return s.trimmingCharacters(in: .whitespaces)
    }

    // MARK: JSON / dataframe 摘要

    private static func summarizeJSON(_ text: String) -> [String]? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > directReturnLimit,
              let data = trimmed.data(using: .utf8),
              let object = try? JSONSerialization.jsonObject(with: data) else { return nil }
        var out = ["[JSON 摘要] 类型/规模："]
        if let array = object as? [Any] {
            out[0] += "array，元素 \(array.count) 个"
            var types = Set<String>()
            for item in array.prefix(200) { types.insert(typeName(item)) }
            out.append("元素类型：\(types.sorted().joined(separator: ", "))")
            out.append("头部样本：")
            for item in array.prefix(3) { out.append("  " + compactJSON(item)) }
            if array.count > 3 {
                out.append("尾部样本：")
                for item in array.suffix(2) { out.append("  " + compactJSON(item)) }
            }
        } else if let dict = object as? [String: Any] {
            out[0] += "object，顶层键 \(dict.count) 个"
            let schema = dict.keys.sorted().prefix(20)
                .map { "\($0):\(typeName(dict[$0]!))" }.joined(separator: ", ")
            out.append("schema：\(schema)")
            for key in dict.keys.sorted().prefix(3) {
                out.append("样本 \(key) = \(compactJSON(dict[key]!))")
            }
        } else {
            return nil
        }
        return out
    }

    private static func typeName(_ value: Any) -> String {
        if value is [Any] { return "array" }
        if value is [String: Any] { return "object" }
        if value is String { return "string" }
        if value is NSNumber { return "number" }
        if value is NSNull { return "null" }
        return "value"
    }

    private static func compactJSON(_ value: Any, limit: Int = 300) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: value,
                                                     options: [.fragmentsAllowed]),
              let text = String(data: data, encoding: .utf8) else { return "(无法序列化)" }
        return text.count > limit ? String(text.prefix(limit)) + " …" : text
    }

    private static func looksLikeDataFrame(_ lines: [String]) -> Bool {
        guard lines.count > 24 else { return false }
        let sample = Array(lines.prefix(24))
        // 必须是「列数一致的多行表格」：普通日志里偶尔出现 `|` 或 `---`
        // 分隔线不会被误判，否则中间行会被当成表格样本折叠掉。
        let counts = sample.map { $0.split(separator: "|", omittingEmptySubsequences: false).count }
        var frequency: [Int: Int] = [:]
        for count in counts where count >= 3 { frequency[count, default: 0] += 1 }
        guard let modal = frequency.values.max(), modal >= 14 else { return false }
        guard sample.contains(where: { $0.contains("---") || $0.contains("===") }) else {
            return false
        }
        return true
    }

    private static func summarizeDataFrame(_ lines: [String]) -> [String]? {
        guard lines.count > 20 else { return nil }
        let columns = lines.prefix(12).map { $0.split(separator: "|").count }.max() ?? 0
        var out = ["[表格摘要] \(lines.count) 行 × 约 \(max(2, columns)) 列；只保留表头/头尾样本行。",
                   "表头与首样本："]
        for line in lines.prefix(5) { out.append("  " + String(line.prefix(maxRenderedLineChars))) }
        out.append("尾部样本：")
        for line in lines.suffix(3) { out.append("  " + String(line.prefix(maxRenderedLineChars))) }
        out.append("… [中间 \(max(0, lines.count - 8)) 行已省略；完整表格见 log_id] …")
        return out
    }

    // MARK: 渲染

    private static func renderBody(_ lines: [IndexedLine], _ selection: Selection) -> String {
        var out: [String] = []
        let kept = selection.kept.sorted()
        // 开头省略与中间/末尾同样必须显式标注：`.effect` 成功分支只留 stdout
        // 尾部、stdout 为空时 `.log` exit0 的 head(3) 为空等场景，头部整段被
        // 省略却不打标记，会让模型误以为输出从第 1 行开始、没有丢失任何前缀。
        if let first = kept.first, first > 0 {
            out.append("… [开头省略 \(first) 行（源行号 1 至 \(lineLabel(lines[first - 1]))）；"
                + "完整内容见 log_id] …")
        }
        var previous = -1
        for index in kept {
            if previous >= 0, index - previous > 1 {
                let omitted = index - previous - 1
                out.append("… [省略 \(omitted) 行（源行号 \(lineLabel(lines[previous]))"
                    + " 之后至 \(lineLabel(lines[index])) 之前）；完整内容见 log_id] …")
            }
            let line = lines[index]
            var text = line.text
            if text.count > maxRenderedLineChars {
                text = String(text.prefix(maxRenderedLineChars))
                    + " …[本行截断 \(line.text.count - maxRenderedLineChars) 字符]"
            }
            out.append("\(lineLabel(line)): \(text)")
            if let notes = selection.annotations[index] {
                for note in notes { out.append("        \(note)") }
            }
            previous = index
        }
        if let last = kept.last, last < lines.count - 1 {
            out.append("… [末尾省略 \(lines.count - 1 - last) 行；完整内容见 log_id] …")
        }
        if kept.isEmpty {
            out.append(lines.isEmpty
                ? "（无输出行）"
                : "（无输出行进入上下文；共 \(lines.count) 行全部省略，完整内容见 log_id）")
        }
        return out.joined(separator: "\n")
    }

    private static func lineLabel(_ line: IndexedLine) -> String {
        "\(line.channel == .stdout ? "out" : "err"):\(line.number)"
    }

    private static func render(invocation: ShellInvocation, norm: NormalizedPair,
                               cls: OutputClass, genre: Genre, lines: [IndexedLine],
                               selection: Selection, body: String, notes: [String],
                               logId: String, logPath: String,
                               logStartLine: Int, logEndLine: Int,
                               direct: Bool) -> String {
        let exit = invocation.exitCode.map(String.init) ?? "nil（进程未被回收，可能被信号终止）"
        var status: [String] = []
        if invocation.cancelled {
            status.append("[状态] CANCELLED：用户取消了对话，进程被中断；"
                + "下面输出可能不完整，禁止据此判断任务完成。")
        }
        if invocation.timedOut {
            status.append("[状态] TIMEOUT：超过 \(Int(invocation.duration))s 被终止；"
                + "下面输出可能不完整，禁止据此判断任务完成。")
        }
        // 分开检测两路，避免为大输出再拼一份完整字符串。
        if hits(Patterns.killed, in: norm.stdout) || hits(Patterns.killed, in: norm.stderr) {
            status.append("[状态] KILLED / OOM：输出中出现 Killed/SIGKILL/OutOfMemory 等信号，"
                + "进程很可能被系统按内存或信号杀死，不要当成普通失败。")
        }
        if invocation.exitCode == nil {
            status.append("[状态] 未取到 exit_code：进程未能被回收，可能仍在运行或被信号终止。")
        } else if (invocation.exitCode ?? 0) != 0 {
            status.append("[状态] FAILED：exit_code=\(invocation.exitCode!)。")
        }

        let countLine = "lines: stdout \(norm.stdoutLines.count) / stderr \(norm.stderrLines.count)"
            + " / 已显示 \(selection.kept.count) / 省略 \(max(0, lines.count - selection.kept.count))"
        var header = ""
        if direct {
            // 小输出不该被 1200 字符的外壳放大几百倍：直返用紧凑外壳，
            // 但 exit_code / log_id / 状态一个都不能少。
            header += "===== 命令结果（直返，未压缩）=====\n"
            header += "tool: \(invocation.tool)    class: \(cls.rawValue)"
                + "    genre: \(genre.rawValue)    mode: direct\n"
            header += "exit_code: \(exit)    duration: "
                + String(format: "%.2f", invocation.duration) + "s    " + countLine + "\n"
            header += "log_id: \(logId)    log_file: "
                + (logPath.isEmpty ? "(不可用)" : logPath) + "\n"
            header += "command: \(oneLineCommand(invocation.command))\n"
        } else {
            header += "===== 命令结果（进入上下文前已分类处理）=====\n"
            header += "tool: \(invocation.tool)    class: \(cls.rawValue)    genre: \(genre.rawValue)"
                + "    mode: compressed\n"
            header += "exit_code: \(exit)    duration: "
                + String(format: "%.2f", invocation.duration) + "s\n"
            header += countLine + "\n"
            header += "normalize: ANSI 转义已去除；\\r 进度覆盖已折叠 \(norm.progressLines) 次；"
                + "控制字符已清除；空白已紧凑化\n"
            header += "command: \(oneLineCommand(invocation.command))\n"
        }
        header += bodyMarker

        var footer = metaMarker
        for note in status + notes { footer += "[note] \(note)\n" }
        footer += "----- 回查信息 -----\n"
        footer += "log_id: \(logId)\n"
        if logPath.isEmpty {
            footer += "log_file: 写入失败或未配置 workspace；本次全量日志不可用，"
                + "请缩小命令输出后重试。\n"
        } else {
            footer += "log_file: \(logPath)（全量输出，每次调用一段，按上面的 id 定位）\n"
        }
        if direct {
            if logStartLine > 0, !logPath.isEmpty {
                footer += "hint: 输出 ≤\(directReturnLimit) 字符，未压缩；本段在 \(logPath) "
                    + "第 \(logStartLine)–\(logEndLine) 行，需要更多上下文可用 "
                    + "shell_run(command=\"sed -n '\(logStartLine),\(logEndLine)p' \(logPath)\")。\n"
            } else {
                footer += "hint: 输出 ≤\(directReturnLimit) 字符，未压缩；"
                    + "需要原始输出可按 log_id 回查。\n"
            }
        } else {
            footer += "hint: 日志段保留了全部内容行，逐行去除了 ANSI 转义、\\r 进度中间帧与控制字符；"
                + "stdout/stderr 分段存放，段头含 exit_code/耗时/字节数，段尾含行数；"
                + "每路最多 \(ShellOutputLog.maxBytesPerStream / 1024 / 1024)MB，超限会在段头标注。\n"
            footer += "hint: 上面是「按显著性抽取/分类压缩后的片段」，不是完整输出；每处省略都有显式标记。"
                + "out:N / err:N 是「采集片段内」的行号，不等同于完整输出或日志文件的行号，"
                + "不要把 out:N 直接当 grep 行号。\n"
            if !logPath.isEmpty {
                if logStartLine > 0 {
                    let pageEnd = min(logEndLine, logStartLine + 199)
                    footer += "hint: 本段在 \(logPath) 的第 \(logStartLine)–\(logEndLine) 行。"
                        + "整段取回：shell_run(command=\"sed -n '\(logStartLine),\(logEndLine)p' \(logPath)\")；"
                        + "分页：把结束行号改小，如 sed -n '\(logStartLine),\(pageEnd)p' \(logPath)。\n"
                } else {
                    footer += "hint: 按 id 定位：shell_run(command=\"grep -n '\(logId)' \(logPath)\")，"
                        + "再用 sed -n 'A,Bp' \(logPath) 读取该段。\n"
                }
                footer += "hint: file_tools(op=\"search\", pattern=\"\(logId)\", "
                    + "path=\"\(logPath)\", context=3) 仅在该文件 ≤2MB 时可用；"
                    + "file_tools(op=\"read\") 只能读文件前 \(ToolSupport.maxReadChars) 字符，"
                    + "它的 offset 分页**无法**越过这个前缀。日志较大时一律用上面的 shell_run 命令，"
                    + "不要用 offset 去追尾部行号。\n"
            }
        }
        footer += "hint: 不要用这段片段推断「全部完成」；批量任务必须有显式完成计数。\n"
        footer += "===== /命令结果 =====\n"

        return header + body + footer
    }

    private static func oneLineCommand(_ command: String) -> String {
        let flat = command.replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ⏎ ")
        return flat.count > 300 ? String(flat.prefix(300)) + " …" : flat
    }
}
