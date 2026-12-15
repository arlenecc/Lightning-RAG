import Foundation

/// 被内核截断的工具结果落盘 + 回读句柄。
///
/// shell / code 结果自带 `log_id` / `log_file` 可回查；其它工具（web_scan、
/// web_search、rag_tools、file_tools、MCP…）被 L0 硬上限或 L1 预算裁剪后，
/// 模型只剩一段残缺正文：既拿不到被裁掉的部分，也无法「原样重调」
/// （`successSigs` 会直接拦截完全相同的调用），只能放弃或凭印象编造。
///
/// 这里把**完整原文**写到 `<workspace>/.agent/spill/`，并给出一条内核尾注
/// （`ToolResultRecord.kernelNote`）：渲染时落在数据边界之外，属于我方协议，
/// 模型可以照做 —— 用 `file_tools(op="read", path=…, offset=…, limit=…)`
/// 按行回读被省略的部分。
///
/// 全程 best-effort：未达阈值、落盘失败（无权限 / 磁盘满 / workspace 未配置）
/// 一律返回 nil，主循环行为与改动前完全一致。
public enum ToolOutputSpill {

    /// 相对 workspace 的落盘目录（`file_tools` 可直接按相对路径回读）。
    public static let directoryName = ".agent/spill"
    /// 被裁掉的内容不足该字符数时不落盘：几十字符的差异不值得一次写盘，
    /// 也避免给每条普通结果都挂一个句柄。
    public static let minSpillChars = 500
    /// 单个落盘文件上限（字符）。超出只落盘前段并在文件尾部注明。
    public static let maxSpillChars = 400_000
    /// 落盘文件保留天数 / 文件数上限（每次写入时顺带清理，防止无限增长）。
    static let retentionDays = 7
    static let maxFiles = 200

    /// 裁剪确实发生时调用：原文落盘并返回内核尾注；未达阈值或落盘失败返回 nil。
    ///
    /// 尾注附带省略段的头部预览（约 400 字符）：大纲/清单类结果的关键结构
    /// 往往就在省略段开头，预览常能让模型直接作答、省掉一次 spill 回读——
    /// 实测（2026-12-15 日志）模型为看全大纲用 file_tools/shell_run/code_run
    /// 反复绕圈读 spill 文件浪费约 10 轮。
    public static func noteIfTruncated(name: String, raw: String, trimmed: String,
                                       workspace: String) -> String? {
        guard raw.count - trimmed.count >= minSpillChars else { return nil }
        guard let relative = spill(name: name, content: raw, workspace: workspace) else {
            return nil
        }
        return note(relativePath: relative, originalChars: raw.count,
                    omittedPreview: omittedPreview(raw: raw, trimmed: trimmed))
    }

    /// 省略段的头部预览：trimmed 是 head+tail 结构，与 raw 的最长公共前缀
    /// 即 head 长度，从那里取预览。找不到公共前缀（整段被裁）时取 raw 中部。
    /// 上限 400 字符，单行化避免尾注被撑成多行。
    static func omittedPreview(raw: String, trimmed: String, maxChars: Int = 400) -> String {
        var headLen = 0
        for (ri, ti) in zip(raw.indices, trimmed.indices) {
            if raw[ri] != trimmed[ti] { break }
            headLen += 1
        }
        let clamped = min(headLen, max(0, raw.count - 1))
        let start = raw.index(raw.startIndex, offsetBy: clamped)
        let preview = String(raw[start...].prefix(maxChars))
        return Session.singleLine(preview, maxChars: maxChars)
    }

    /// 内核尾注：渲染在数据边界之外（见 `ToolDataBoundary.wrap` 的 `note`）。
    public static func note(relativePath: String, originalChars: Int,
                            omittedPreview: String = "") -> String {
        let preview = omittedPreview.isEmpty
            ? ""
            : "省略段开头预览：\(omittedPreview)\n"
        return "[kernel] 上一条工具结果被内核截断（完整原文 \(originalChars) 字符已落盘）。\n"
            + preview
            + "通常先基于截断正文与预览直接作答即可；确需被省略的其余部分时，用 "
            + "file_tools(op=\"read\", path=\"\(relativePath)\", offset=起始行, limit=行数) "
            + "一次按需回读，不要用 shell/code 绕路、也不要原样重发同一次调用。"
    }

    /// 落盘并返回相对 workspace 的路径；失败返回 nil。
    @discardableResult
    public static func spill(name: String, content: String, workspace: String) -> String? {
        guard !workspace.isEmpty, !content.isEmpty else { return nil }
        let fm = FileManager.default
        let dir = (workspace as NSString).appendingPathComponent(directoryName)
        do {
            try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
            prune(directory: dir)
            let file = "\(stamp())-\(sanitize(name))-\(UUID().uuidString.prefix(6)).txt"
            let full = (dir as NSString).appendingPathComponent(file)
            let text = content.count > maxSpillChars
                ? String(content.prefix(maxSpillChars))
                    + "\n…[原文超过 \(maxSpillChars) 字符，仅落盘前段]"
                : content
            try Data(text.utf8).write(to: URL(fileURLWithPath: full), options: .atomic)
            return "\(directoryName)/\(file)"
        } catch {
            // 观测/回读能力丢失不影响主循环：静默退回「无句柄」的既有行为。
            return nil
        }
    }

    /// 只保留最近 `retentionDays` 天、且不超过 `maxFiles` 个文件（best-effort）。
    private static func prune(directory: String) {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: URL(fileURLWithPath: directory),
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]) else { return }
        let cutoff = Date().addingTimeInterval(-Double(retentionDays) * 86_400)
        var kept: [(url: URL, date: Date)] = []
        for url in entries where url.pathExtension == "txt" {
            let date = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?
                .contentModificationDate ?? .distantPast
            if date < cutoff {
                try? fm.removeItem(at: url)
            } else {
                kept.append((url, date))
            }
        }
        guard kept.count > maxFiles else { return }
        let excess = kept.count - maxFiles
        for item in kept.sorted(by: { $0.date < $1.date }).prefix(excess) {
            try? fm.removeItem(at: item.url)
        }
    }

    /// 文件名安全化：只留字母数字与 `-_`，避免工具名带路径分隔符。
    private static func sanitize(_ name: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_"))
        let cleaned = String(name.unicodeScalars.filter { allowed.contains($0) })
        return cleaned.isEmpty ? "tool" : String(cleaned.prefix(24))
    }

    private static func stamp() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: Date())
    }
}
