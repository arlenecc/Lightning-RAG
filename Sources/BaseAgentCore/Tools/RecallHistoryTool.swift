import Foundation

/// 历史回溯：检索 `<workspace>/memory/raw_session/` 下的会话归档。
///
/// 上下文折叠（CONSOLIDATE / >90% 收缩）会从内存里摘掉旧轮，但每轮完整轨迹
/// 已在 `RawSessionStore` 落盘。本工具让模型在需要细节时主动回查被折叠的历史，
/// 把「摘要后不可回溯」变成「摘要 + 原文可检索」。
///
/// 只读、无副作用：适合并行执行与子代理调用。
public final class RecallHistoryTool: AgentTool {
    public let name = "recall_history"
    public var description: String {
        "Search archived conversation transcripts from the last N days. "
        + "Use this when the current context was folded/compacted and you need "
        + "an earlier detail (exact wording, file path, command, tool output). "
        + "Returns matching snippets with date and speaker labels."
    }

    private let config: AgentConfig

    public init(config: AgentConfig) {
        self.config = config
    }

    public var parameters: JSONValue {
        .object([
            "type": .string("object"),
            "properties": .object([
                "query": .object([
                    "type": .string("string"),
                    "description": .string("要回溯的关键词（用用户原话中的词，大小写不敏感）"),
                ]),
                "days": .object([
                    "type": .string("integer"),
                    "description": .string("回溯最近多少天的归档（1-30，默认 7）"),
                ]),
                "limit": .object([
                    "type": .string("integer"),
                    "description": .string("最多返回多少条匹配（1-20，默认 5）"),
                ]),
            ]),
            "required": .array([.string("query")]),
        ])
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        let query = (args["query"]?.stringValue ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else {
            return .fail("recall_history 需要 query 参数", kind: .permanent)
        }
        let days = min(30, max(1, args["days"]?.intValue ?? 7))
        let limit = min(20, max(1, args["limit"]?.intValue ?? 5))
        let directory = MemoryDirectory(workspace: config.workspace)

        let fm = FileManager.default
        guard let names = try? fm.contentsOfDirectory(atPath: directory.rawSessionDir) else {
            return .ok("（无历史归档：\(days) 天内没有可回溯的会话）")
        }
        let pattern = #"^\d{4}-\d{2}-\d{2}\.txt$"#
        let dayFiles = names
            .filter { $0.range(of: pattern, options: .regularExpression) != nil }
            .sorted()
            .suffix(days)
            .reversed()
        guard !dayFiles.isEmpty else {
            return .ok("（无历史归档：\(days) 天内没有可回溯的会话）")
        }

        let needle = query.lowercased()
        var snippets: [String] = []
        for name in dayFiles {
            guard snippets.count < limit else { break }
            let path = (directory.rawSessionDir as NSString)
                .appendingPathComponent(name)
            // 单文件读取上限，防止异常大归档造成内存峰值。
            guard let attrs = try? fm.attributesOfItem(atPath: path),
                  let size = attrs[.size] as? Int, size <= 16 * 1024 * 1024,
                  let text = try? String(contentsOfFile: path, encoding: .utf8) else {
                continue
            }
            for session in Self.splitSessions(text) {
                guard snippets.count < limit else { break }
                let readable = Self.readableBody(session)
                guard let hit = readable.lowercased().range(of: needle) else { continue }
                let start = readable.index(hit.lowerBound, offsetBy: -120,
                                           limitedBy: readable.startIndex)
                    ?? readable.startIndex
                let end = readable.index(hit.upperBound, offsetBy: 160,
                                         limitedBy: readable.endIndex)
                    ?? readable.endIndex
                var snippet = String(readable[start..<end])
                    .replacingOccurrences(of: "\n", with: " ")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if snippet.count > 360 { snippet = String(snippet.prefix(360)) + "…" }
                let day = name.replacingOccurrences(of: ".txt", with: "")
                snippets.append("[\(day)] \(snippet)")
            }
        }
        guard !snippets.isEmpty else {
            return .ok("（近 \(days) 天归档中没有命中「\(query)」的内容）")
        }
        return .ok(snippets.joined(separator: "\n"))
    }

    /// 按 SESSION-BEGIN 切块（含边界行）。
    private static func splitSessions(_ text: String) -> [String] {
        var blocks: [String] = []
        var current = ""
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.hasPrefix("@@SESSION-BEGIN"), !current.isEmpty {
                blocks.append(current)
                current = ""
            }
            current += line + "\n"
        }
        if !current.isEmpty { blocks.append(current) }
        return blocks
    }

    /// 把归档协议转成可读正文（保留角色/工具标签，剥离内部标记）。
    private static func readableBody(_ session: String) -> String {
        var out = ""
        for rawLine in session.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(rawLine)
            if line.hasPrefix("@@SESSION-BEGIN") { continue }
            if line.hasPrefix("@@SESSION-END") { continue }
            if line.hasPrefix("@@SYSTEM") { continue }
            if line.hasPrefix("@@TRACE") { continue }
            if line.hasPrefix("@@TURN-PROMPT") { out += "\n[上下文] "; continue }
            if line.hasPrefix("@@USER") { out += "\n[用户] "; continue }
            if line.hasPrefix("@@AGENT") { out += "\n[助手] "; continue }
            if line.hasPrefix("@@ASSISTANT-RESPONSE") { out += "\n[助手] "; continue }
            if line.hasPrefix("@@TOOL") {
                out += "\n[工具\(line.replacingOccurrences(of: "@@TOOL", with: ""))] "
                continue
            }
            if line.hasPrefix("@@LITERAL ") {
                out += String(line.dropFirst("@@LITERAL ".count)) + "\n"
                continue
            }
            out += line + "\n"
        }
        return out
    }
}
