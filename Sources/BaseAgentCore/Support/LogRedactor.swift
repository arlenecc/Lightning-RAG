import Foundation

/// 工具日志 / 持久化副本的统一脱敏工具。
///
/// 只用于观测旁路（Agent 日志、ToolCallLog），绝不改写实际传给工具的实参
/// 或返回给内核的结果。策略偏保守：宁可多遮住几个看起来像凭据的数字。
public enum LogRedactor {
    public static let mask = "[REDACTED]"
    private static let pemMask = "[REDACTED_PEM]"

    private static let sensitiveTokens = [
        "token", "password", "passwd", "secret", "apikey", "accesskey",
        "authorization", "cookie", "credential", "privatekey", "sessionid",
    ]

    private static let pemPattern: NSRegularExpression = {
        // 私钥 / 证书整块替换，避免只遮一行仍泄漏剩余 PEM 内容。
        let pattern = #"-----BEGIN (?:[^-]*PRIVATE KEY|CERTIFICATE)-----[\s\S]*?-----END (?:[^-]*PRIVATE KEY|CERTIFICATE)-----"#
        return try! NSRegularExpression(pattern: pattern, options: [])
    }()

    private static let keyValuePattern: NSRegularExpression = {
        // 覆盖 "api_key": "xxx" / API_KEY=xxx / Authorization: Bearer xxx / password: xxx
        let pattern = #"(?i)\b(api[_-]?key|access[_-]?key|secret|password|passwd|token|authorization|cookie|credentials?|private[_-]?key|session[_-]?id)(\s*[:=]\s*)(["']?)([^"'\n,;}]+)(["']?)"#
        return try! NSRegularExpression(pattern: pattern, options: [])
    }()

    private static let authSchemePattern: NSRegularExpression = {
        let pattern = #"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}={0,2}"#
        return try! NSRegularExpression(pattern: pattern, options: [])
    }()

    private static let providerTokenPattern: NSRegularExpression = {
        let pattern = #"(?i)\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,})"#
        return try! NSRegularExpression(pattern: pattern, options: [])
    }()

    /// 脱敏一段将要写日志 / 写磁盘的文本。
    public static func redact(_ text: String) -> String {
        var out = text
        out = pemPattern.stringByReplacingMatches(
            in: out, range: NSRange(out.startIndex..., in: out),
            withTemplate: pemMask)
        // 先处理 Bearer/Basic：否则 KEY=VALUE 规则只遮掉 "Bearer"，留下后面的令牌。
        out = authSchemePattern.stringByReplacingMatches(
            in: out, range: NSRange(out.startIndex..., in: out),
            withTemplate: "$1 \(mask)")
        out = keyValuePattern.stringByReplacingMatches(
            in: out, range: NSRange(out.startIndex..., in: out),
            withTemplate: "$1$2$3\(mask)$5")
        out = providerTokenPattern.stringByReplacingMatches(
            in: out, range: NSRange(out.startIndex..., in: out),
            withTemplate: mask)
        return out
    }

    /// 脱敏工具实参副本（不改动原始 ToolCall.arguments）。
    public static func redact(_ arguments: [String: JSONValue]) -> [String: JSONValue] {
        arguments.mapValues { redact($0) }
    }

    /// 供 [tool] 日志使用的紧凑参数串：键名敏感时整体替换值，其余再做文本扫描。
    public static func compactDescription(_ call: ToolCall) -> String {
        let visible = redact(call.arguments).filter { !$0.key.hasPrefix("_") }
        let s = redact(JSONValue.object(visible).jsonString())
        return "\(call.name)(\(s.count > 120 ? String(s.prefix(120)) + "..." : s))"
    }

    /// 脱敏 ToolResult 的可观测副本；success / metrics / errorKind 保持不变。
    public static func redact(_ result: ToolResult) -> ToolResult {
        var copy = result
        copy.output = redact(result.output)
        copy.error = redact(result.error)
        return copy
    }

    private static func redact(_ value: JSONValue) -> JSONValue {
        switch value {
        case .object(let object):
            return .object(Dictionary(uniqueKeysWithValues: object.map { key, child in
                (key, isSensitiveKey(key) ? JSONValue.string(mask) : redact(child))
            }))
        case .array(let values):
            return .array(values.map(redact))
        case .string(let text):
            return .string(redact(text))
        default:
            return value
        }
    }

    private static func isSensitiveKey(_ key: String) -> Bool {
        let normalized = key.lowercased().filter { $0.isLetter || $0.isNumber }
        return sensitiveTokens.contains { normalized.contains($0) }
    }
}
