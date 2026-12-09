import Foundation

/// 工具执行策略：在既有 shouldConfirm 之外提供可配置的硬策略层。
///
/// 三种策略（只读模式 / deny-list / 灾难性命令硬拦截）均默认关闭：
/// `evaluate` 在默认配置下恒返回 `.followDefault`，完全保持旧行为。
/// 硬拦截需显式设置 `tool_hard_deny_enabled=true` 后才生效。
public enum ToolPolicyDecision: Sendable {
    case followDefault
    case allow
    case deny(String)
}

public enum ToolPolicy {
    /// 灾难性且无正当用途的命令：命中直接拒绝（而不是「确认后放行」）。
    /// 只对「删除根目录本身」这类目标做边界匹配，避免误伤
    /// `rm -rf /tmp/build`、`rm -rf /Users/me/.cache` 等常见清理命令。
    private static func catastrophicPattern(in command: String) -> String? {
        let c = command.lowercased()
        // 逐处检查：只看首个匹配会让 `rm -rf /tmp/build && rm -rf /` 绕过。
        var search = c.startIndex..<c.endIndex
        while let range = c.range(of: "rm -rf /", range: search) {
            let rest = c[range.upperBound...]
            let first = rest.first
            // "/" 后紧跟空白/结束/通配符/命令分隔符才是对根目录操作；
            // 接字母说明是 /tmp、/Users 等普通子目录；`/..` 等价于删根。
            let boundary = rest.isEmpty
                || first?.isWhitespace == true
                || (first.map { ["*", ";", "&", "|", ")", "}"].contains(String($0)) } ?? false)
                || rest.hasPrefix("..")
            if boundary { return "rm -rf /" }
            search = range.upperBound..<c.endIndex
        }
        // 其它灾难性模式必须出现在命令位置，不能用裸子串命中引文/说明文本
        // （例如 `echo 'mkfs. 是格式化工具'` 不应被拒绝）。
        for pattern in ["mkfs.", "dd if=/dev/zero of=/dev/", ":(){ :|:& };:",
                        "sudo shutdown", "diskutil eraseDisk"] {
            guard let range = c.range(of: pattern) else { continue }
            let prefix = c[c.startIndex..<range.lowerBound]
            if prefix.isEmpty || prefix.last?.isWhitespace == true
                || (prefix.last.map { ["|", ";", "&", "(", "`"].contains(String($0)) } ?? false) {
                return pattern
            }
        }
        return nil
    }

    private static let writeToolNames: Set<String> = [
        "shell_run", "code_run", "update_plan", "schedule_task",
        "start_long_term_update", "update_working_checkpoint",
    ]

    /// 旧签名保留：没有工具实例时仍按硬编码名单兜底。
    public static func evaluate(name: String, args: [String: JSONValue],
                                config: AgentConfig) -> ToolPolicyDecision {
        evaluate(name: name, capabilities: nil, args: args, config: config)
    }

    /// 主循环/子代理统一入口：优先信任工具声明的运行时能力，硬编码名单继续兜底，
    /// 确保阶段一对 file_tools(op=patch) 的修复不会被能力声明遗漏而回退。
    public static func evaluate(tool: AgentTool, args: [String: JSONValue],
                                config: AgentConfig) -> ToolPolicyDecision {
        evaluate(name: tool.name, capabilities: tool.capabilities(for: args),
                 args: args, config: config)
    }

    private static func evaluate(name: String,
                                 capabilities: ToolCapabilities?,
                                 args: [String: JSONValue],
                                 config: AgentConfig) -> ToolPolicyDecision {
        let denied = Set(config.toolDenyList
            .split(separator: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty })
        if denied.contains(name) {
            return .deny("工具 \(name) 已被策略禁用（tool_deny_list）")
        }
        if config.toolReadOnlyMode, let capabilities, !capabilities.sideEffects.isEmpty {
            return .deny("只读模式：工具 \(name) 声明了副作用，已被拒绝")
        }
        if config.toolReadOnlyMode, writeToolNames.contains(name) {
            return .deny("只读模式：工具 \(name) 具有写副作用，已被拒绝")
        }
        // file_tools 的写操作按 op 判定；能力声明优先，但名单兜底不可删。
        if config.toolReadOnlyMode, name == "file_tools",
           let op = args["op"]?.stringValue,
           ["write", "modify", "patch", "delete", "move", "copy"].contains(op) {
            return .deny("只读模式：file_tools(op=\(op)) 已被拒绝")
        }
        if config.toolHardDenyEnabled, name == "shell_run" || name == "code_run" {
            let command = args["command"]?.stringValue ?? args["code"]?.stringValue ?? ""
            if let hit = catastrophicPattern(in: command) {
                return .deny("危险命令被硬拦截：\(hit)")
            }
        }
        return .followDefault
    }
}
