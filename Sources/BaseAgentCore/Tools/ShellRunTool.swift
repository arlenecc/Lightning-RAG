import Foundation

// MARK: - shell_run

/// `shell_run`：以 workspace 为 cwd 执行 shell 命令，捕获 stdout/stderr、
/// 退出码，并支持超时与 UI「终止对话」取消。
///
/// 确认策略对齐 Python `tools/risk.py`：默认直接执行；sudo / 系统与电源控制 /
/// 进程杀伤 / 磁盘操作 / 管道下载执行 / `git push --force` / 写工作区之外
/// 路径才弹人工确认。`config.alwaysConfirmCode = true` 可恢复逐次确认。
public final class ShellRunTool: AgentTool {
    public let name = "shell_run"
    public let description =
        "Run a shell command in the workspace, return stdout+stderr. "
        + "For CLI tools, git, pip, build scripts, etc. "
        + "This is code_run's system-side extension: use it whenever a task needs "
        + "OS-level commands rather than Python logic."
        + " Output is classified and compressed before entering context: DATA answers are kept "
        + "verbatim, build/test logs keep errors+summaries, success-only operations fold to one line. "
        + "The FULL output (ANSI/progress/control chars normalized) is appended "
        + "as an id-tagged segment to logs/<yyyy-MM-dd>.log. "
        + "To read omitted parts, use the exact retrieval commands printed in the result "
        + "hint (shell_run sed -n 'A,Bp' by line range; file_tools only works for small logs)."
    public let destructive = true
    public let capabilities = ToolCapabilities(
        sideEffects: [.workspaceWrite, .externalWrite, .processExecution],
        idempotent: false, sharesModel: false)

    private let config: AgentConfig
    private let callbacks: AgentCallbacks?
    private let defaultTimeout: Double = 120

    public var parameters: JSONValue {
        ToolSupport.objectSchema(
            properties: [
                "command": ToolSupport.stringProperty(
                    "Shell command to execute (may include pipes, redirects, etc.)."),
                "timeout": ToolSupport.numberProperty(
                    "Timeout in seconds (default \(defaultTimeout)).",
                    minimum: ToolSupport.minTimeout, maximum: ToolSupport.maxTimeout),
                "workdir": ToolSupport.stringProperty(
                    "Optional working directory inside the workspace (default: workspace root)."),
                "shell": ToolSupport.stringProperty(
                    "Interpreter: \"sh\" (default, POSIX) or \"bash\" (enables [[ ]], arrays)."),
                "env": ToolSupport.objectProperty(
                    "Extra environment variables for this command, e.g. {\"FOO\": \"1\"}."),
            ],
            required: ["command"], additionalProperties: false)
    }

    public init(config: AgentConfig, callbacks: AgentCallbacks?, registry: ToolRegistry? = nil) {
        self.config = config
        self.callbacks = callbacks
        _ = registry
    }

    public func shouldConfirm(_ args: [String: JSONValue]) -> Bool {
        if config.alwaysConfirmCode { return true }
        let command = args["command"].map(ToolSupport.coerceString) ?? ""
        return ToolRiskPolicy.isRiskyCommand(command, workspace: config.workspace)
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        do {
            let command = try ToolSupport.requireString(args, "command")
            let timeout = ToolSupport.clampTimeout(
                ToolSupport.optionalDouble(args, "timeout"),
                default: defaultTimeout)

            let workspace = ToolSupport.realPath(config.workspace)
            let workdirArg = ToolSupport.optionalString(args, "workdir") ?? ""
            let workdir: String
            if workdirArg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                workdir = workspace
            } else {
                workdir = try ToolSupport.resolveWorkspacePath(workdirArg,
                                                              workspace: config.workspace)
            }

            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: workdir, isDirectory: &isDirectory),
                  isDirectory.boolValue else {
                return .fail("workdir does not exist: \(workdirArg)", kind: .permanent)
            }

            // 解释器选择：默认 POSIX sh（保持历史行为兼容）；模型显式要 bash
            // 语法（[[ ]]、关联数组）时给 bash，避免「bash 语法在 sh 下静默失败」。
            let shellName = ToolSupport.optionalString(args, "shell") ?? "sh"
            let executable: String
            switch shellName.lowercased() {
            case "bash", "/bin/bash": executable = "/bin/bash"
            case "sh", "/bin/sh", "": executable = "/bin/sh"
            default:
                return .fail("Unsupported shell \"\(shellName)\"（仅支持 sh / bash）",
                             kind: .permanent)
            }

            // 附加环境变量：合并到 ToolProcessRunner 的净化环境之上。
            // 值一律按字符串处理（对齐 JSON 语义），非法条目直接拒绝。
            var extraEnv: [String: String] = [:]
            if case .object(let dict)? = args["env"] {
                for (key, value) in dict {
                    let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !trimmed.isEmpty, trimmed.allSatisfy({
                        $0.isLetter || $0.isNumber || $0 == "_"
                    }), !trimmed.first!.isNumber else {
                        return .fail("Invalid env key: \(key)（仅允许字母/数字/下划线，且不以数字开头）",
                                     kind: .permanent)
                    }
                    extraEnv[trimmed] = ToolSupport.coerceString(value)
                }
            }

            let callbacks = self.callbacks
            let startedAt = Date()
            let log = ShellOutputLog(workspace: config.workspace,
                                     tool: "shell_run", command: command, date: startedAt)
            // 可选 OS 级沙箱：默认关闭。开启且系统提供 sandbox-exec 时，
            // 以「工作区可写 + 系统只读 + 网络放行」的 profile 执行，
            // 降低误删工作区外文件的风险；sandbox-exec 不可用则回退直连执行。
            var runExecutable = executable
            var runArguments = ["-c", command]
            if config.shellSandboxEnabled,
               FileManager.default.isExecutableFile(atPath: "/usr/bin/sandbox-exec") {
                runExecutable = "/usr/bin/sandbox-exec"
                runArguments = ["-p", Self.sandboxProfile(workspace: workspace),
                                executable, "-c", command]
            }
            let outcome = await ToolProcessRunner.run(
                executable: runExecutable,
                arguments: runArguments,
                currentDirectory: workdir,
                // 合并到净化环境之上：不能用裸 extraEnv 替换（会丢 PATH/UTF-8 设置）。
                environment: extraEnv.isEmpty
                    ? nil
                    : ToolSupport.sanitizedEnvironment(overrides: extraEnv),
                timeout: timeout,
                logTee: log,
                shouldCancel: { callbacks?.isCancelled() ?? false })

            if let launchError = outcome.launchError {
                log.discard()
                return .fail(launchError, kind: .permanent)
            }

            let duration = Date().timeIntervalSince(startedAt)
            let invocation = ShellInvocation(
                tool: "shell_run", command: command,
                stdout: outcome.stdout, stderr: outcome.stderr,
                exitCode: outcome.exitCode, duration: duration,
                timedOut: outcome.timedOut, cancelled: outcome.cancelled,
                workspace: config.workspace)
            let processed = ShellOutputProcessor.process(invocation, log: log)

            // 失败时 toMessage() 会展示结构化 output（contextProcessed），
            // error 只放一行短摘要供内核失败账本/恢复提示使用；成功时 error 必须为空，
            // 否则 stderr 里的普通警告会被误当成失败原因（与 code_run 保持一致）。
            let shortError: String
            if outcome.cancelled {
                shortError = "用户取消了对话，命令被中断"
            } else if outcome.timedOut {
                shortError = "Command timed out after \(Int(timeout))s: "
                    + String(command.prefix(200))
            } else if let code = outcome.exitCode {
                let hint = ToolSupport.firstErrorLine(outcome.stderr)
                shortError = "Exit code \(code)" + (hint.isEmpty ? "" : ": " + hint)
            } else {
                shortError = "进程未能被回收（可能仍在运行或被信号终止）"
            }
            let succeeded = !outcome.cancelled && !outcome.timedOut && outcome.exitCode == 0
            let failureKind: ToolErrorKind? = succeeded ? nil : {
                if outcome.cancelled { return .needsUser }
                if outcome.timedOut { return .executedUnknown }
                // 没有回收到退出码时进程可能仍持有副作用，禁止按可重试处理。
                return outcome.exitCode == nil ? .executedUnknown : .permanent
            }()
            return ToolResult(
                success: succeeded,
                output: processed.rendered,
                error: succeeded ? "" : shortError,
                contextProcessed: true,
                errorKind: failureKind)
        } catch {
            return ToolSupport.failure(error, kind: ToolSupport.errorKind(for: error))
        }
    }

    /// sandbox-exec 的 SBPL 配置：默认放行（保持命令可用性），只收紧文件写入——
    /// 仅允许工作区、临时目录与常见设备节点写入。网络/进程/读取均沿用默认允许，
    /// 避免 profile 过严导致正常命令莫名失败。
    static func sandboxProfile(workspace: String) -> String {
        func escape(_ path: String) -> String {
            var out = ""
            out.reserveCapacity(path.count)
            for scalar in path.unicodeScalars {
                switch scalar {
                case "\\": out += "\\\\"
                case "\"": out += "\\\""
                case "\n": out += "\\n"
                case "\r": out += "\\r"
                case "\t": out += "\\t"
                default:
                    // SBPL 字符串里裸控制字符会破坏 profile；用十六进制转义保留原路径语义。
                    if scalar.value < 0x20 || scalar.value == 0x7f {
                        out += String(format: "\\x%02x", scalar.value)
                    } else {
                        out.unicodeScalars.append(scalar)
                    }
                }
            }
            return out
        }
        let ws = escape(workspace)
        return """
        (version 1)
        (allow default)
        (deny file-write*)
        (allow file-write* (subpath "/tmp") (subpath "/private/tmp") (subpath "/var/folders") (subpath "\(ws)") (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr") (literal "/dev/tty"))
        """
    }
}
