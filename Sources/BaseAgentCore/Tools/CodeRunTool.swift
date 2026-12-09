import Foundation

// MARK: - code_run

/// `code_run`：把代码写入临时脚本后执行，捕获 stdout/stderr、退出码，
/// 超时/取消时终止进程并清理临时文件。
///
/// Python 版在内置命名空间 exec，Swift 无法复用解释器，因此统一走「临时脚本 +
/// 子进程」。支持 python / swift / bash / sh / zsh / node / ruby / perl / php。
///
/// 风险分级（`ToolRiskPolicy`）是第一道防线：sudo、管道下载执行、
/// `git push --force`、破坏性调用作用到工作区之外路径时弹人工确认。
public final class CodeRunTool: AgentTool {
    public let name = "code_run"
    public let description =
        "Execute code (multi-line). stdout/stderr captured. "
        + "Can import and pip install packages, call APIs, write files in workspace. "
        + "This is the capability core: anything not covered by a dedicated tool can "
        + "be done here. For system commands / CLI tools prefer shell_run "
        + "(or call it from here via subprocess). "
        + "Supported languages: python (default), swift, bash/sh/zsh, node, ruby, perl, php. "
        + "Killed after 30s unless overridden."
        + " Output is classified and compressed before entering context; the FULL output "
        + "(ANSI/progress/control chars normalized) is appended as an id-tagged segment "
        + "to logs/<yyyy-MM-dd>.log. To read omitted parts, use the exact retrieval commands "
        + "printed in the result hint (shell_run sed -n 'A,Bp' by line range; "
        + "file_tools only works for small logs)."
    public let destructive = true
    public let capabilities = ToolCapabilities(
        sideEffects: [.workspaceWrite, .externalWrite, .processExecution],
        idempotent: false, sharesModel: false)

    private let config: AgentConfig
    private let callbacks: AgentCallbacks?
    private let defaultTimeout: Double = 30

    public var parameters: JSONValue {
        ToolSupport.objectSchema(
            properties: [
                "code": ToolSupport.stringProperty("Source code to execute."),
                "language": ToolSupport.stringProperty(
                    "Language: python (default), swift, bash, sh, zsh, node, ruby, perl, php.",
                    enumValues: ["python", "swift", "bash", "sh", "zsh",
                                 "node", "ruby", "perl", "php"]),
                "timeout": ToolSupport.numberProperty(
                    "Timeout in seconds (default \(defaultTimeout)).",
                    minimum: ToolSupport.minTimeout, maximum: ToolSupport.maxTimeout),
            ],
            required: ["code"], additionalProperties: false)
    }

    public init(config: AgentConfig, callbacks: AgentCallbacks?, registry: ToolRegistry? = nil) {
        self.config = config
        self.callbacks = callbacks
        _ = registry
    }

    public func shouldConfirm(_ args: [String: JSONValue]) -> Bool {
        if config.alwaysConfirmCode { return true }
        let code = args["code"].map(ToolSupport.coerceString) ?? ""
        let language = (ToolSupport.optionalString(args, "language") ?? "python")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        // bash/sh/zsh 的脚本本质是 shell 命令，用 shell 侧风险表判定。
        if ["bash", "sh", "zsh", "shell"].contains(language) {
            return ToolRiskPolicy.isRiskyCommand(code, workspace: config.workspace)
        }
        return ToolRiskPolicy.isRiskyCode(code, workspace: config.workspace)
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        do {
            let code = try ToolSupport.requireString(args, "code")
            let language = (ToolSupport.optionalString(args, "language") ?? "python")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            guard let spec = languageSpec(language) else {
                return .fail(
                    "Unsupported language: \(language). Supported: "
                    + "python, swift, bash, sh, zsh, node, ruby, perl, php",
                    kind: .permanent)
            }

            let timeout = ToolSupport.clampTimeout(
                ToolSupport.optionalDouble(args, "timeout"),
                default: defaultTimeout)

            _ = config.ensureWorkspace()
            let workspace = ToolSupport.realPath(config.workspace)
            guard FileManager.default.fileExists(atPath: workspace) else {
                return .fail("workspace does not exist: \(config.workspace)", kind: .permanent)
            }

            // 临时脚本放在系统临时目录：不污染 workspace，退出时删除。
            let tempDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("base-agent-code-run", isDirectory: true)
            try FileManager.default.createDirectory(at: tempDir,
                                                    withIntermediateDirectories: true)
            let scriptURL = tempDir
                .appendingPathComponent("\(UUID().uuidString).\(spec.fileExtension)")
            defer { try? FileManager.default.removeItem(at: scriptURL) }
            try code.write(to: scriptURL, atomically: true, encoding: .utf8)

            let callbacks = self.callbacks
            let startedAt = Date()
            let log = ShellOutputLog(workspace: config.workspace,
                                     tool: "code_run", command: code, date: startedAt)
            // Python 代码通过 sitecustomize 注入「工作区外禁写 + L0/L1 记忆禁写」
            // 护栏。其他语言没有可注入的等价钩子，只依赖 shouldConfirm 的风险判定
            // 与文件工具侧的守卫（shell/MCP 属 OS 级能力，无法在此层拦截）。
            var environment: [String: String]? = nil
            var guardDirectory: URL? = nil
            if spec.prefixArguments.contains("python3") {
                let dir = tempDir.appendingPathComponent("guard-\(UUID().uuidString)")
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                try Self.pythonWriteGuard.write(to: dir.appendingPathComponent("sitecustomize.py"),
                                               atomically: true, encoding: .utf8)
                guardDirectory = dir
                var env = ToolSupport.sanitizedEnvironment()
                env["BASE_AGENT_WORKSPACE"] = workspace
                let previous = env["PYTHONPATH"] ?? ""
                env["PYTHONPATH"] = previous.isEmpty ? dir.path : dir.path + ":" + previous
                environment = env
            }
            defer {
                if let guardDirectory { try? FileManager.default.removeItem(at: guardDirectory) }
            }

            let outcome = await ToolProcessRunner.run(
                executable: spec.executable,
                arguments: spec.prefixArguments + [scriptURL.path],
                currentDirectory: workspace,
                environment: environment,
                timeout: timeout,
                logTee: log,
                shouldCancel: { callbacks?.isCancelled() ?? false })

            if let launchError = outcome.launchError {
                log.discard()
                return .fail(launchError, kind: .permanent)
            }

            let duration = Date().timeIntervalSince(startedAt)
            let rawOutput = ToolSupport.combineOutput(stdout: outcome.stdout,
                                                      stderr: outcome.stderr)
            let trimmed = rawOutput.trimmingCharacters(in: .whitespacesAndNewlines)
            let succeeded = !outcome.cancelled && !outcome.timedOut && outcome.exitCode == 0

            // 防幻觉提示（原 code_run 行为）：交给处理器的 note 段，不塞回输出正文。
            var notes: [String] = []
            if succeeded && trimmed.isEmpty {
                notes.append("脚本执行成功但没有任何输出；未产生结果或完成确认。"
                    + "批量任务必须显式打印处理数量与结果，禁止据此声称完成")
            } else if succeeded && !Self.hasCompletionCount(trimmed) {
                notes.append("输出中没有完成计数（如 DONE count=N）。"
                    + "不要仅凭 exit 0 就声称任务已完成；批量任务须打印实际处理数量。")
            }

            let invocation = ShellInvocation(
                tool: "code_run", command: code,
                stdout: outcome.stdout, stderr: outcome.stderr,
                exitCode: outcome.exitCode, duration: duration,
                timedOut: outcome.timedOut, cancelled: outcome.cancelled,
                workspace: config.workspace, notes: notes)
            let processed = ShellOutputProcessor.process(invocation, log: log)

            // error 字段只保留一行摘要（内核失败账本会取前 300 字符），
            // 结构化片段通过 contextProcessed 的 toMessage() 展示。
            // 注意：stderr 非空 ≠ 失败。pip 警告、DeprecationWarning、进度信息
            // 都写 stderr；早期版本一有 stderr 就 return success:false，会让
            // 成功脚本被计进 failStreak、触发「连续失败」恢复提示去换方案重试。
            let shortError: String
            if outcome.cancelled {
                shortError = "用户取消了对话，代码执行被中断"
            } else if outcome.timedOut {
                shortError = "Code execution timed out after \(Int(timeout))s"
            } else if let code = outcome.exitCode {
                let hint = ToolSupport.firstErrorLine(outcome.stderr)
                shortError = "Exit code \(code)" + (hint.isEmpty ? "" : ": " + hint)
            } else {
                shortError = "进程未能被回收（可能仍在运行或被信号终止）"
            }
            let failureKind: ToolErrorKind? = succeeded ? nil : {
                if outcome.cancelled { return .needsUser }
                if outcome.timedOut { return .executedUnknown }
                return outcome.exitCode == nil ? .executedUnknown : .permanent
            }()
            return ToolResult(success: succeeded, output: processed.rendered,
                              error: succeeded ? "" : shortError,
                              contextProcessed: true, errorKind: failureKind)
        } catch {
            return ToolSupport.failure(error, kind: ToolSupport.errorKind(for: error))
        }
    }

    /// 输出中是否有明确的「完成计数」凭证。若脚本打印了处理数量
    /// （`DONE count=N` / `processed N` / `wrote N` / `已完成 N 个` 等），
    /// 认为模型有据可依，无需追加防幻觉提示。
    /// ASCII 词必须按词边界匹配：`count` 不能命中 `discount`、
    /// `done` 不能命中 `abandoned`、`wrote` 不能命中 `rewrote`，
    /// 否则「没打印数量的输出」会被误认为有完成凭证、漏掉防幻觉提醒。
    private static func hasCompletionCount(_ output: String) -> Bool {
        let wordRegex = #"\b(done|count|processed|wrote|written|saved)\b"#
        guard output.range(of: wordRegex,
                           options: [.regularExpression, .caseInsensitive]) != nil
            || ["已完成", "已处理", "已写入"].contains(where: { output.contains($0) }) else {
            return false
        }
        // 必须同时出现数字，避免只有 "done" 字样却无实际数量。
        return output.unicodeScalars.contains(where: { (s: Unicode.Scalar) in
            s.value >= 48 && s.value <= 57
        })
    }

    // MARK: 语言映射

    /// sitecustomize 写护栏：拦截 builtins.open / io.open / os.open 的写模式，
    /// 阻止 Python 代码把工作区外的文件改写。允许 int fd（subprocess 管道需要）。
    /// 顶部预置资源限额（CPU / 单文件写大小）：macOS 对 RLIMIT_AS 不生效，
    /// 但 CPU 与 FSIZE 两个 rlimit 可用——死循环的 CPU 与写爆磁盘的文件
    /// 在内核超时兜底之外再多一层 OS 级闸门。
    private static let pythonWriteGuard = """
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
        resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024 * 1024,) * 2)
    except Exception:
        pass

    import builtins
    import io
    import os

    _WORKSPACE = os.path.realpath(os.environ.get("BASE_AGENT_WORKSPACE", ""))
    # L0/L1 会逐字进入 system prompt：即便位于工作区内，也不许脚本改写，
    # 否则一次提示词注入就能持久化到之后所有会话。
    _MEMORY_PROMPT_FILES = set([
        os.path.realpath(os.path.join(_WORKSPACE, "memory", "memory_management_sop.md")),
        os.path.realpath(os.path.join(_WORKSPACE, "memory", "global_mem_insight.txt")),
    ])

    def _inside(path):
        try:
            real = os.path.realpath(os.fspath(path))
        except Exception:
            return False
        if real in _MEMORY_PROMPT_FILES:
            raise PermissionError(
                "code_run write guard: refusing to rewrite system-prompt memory: %r" % (path,))
        return bool(_WORKSPACE) and (real == _WORKSPACE or real.startswith(_WORKSPACE + os.sep))

    def _write_mode(mode):
        if isinstance(mode, int):
            return bool(mode & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
        text = str(mode)
        return any(ch in text for ch in "wax+")

    _real_builtin_open = builtins.open
    _real_io_open = io.open
    _real_os_open = os.open

    def _deny(path):
        raise PermissionError(
            "code_run write guard: refusing to write outside workspace: %r" % (path,))

    def _guard_builtin_open(file, mode="r", *args, **kwargs):
        if isinstance(file, int):
            raise PermissionError("code_run write guard: int fd open is not allowed")
        if _write_mode(mode) and not _inside(file):
            _deny(file)
        return _real_builtin_open(file, mode, *args, **kwargs)

    def _guard_io_open(file, mode="r", *args, **kwargs):
        if not isinstance(file, int) and _write_mode(mode) and not _inside(file):
            _deny(file)
        return _real_io_open(file, mode, *args, **kwargs)

    def _guard_os_open(path, flags, *args, **kwargs):
        if _write_mode(flags) and not _inside(path):
            _deny(path)
        return _real_os_open(path, flags, *args, **kwargs)

    builtins.open = _guard_builtin_open
    io.open = _guard_io_open
    os.open = _guard_os_open
    """

    private struct LanguageSpec {
        let fileExtension: String
        let executable: String
        let prefixArguments: [String]
    }

    private func languageSpec(_ language: String) -> LanguageSpec? {
        switch language {
        case "python", "python3", "py":
            return LanguageSpec(fileExtension: "py",
                                executable: "/usr/bin/env",
                                prefixArguments: ["python3"])
        case "swift":
            return LanguageSpec(fileExtension: "swift",
                                executable: "/usr/bin/env",
                                prefixArguments: ["swift"])
        case "bash", "shell":
            return LanguageSpec(fileExtension: "sh",
                                executable: "/bin/bash",
                                prefixArguments: [])
        case "sh":
            return LanguageSpec(fileExtension: "sh",
                                executable: "/bin/sh",
                                prefixArguments: [])
        case "zsh":
            return LanguageSpec(fileExtension: "zsh",
                                executable: "/bin/zsh",
                                prefixArguments: [])
        case "node", "javascript", "js":
            return LanguageSpec(fileExtension: "js",
                                executable: "/usr/bin/env",
                                prefixArguments: ["node"])
        case "ruby":
            return LanguageSpec(fileExtension: "rb",
                                executable: "/usr/bin/env",
                                prefixArguments: ["ruby"])
        case "perl":
            return LanguageSpec(fileExtension: "pl",
                                executable: "/usr/bin/env",
                                prefixArguments: ["perl"])
        case "php":
            return LanguageSpec(fileExtension: "php",
                                executable: "/usr/bin/env",
                                prefixArguments: ["php"])
        default:
            return nil
        }
    }
}
