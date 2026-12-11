import XCTest
@testable import BaseAgentCore

/// shell_run / code_run 输出分类压缩链的定向测试。
final class ShellOutputProcessorTests: XCTestCase {
    private var root: String!

    override func setUp() {
        super.setUp()
        root = NSTemporaryDirectory() + "shell-output-\(UUID().uuidString.prefix(6))"
        try? FileManager.default.createDirectory(atPath: root, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(atPath: root)
        root = nil
        super.tearDown()
    }

    private var config: AgentConfig {
        var config = AgentConfig()
        config.workspace = root
        return config
    }

    /// 构造一次调用：同时把原始输出喂进日志 tee，模拟进程读取旁路。
    private func process(tool: String = "shell_run",
                         command: String = "echo ok",
                         stdout: String = "",
                         stderr: String = "",
                         exitCode: Int32? = 0,
                         duration: TimeInterval = 0.42,
                         timedOut: Bool = false,
                         cancelled: Bool = false,
                         notes: [String] = []) -> ShellProcessedResult {
        let log = ShellOutputLog(workspace: root, tool: tool, command: command)
        log.append(Data(stdout.utf8), channel: .stdout)
        log.append(Data(stderr.utf8), channel: .stderr)
        let invocation = ShellInvocation(
            tool: tool, command: command, stdout: stdout, stderr: stderr,
            exitCode: exitCode, duration: duration, timedOut: timedOut,
            cancelled: cancelled, workspace: root, notes: notes)
        return ShellOutputProcessor.process(invocation, log: log)
    }

    private func logText(_ result: ShellProcessedResult) throws -> String {
        let path = (root as NSString).appendingPathComponent(result.logPath)
        return try String(contentsOfFile: path, encoding: .utf8)
    }

    // MARK: 规范化

    func testNormalizeStripsANSIProgressBarAndControlChars() {
        let raw = "\u{1B}[31mERROR\u{1B}[0m downloading"
            + "\r10%\rDownloading 45%\rDownloading 100%\n"
            + "\u{1B}[32mANSI-TEXT\u{1B}[0m \u{1B}[2Kdone\u{07}\u{1B}]0;title\u{07}\n"
            + "\n\n\nlast\u{200B}\n"
        let normalized = ShellOutputProcessor.normalize(raw)
        XCTAssertFalse(normalized.text.contains("\u{1B}"), "ANSI 转义必须清除")
        XCTAssertFalse(normalized.text.contains("\u{07}"), "BEL 控制字符必须清除")
        XCTAssertFalse(normalized.text.contains("\u{200B}"), "零宽字符必须清除")
        XCTAssertTrue(normalized.text.contains("Downloading 100%"), "\\r 覆盖只留最终状态")
        XCTAssertFalse(normalized.text.contains("10%"), "中间进度帧已丢弃")
        XCTAssertTrue(normalized.text.contains("ANSI-TEXT"), "ANSI 内的文本要保留")
        XCTAssertTrue(normalized.text.contains("done"))
        XCTAssertTrue(normalized.text.contains("last"))
        XCTAssertGreaterThanOrEqual(normalized.progressLines, 3)
        XCTAssertFalse(normalized.text.contains("\n\n\n"), "连续空行已紧凑化")
    }

    func testTemplateKeyNormalizesNumbersPathsAndTimestamps() {
        let a = ShellOutputProcessor.templateKey(
            "2026-11-30 12:00:01 INFO processed /tmp/a/file_1.txt in 12ms")
        let b = ShellOutputProcessor.templateKey(
            "2026-12-01 23:59:59 INFO processed /var/b/file_99.txt in 987ms")
        XCTAssertEqual(a, b, "只有数字/路径/时间不同的行应归入同一模板")
    }

    // MARK: 直返 + 全量日志

    func testSmallOutputReturnsDirectlyWithStructuredLogSegment() throws {
        let result = process(command: "echo hi", stdout: "hello\nworld\n", stderr: "")
        XCTAssertTrue(result.rendered.contains("mode: direct"))
        XCTAssertTrue(result.rendered.contains("out:1: hello"))
        XCTAssertTrue(result.rendered.contains("out:2: world"))
        XCTAssertTrue(result.rendered.contains("exit_code: 0"))
        XCTAssertTrue(result.rendered.contains("log_id: \(result.logId)"))
        XCTAssertTrue(result.rendered.contains("hint:"))
        XCTAssertFalse(result.logPath.isEmpty)
        XCTAssertTrue(result.logPath.hasSuffix(".log"))
        XCTAssertEqual(result.omittedLines, 0)

        let text = try logText(result)
        XCTAssertTrue(text.contains("cmd-log id=\(result.logId)"))
        XCTAssertTrue(text.contains("[/cmd-log id=\(result.logId)]"))
        XCTAssertTrue(text.contains("----- stdout -----"))
        XCTAssertTrue(text.contains("hello\nworld"))
        XCTAssertTrue(text.contains("duration: 0.42s"))
        XCTAssertTrue(text.contains("exit_code: 0"))
    }

    func testDailyLogHasOneSegmentPerCallWithDistinctIds() throws {
        let first = process(command: "echo one", stdout: "ONE\n")
        let second = process(command: "echo two", stdout: "TWO\n")
        XCTAssertNotEqual(first.logId, second.logId)
        XCTAssertEqual(first.logPath, second.logPath, "同一天共用一个日志文件")
        let text = try logText(first)
        XCTAssertEqual(text.components(separatedBy: "===== [cmd-log id=").count - 1, 2)
        XCTAssertTrue(text.contains("ONE"))
        XCTAssertTrue(text.contains("TWO"))
        XCTAssertTrue(text.contains("cmd-log id=\(first.logId)"))
        XCTAssertTrue(text.contains("cmd-log id=\(second.logId)"))
    }

    // MARK: 分类

    func testClassificationByCommandAndTool() {
        XCTAssertEqual(process(command: "ls -la").classification, "DATA")
        XCTAssertEqual(process(command: "cat a.txt").classification, "DATA")
        XCTAssertEqual(process(command: "git diff HEAD").classification, "GIT_DATA")
        XCTAssertEqual(process(command: "git log --oneline").classification, "GIT_DATA")
        XCTAssertEqual(process(command: "git -C /tmp status").classification, "GIT_DATA",
                       "git -C 跳值后仍要识别出 data 子命令，否则 git 输出被当 GENERIC 激进压缩")
        XCTAssertEqual(process(command: "git -c core.editor=vim log").classification, "GIT_DATA")
        XCTAssertEqual(process(command: "pytest -q").classification, "LOG")
        XCTAssertEqual(process(command: "npm install").classification, "LOG")
        XCTAssertEqual(process(command: "mkdir -p build").classification, "EFFECT")
        XCTAssertEqual(process(command: "my-custom-cli").classification, "GENERIC")
        XCTAssertEqual(process(tool: "code_run", command: "print(1)").classification, "DATA")
    }

    func testPythonModuleCommandIsClassifiedByModule() {
        XCTAssertEqual(process(command: "python3 -m pytest -q").classification, "LOG")
        XCTAssertEqual(ShellOutputProcessor.programTokens("FOO=1 python3 -m pytest -q").first,
                       "pytest")
    }

    // MARK: 数据型禁止语义删减

    func testDataClassKeepsEveryLineWithoutFolding() {
        // 输入须落在直返线（5K）与兜底预算（8K）之间：DATA 全保留语义
        // 只在预算内成立，超过 8K 会按预算重排（另行由通用兜底测试覆盖）。
        let lines = (1...100).map {
            "file-\($0).txt  owner=u\($0)  size=\($0 * 137) bytes  mode=rw-r--r--"
        }
        let result = process(command: "ls -la /data", stdout: lines.joined(separator: "\n"))
        XCTAssertEqual(result.classification, "DATA")
        XCTAssertEqual(result.omittedLines, 0, "DATA 输出即答案，不允许省略行")
        XCTAssertTrue(result.rendered.contains("[DATA] 输出即答案"))
        XCTAssertFalse(result.rendered.contains("同模板"), "DATA 不做模板折叠")
        for index in [1, 50, 100] {
            XCTAssertTrue(result.rendered.contains("file-\(index).txt"),
                          "第 \(index) 行必须原样保留")
        }
    }

    func testLargeJSONKeepsSchemaAndSamplesInsteadOfFullBody() {
        let objects = (1...400).map {
            "{\"id\":\($0),\"name\":\"item-\($0)\",\"score\":\($0).5,\"tags\":[\"a\",\"b\"]}"
        }
        let json = "[\n" + objects.joined(separator: ",\n") + "\n]"
        let result = process(command: "cat data.json", stdout: json)
        XCTAssertTrue(result.rendered.contains("[JSON 摘要]"), "应生成 JSON 摘要")
        XCTAssertTrue(result.rendered.contains("元素 400 个"))
        XCTAssertTrue(result.rendered.contains("头部样本"))
        XCTAssertTrue(result.rendered.contains("尾部样本"))
        XCTAssertLessThan(result.rendered.count, json.count / 2, "不应把全量 JSON 灌进上下文")
    }

    // MARK: 日志型 / 退出码策略

    func testPytestOutputFoldsPassedItemsAndKeepsFailureContext() {
        var lines = ["============================= test session starts ==============================",
                     "collected 201 items"]
        for i in 1...200 {
            lines.append("tests/test_a.py::test_\(i) PASSED   [ \(i / 2)% ]")
        }
        lines.append(contentsOf: [
            "=================================== FAILURES ===================================",
            "_______________________________ test_broken ___________________________________",
            "    def test_broken():",
            ">       assert compute() == 1",
            "E   AssertionError: expected 1 got 2",
            "tests/test_b.py:42: AssertionError",
            "======================== 1 failed, 200 passed in 3.21s ========================",
        ])
        let result = process(command: "pytest -q", stdout: lines.joined(separator: "\n"),
                             exitCode: 1)
        XCTAssertEqual(result.classification, "LOG")
        XCTAssertTrue(result.rendered.contains("AssertionError: expected 1 got 2"))
        XCTAssertTrue(result.rendered.contains("FAILURES"))
        XCTAssertTrue(result.rendered.contains("1 failed, 200 passed"))
        XCTAssertTrue(result.rendered.contains("[折叠通过项") || result.rendered.contains("折叠通过项"))
        let passedHits = result.rendered.components(separatedBy: " PASSED").count - 1
        XCTAssertLessThan(passedHits, 10, "通过用例应被折叠，只留少量")
    }

    func testEffectSuccessIsOneLineAndFailureKeepsFullStderr() {
        let noisy = (1...200).map { "created directory entry \($0)" }.joined(separator: "\n")
        let success = process(command: "mkdir -p build", stdout: noisy)
        XCTAssertEqual(success.classification, "EFFECT")
        XCTAssertTrue(success.rendered.contains("✓ 操作成功"))
        XCTAssertFalse(success.rendered.contains("created directory entry 100"))

        let stderrLines = (1...40).map { "rm: cannot remove 'file-\($0)': Permission denied" }
        let failure = process(command: "rm -rf /data",
                              stdout: noisy,
                              stderr: stderrLines.joined(separator: "\n"),
                              exitCode: 1)
        XCTAssertTrue(failure.rendered.contains("[状态] FAILED"))
        XCTAssertTrue(failure.rendered.contains("Permission denied"))
        for index in [1, 20, 40] {
            XCTAssertTrue(failure.rendered.contains("file-\(index)"),
                          "stderr 第 \(index) 行必须保留")
        }
    }

    func testTimeoutAndKilledAreExplicitlyAnnounced() {
        let result = process(command: "make -j8",
                             stdout: "Compiling...\n", stderr: "Killed\n",
                             exitCode: nil, timedOut: true)
        XCTAssertTrue(result.rendered.contains("[状态] TIMEOUT"))
        XCTAssertTrue(result.rendered.contains("KILLED / OOM"))
        XCTAssertTrue(result.rendered.contains("禁止据此判断任务完成"))
        XCTAssertTrue(result.rendered.contains("未取到 exit_code"))
    }

    func testTemplateSimilarLinesAreFoldedAsXN() {
        // 必须超过 5000 字符直返阈值，才会进入分类/折叠链。
        let lines = (1...120).map {
            "Compiling src/module_\($0).cpp took \($0 * 13) ms with flags -O2 "
                + "and verbose diagnostics enabled for target arm64 release"
        }
        let result = process(command: "make -j4", stdout: lines.joined(separator: "\n"))
        XCTAssertTrue(result.rendered.contains("mode: compressed"))
        XCTAssertTrue(result.rendered.contains("同模板 x"),
                      "模板相同只有数字不同的行应折叠为 xN：\(result.rendered)")
        XCTAssertTrue(result.rendered.contains("[折叠去重]"))
    }

    // MARK: 通用兜底与预算

    func testHugeOutputSkipsPerLineRegexAndSamplesInstead() throws {
        // 超过 hugeOutputThreshold（1M 字符）时不得做逐行正则全扫：
        // 结果必须带降级标注、省略行数 > 0、日志段完整落盘可回查。
        let line = "row payload=\(String(repeating: "x", count: 40)) status=ok"
        let count = ShellOutputProcessor.hugeOutputThreshold / line.count + 2_000
        let raw = Array(repeating: line, count: count).joined(separator: "\n")
        XCTAssertGreaterThan(raw.count, ShellOutputProcessor.hugeOutputThreshold)

        let started = Date()
        let result = process(command: "custom-worker --all", stdout: raw)
        let elapsed = Date().timeIntervalSince(started)

        XCTAssertTrue(result.rendered.contains("[超大规模降级]"),
                      "超大规模输出必须走采样降级并显式标注：\(result.rendered.prefix(600))")
        XCTAssertGreaterThan(result.omittedLines, 0)
        XCTAssertFalse(result.logPath.isEmpty, "全量输出必须落盘日志供回查")
        XCTAssertTrue(try logText(result).contains("stats: stdout_lines=\(count)"),
                      "日志段必须保留全部内容行")
        XCTAssertLessThan(elapsed, 15, "采样降级路径不得出现灾难性卡顿")
    }

    func testGenericFallbackRespectsBudgetAndMarksOmissions() {
        var lines: [String] = []
        for i in 1...2_000 {
            if i % 10 == 0 {
                lines.append("ERROR: worker \(i) failed to acquire lock after 3 retries")
            } else {
                lines.append("row \(i) processed value=\(i * 7) status=ok payload=abcdefghijklmnop")
            }
        }
        let raw = lines.joined(separator: "\n")
        let result = process(command: "custom-worker --all", stdout: raw)
        XCTAssertTrue(result.rendered.contains("[通用兜底]"))
        XCTAssertTrue(result.rendered.contains("head 1000 / tail 3000 / 锚点窗口 4000"))
        XCTAssertTrue(result.rendered.contains("… [省略"), "省略必须显式标注")
        XCTAssertTrue(result.rendered.contains("out:1:"))
        XCTAssertTrue(result.rendered.contains("out:2000:"))
        XCTAssertTrue(result.rendered.contains("ERROR: worker 10 "))
        XCTAssertTrue(result.rendered.contains("ERROR: worker 2000"),
                      "尾部锚点行由 tail 预算保留")
        XCTAssertTrue(result.rendered.contains("log_id: \(result.logId)"))
        XCTAssertLessThan(result.rendered.count, ShellOutputProcessor.l0ExemptCap)
        XCTAssertGreaterThan(result.omittedLines, 1_000)
    }

    // MARK: ToolResult / 工具接线

    func testContextProcessedResultShowsStructuredOutputOnFailure() {
        let result = ToolResult(success: false, output: "STRUCTURED", error: "Exit code 1",
                                contextProcessed: true)
        XCTAssertEqual(result.toMessage(), "STRUCTURED")
        XCTAssertEqual(result.error, "Exit code 1")
        let plain = ToolResult(success: false, output: "IGNORED", error: "Exit code 1")
        XCTAssertEqual(plain.toMessage(), "ERROR: Exit code 1")
    }

    func testShellRunWritesDailyLogAndReturnsProcessedResult() async throws {
        let result = try await ShellRunTool(config: config, callbacks: nil)
            .run(["command": .string("printf 'hello-from-shell\\n'")])
        XCTAssertTrue(result.success, "失败：\(result.error)")
        XCTAssertTrue(result.contextProcessed)
        XCTAssertTrue(result.output.contains("hello-from-shell"))
        XCTAssertTrue(result.output.contains("log_id:"))
        let files = try FileManager.default.contentsOfDirectory(atPath: root + "/logs")
        XCTAssertEqual(files.count, 1)
        XCTAssertTrue(files[0].hasSuffix(".log"))
        let text = try String(contentsOfFile: root + "/logs/" + files[0], encoding: .utf8)
        XCTAssertTrue(text.contains("hello-from-shell"))
        XCTAssertTrue(text.contains("tool: shell_run"))
    }

    // MARK: 审计补强：命令分段 / 体裁判定

    func testCommandSegmentsSeeEverySubcommandAndRespectQuotes() {
        XCTAssertEqual(ShellOutputProcessor.commandPrograms("mkdir -p build && pytest -q"),
                       ["mkdir", "pytest"])
        XCTAssertEqual(ShellOutputProcessor.commandPrograms("cat 'a|b.txt' | grep -n x"),
                       ["cat", "grep"])
        XCTAssertEqual(ShellOutputProcessor.commandPrograms("echo ok; ls -la || true"),
                       ["echo", "ls", "true"])
        let lines = (1...120).map { "2026-11-30 12:00:0\($0 % 10) INFO worker \($0) ok" }
        let result = process(command: "mkdir -p build && pytest -q",
                             stdout: lines.joined(separator: "\n"))
        XCTAssertEqual(result.classification, "LOG",
                       "不能因为首段是 mkdir 就把整条命令判成 EFFECT")
    }

    func testDateFirstCSVIsNotTreatedAsLogStream() {
        let rows = (1...120).map { "2026-11-30,item-\($0),value-\($0 * 7),status=ok" }
        let result = process(command: "cat table.csv", stdout: rows.joined(separator: "\n"))
        XCTAssertEqual(result.classification, "DATA")
        XCTAssertEqual(result.omittedLines, 0, "CSV 数据行不能被当日志流裁掉")
        XCTAssertTrue(result.rendered.contains("item-60"))
        XCTAssertFalse(result.rendered.contains("[日志流] 折叠"))
    }

    func testRealLogStreamIsClassifiedAsLogAndFoldsInfoLines() {
        let lines = (1...120).map {
            "2026-11-30 12:00:0\($0 % 10) INFO worker-\($0) handled request in \($0)ms"
        }
        // 体裁兜底只作用于未知命令（自定义脚本/CLI）。
        let result = process(command: "mycli --verbose",
                             stdout: lines.joined(separator: "\n"))
        XCTAssertEqual(result.classification, "LOG")
        XCTAssertTrue(result.rendered.contains("[日志流] 折叠"),
                      "未知命令输出的真日志流要按 LOG 抽取")
    }

    func testDataCommandOutputIsNotDemotedToLogByGenre() {
        // 90 行（约 5.2K）：超过直返线进入分类链，但不超过 8K 兜底预算，
        // 保证「全保留无省略」断言可验证 DATA 的禁止语义删减语义。
        let lines = (1...90).map {
            "2026-11-30 12:00:0\($0 % 10) INFO worker-\($0) handled request in \($0)ms"
        }
        let result = process(command: "tail -n 200 app.log",
                             stdout: lines.joined(separator: "\n"))
        XCTAssertEqual(result.classification, "DATA",
                       "DATA 集合命令的输出即答案，禁止语义删减，不能因内容像日志流就被当 LOG 压缩")
        XCTAssertEqual(result.omittedLines, 0)
        XCTAssertFalse(result.rendered.contains("[日志流] 折叠"))
    }

    func testBracketInfoLineIsNotMisclassifiedAsJSON() {
        // 必须超过 5000 字符直返阈值，才会进入分类/折叠链。
        let lines = (1...160).map { "[INFO] 2026-11-30 request \($0) completed in \($0)ms" }
        let result = process(command: "mycli --verbose", stdout: lines.joined(separator: "\n"))
        XCTAssertEqual(result.classification, "LOG")
        XCTAssertFalse(result.rendered.contains("[JSON 摘要]"))
        XCTAssertTrue(result.rendered.contains("[日志流] 折叠"),
                      "带方括号的 [INFO] 行也要能被日志流体裁识别并折叠")
    }

    // MARK: 审计补强：不误伤有效输出

    func testEffectSuccessKeepsPerFileOutputInsteadOfFoldingToXN() {
        let lines = (1...160).map {
            "copied 'src/module-\($0).swift' -> 'dst/module-\($0).swift' bytes=\($0 * 111)"
        }
        let result = process(command: "cp -rv src dst", stdout: lines.joined(separator: "\n"))
        XCTAssertEqual(result.classification, "EFFECT")
        XCTAssertTrue(result.rendered.contains("✓ 操作成功（有输出）"))
        XCTAssertTrue(result.rendered.contains("module-160.swift"))
        XCTAssertTrue(result.rendered.contains("module-149.swift"))
        XCTAssertFalse(result.rendered.contains("同模板 x"),
                       "同模板但对象名不同的结果行不能被压成 xN")
        XCTAssertFalse(result.rendered.contains("module-100.swift"))
        // 只保留 stdout 尾部 12 行时，头部省略必须与中间/末尾一样有显式标记，
        // 否则模型会以为输出从第 1 行开始、没有丢失前缀（与 hint 的承诺矛盾）。
        XCTAssertTrue(result.rendered.contains("开头省略 148 行"),
                      "头部省略必须显式标注：\(result.rendered)")
    }

    func testFailedRunProtectsDistinctStderrLinesFromTemplateFolding() {
        let stderrLines = (1...80).map {
            "rm: cannot remove 'data/file-\($0).bin': Permission denied"
        }
        let stdoutLines = (1...80).map { "processed batch \($0) ok" }
        let result = process(command: "rm -rf data",
                             stdout: stdoutLines.joined(separator: "\n"),
                             stderr: stderrLines.joined(separator: "\n"), exitCode: 1)
        XCTAssertTrue(result.rendered.contains("[状态] FAILED"))
        for index in [1, 40, 80] {
            XCTAssertTrue(result.rendered.contains("file-\(index).bin"),
                          "失败时 stderr 第 \(index) 行不能被同模板折叠吃掉")
        }
    }

    func testTracebackFoldsLibraryFramesAndKeepsExceptionMessage() {
        var err = ["Traceback (most recent call last):"]
        err += (1...30).map {
            "  File \"/usr/lib/python3.11/site-packages/lib\($0).py\", line \($0), in run"
        }
        err += ["  File \"/workspace/main.py\", line 12, in <module>",
                "    raise RuntimeError('boom')",
                "RuntimeError: boom"]
        let stdout = (1...80).map { "prelude line \($0) with some filler text here" }
        let result = process(command: "python3 main.py",
                             stdout: stdout.joined(separator: "\n"),
                             stderr: err.joined(separator: "\n"), exitCode: 1)
        XCTAssertTrue(result.rendered.contains("RuntimeError: boom"))
        XCTAssertTrue(result.rendered.contains("/workspace/main.py"))
        XCTAssertTrue(result.rendered.contains("[库帧已折叠"))
        XCTAssertFalse(result.rendered.contains("site-packages/lib1.py"),
                       "库帧应被真正折叠，而不是因 File \" 命中 critical 而原样保留")
    }

    // MARK: 审计补强：内核动态预算

    func testFitToBudgetKeepsExitCodeAndLogIdAtEveryBudget() {
        let lines = (1...1_500).map {
            "row \($0) payload=\(String(repeating: "x", count: 40)) value=\($0 * 7)"
        }
        let rendered = process(command: "custom-worker --all",
                               stdout: lines.joined(separator: "\n")).rendered
        XCTAssertLessThanOrEqual(rendered.count, ShellOutputProcessor.l0ExemptCap)
        XCTAssertEqual(ShellOutputProcessor.fitToBudget(rendered, maxChars: 100_000), rendered)

        for budget in [24_000, 8_000, 2_000, 600] {
            let fitted = ShellOutputProcessor.fitToBudget(rendered, maxChars: budget)
            XCTAssertLessThanOrEqual(fitted.count, budget, "预算 \(budget) 未被遵守")
            XCTAssertTrue(fitted.contains("exit_code:"), "预算 \(budget) 丢了 exit_code")
            XCTAssertTrue(fitted.contains("log_id:"), "预算 \(budget) 丢了 log_id")
            XCTAssertTrue(fitted.contains("省略") || fitted.contains("收紧"),
                          "预算 \(budget) 缺少省略/收紧标记：\(fitted)")
        }
    }

    // MARK: 审计补强：采集层全量透传 / 日志流式落盘

    func testFullOutputReachesProcessorWithoutHeadTailTruncation() {
        let collector = BoundedOutputCollector()
        for i in 1...400 {
            // 中间放一条错误锚点：验证「采集层不丢」之后，后续显著性抽取能保住它。
            let prefix = i == 200 ? "ERROR: row" : "row"
            collector.feed("\(prefix) \(i) " + String(repeating: "a", count: 90) + "\n")
        }
        let captured = collector.value()
        XCTAssertFalse(captured.contains("中间已截断"), "采集层不再做 head/tail 截断")
        XCTAssertTrue(captured.contains("row 200"), "中间行必须完整进入后续流程")
        XCTAssertFalse(ShellOutputProcessor.captureWasTruncated(
            ShellInvocation(tool: "shell_run", command: "cat big.log",
                            stdout: captured, stderr: "", exitCode: 0, duration: 1,
                            timedOut: false, cancelled: false, workspace: root)))
        let result = process(command: "cat big.log", stdout: captured)
        XCTAssertTrue(result.rendered.contains("ERROR: row 200"),
                      "后续显著性抽取应能保住中间的错误锚点")
        XCTAssertFalse(result.rendered.contains("[采集层截断]"))
        XCTAssertTrue(result.rendered.contains("不要把 out:N 直接当 grep 行号"))
    }

    func testCollectorSafetyNetMarksTruncationExplicitly() {
        let collector = BoundedOutputCollector(limit: 100)
        collector.feed(String(repeating: "x", count: 100))
        collector.feed("tail-content-should-not-appear")
        let value = collector.value()
        XCTAssertFalse(value.contains("tail-content-should-not-appear"))
        XCTAssertTrue(value.contains("后续内容未采集"))
        XCTAssertTrue(ShellOutputProcessor.captureWasTruncated(
            ShellInvocation(tool: "shell_run", command: "yes",
                            stdout: value, stderr: "", exitCode: 0, duration: 1,
                            timedOut: false, cancelled: false, workspace: root)))
        let result = process(command: "yes", stdout: value)
        XCTAssertTrue(result.rendered.contains("[采集安全网]"))
        XCTAssertTrue(result.rendered.contains("\(ToolSupport.maxOutputChars) 字符"))
    }

    func testShellRunDeliversMiddleOfLargeOutputToProcessor() async throws {
        // 约 2.6 万字符，超过旧的 2 万采集上限；中间行的 ERROR 是显著性锚点。
        let script = """
        i=1
        while [ $i -le 400 ]; do
          if [ $i -eq 200 ]; then
            echo "ERROR: middle marker aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
          else
            echo "row $i aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
          fi
          i=$((i+1))
        done
        """
        let result = try await ShellRunTool(config: config, callbacks: nil)
            .run(["command": .string(script)])
        XCTAssertTrue(result.success, "失败：\(result.error)")
        XCTAssertTrue(result.output.contains("ERROR: middle marker"),
                      "中间的显著性行必须进入处理器（旧的采集层 head/tail 会把它丢掉）")
    }

    func testEmptyOutputStillWritesAValidLogSegment() throws {
        let result = process(command: "true", stdout: "", stderr: "")
        XCTAssertFalse(result.logPath.isEmpty)
        XCTAssertFalse(result.rendered.contains("全量日志不可用"))
        XCTAssertTrue(result.rendered.contains("（无输出行）"))
        let text = try logText(result)
        XCTAssertTrue(text.contains("cmd-log id=\(result.logId)"))
        XCTAssertTrue(text.contains("stdout_bytes: 0"))
        XCTAssertTrue(text.contains("stderr_bytes: 0"))
        XCTAssertTrue(text.contains("stats: stdout_lines=0 / stderr_lines=0"))
    }

    func testDiscardDoesNotCreateAnyLogFile() {
        let log = ShellOutputLog(workspace: root, tool: "shell_run", command: "echo x")
        log.append(Data("partial output\n".utf8), channel: .stdout)
        log.discard()
        XCTAssertFalse(FileManager.default.fileExists(atPath: root + "/logs"))
    }

    func testStreamingLogNormalizesChunksAndKeepsAllContentLines() throws {
        let log = ShellOutputLog(workspace: root, tool: "shell_run", command: "make -j4")
        log.append(Data("\u{1B}[31mCompiling 10%\rCompiling ".utf8), channel: .stdout)
        log.append(Data("100%\n".utf8), channel: .stdout)
        log.append(Data("step one\nstep two\n".utf8), channel: .stdout)
        log.append(Data("fatal error: oops\u{07}\n".utf8), channel: .stderr)
        let (id, path) = log.finalize(exitCode: 2, duration: 3.5,
                                      timedOut: false, cancelled: false)
        XCTAssertFalse(path.isEmpty)
        let text = try String(contentsOfFile: (root as NSString).appendingPathComponent(path),
                              encoding: .utf8)
        XCTAssertTrue(text.contains("cmd-log id=\(id)"))
        XCTAssertFalse(text.contains("\u{1B}"), "ANSI 已逐行清除")
        XCTAssertFalse(text.contains("\u{07}"), "BEL 已清除")
        XCTAssertTrue(text.contains("Compiling 100%"), "\\r 进度只留最终状态")
        XCTAssertFalse(text.contains("10%"))
        XCTAssertTrue(text.contains("step one\nstep two"))
        XCTAssertTrue(text.contains("fatal error: oops"))
        XCTAssertTrue(text.contains("exit_code: 2"))
        XCTAssertTrue(text.contains("status: failed(2)"))
        XCTAssertTrue(text.contains("stats: stdout_lines=3 / stderr_lines=1"))
        XCTAssertEqual(log.finalize(exitCode: 2, duration: 3.5,
                                    timedOut: false, cancelled: false).path, "",
                       "finalize 必须幂等，不能重复追加同一段")
    }

    func testLogStreamCapIsRecordedInSegmentHeader() throws {
        let log = ShellOutputLog(workspace: root, tool: "shell_run", command: "yes")
        let chunk = Data(repeating: 0x61, count: 64 * 1024)
        var written = 0
        while written < ShellOutputLog.maxBytesPerStream + chunk.count {
            log.append(chunk, channel: .stdout)
            written += chunk.count
        }
        let (_, path) = log.finalize(exitCode: 0, duration: 1,
                                     timedOut: false, cancelled: false)
        XCTAssertFalse(path.isEmpty)
        let text = try String(contentsOfFile: (root as NSString).appendingPathComponent(path),
                              encoding: .utf8)
        XCTAssertTrue(text.contains("已达 \(ShellOutputLog.maxBytesPerStream) 字节上限"))
    }

    func testExpiredDailyLogsArePurgedOnFirstWriteOfDay() throws {
        // 每天一个文件、每段最多 8MB：无保留期会无限膨胀。
        // 当天文件首次创建时应顺带清理超过保留期的旧日志，且不误删近期/无关文件。
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd"
        let dir = (root as NSString).appendingPathComponent("logs")
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)

        let oldName = formatter.string(from: Calendar.current.date(
            byAdding: .day, value: -10, to: Date())!) + ".log"
        let recentName = formatter.string(from: Calendar.current.date(
            byAdding: .day, value: -2, to: Date())!) + ".log"
        let oldPath = (dir as NSString).appendingPathComponent(oldName)
        let recentPath = (dir as NSString).appendingPathComponent(recentName)
        let unrelatedPath = (dir as NSString).appendingPathComponent("notes.txt")
        try "old segment".write(toFile: oldPath, atomically: true, encoding: .utf8)
        try "recent segment".write(toFile: recentPath, atomically: true, encoding: .utf8)
        try "unrelated".write(toFile: unrelatedPath, atomically: true, encoding: .utf8)

        let log = ShellOutputLog(workspace: root, tool: "shell_run", command: "echo hi")
        log.append(Data("hi\n".utf8), channel: .stdout)
        let (_, path) = log.finalize(exitCode: 0, duration: 0.1,
                                     timedOut: false, cancelled: false)
        XCTAssertFalse(path.isEmpty)

        XCTAssertFalse(FileManager.default.fileExists(atPath: oldPath),
                       "超过保留期的日志必须被清理")
        XCTAssertTrue(FileManager.default.fileExists(atPath: recentPath),
                      "保留期内的日志不得误删")
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelatedPath),
                      "非日志文件不得误删")
    }

    // MARK: 深度审计：失败判定 / 回查链路 / 边界注入

    func testCodeRunSuccessWithStderrIsNotReportedAsFailure() async throws {
        let result = try await CodeRunTool(config: config, callbacks: nil)
            .run(["code": .string("echo ok; echo 'warning: benign' >&2"),
                  "language": .string("sh")])
        XCTAssertTrue(result.success, "stderr 有警告不等于失败：\(result.error)")
        XCTAssertTrue(result.error.isEmpty,
                      "成功时 error 必须为空，否则 Loop 会把它计进 failStreak 触发换方案重试")
        XCTAssertTrue(result.output.contains("ok"))
        XCTAssertTrue(result.output.contains("benign"), "stderr 内容仍要进入结构化正文")
    }

    func testCompletionCountDetectionRequiresWordBoundaries() async throws {
        // "abandoned"/"discount" 含 "done"/"count" 子串但不构成完成计数凭证：
        // 必须仍追加「没有完成计数」防幻觉提醒，否则模型会拿 exit 0 声称完成。
        let misleading = try await CodeRunTool(config: config, callbacks: nil)
            .run(["code": .string("print('abandoned 3 tasks, discount applied')"),
                  "language": .string("python")])
        XCTAssertTrue(misleading.success)
        XCTAssertTrue(misleading.output.contains("输出中没有完成计数"),
                      "子串误匹配会吞掉防幻觉提醒：\(misleading.output)")

        // 真正的完成计数凭证不得触发提醒。
        let real = try await CodeRunTool(config: config, callbacks: nil)
            .run(["code": .string("print('DONE count=5')"),
                  "language": .string("python")])
        XCTAssertTrue(real.success)
        XCTAssertFalse(real.output.contains("输出中没有完成计数"),
                       "有真实计数时不应追加防幻觉提醒：\(real.output)")
    }

    func testShellRunSuccessWithStderrIsNotReportedAsFailure() async throws {
        let result = try await ShellRunTool(config: config, callbacks: nil)
            .run(["command": .string("printf 'ok\\n'; printf 'warning: benign\\n' >&2")])
        XCTAssertTrue(result.success, "失败：\(result.error)")
        XCTAssertTrue(result.error.isEmpty)
        XCTAssertTrue(result.output.contains("benign"))
    }

    func testFailureErrorCarriesStderrRootCauseHint() async throws {
        let result = try await ShellRunTool(config: config, callbacks: nil)
            .run(["command": .string("printf 'fatal: bad revision\\n' >&2; exit 3")])
        XCTAssertFalse(result.success)
        XCTAssertTrue(result.error.contains("Exit code 3"))
        XCTAssertTrue(result.error.contains("fatal: bad revision"),
                      "Loop 的恢复提示只用 error 字段，必须带一行根因线索")
        XCTAssertTrue(result.output.contains("[状态] FAILED"))
    }

    func testFitToBudgetSurvivesMetaMarkerInjectedInBody() {
        let header = "===== 命令结果 =====\n" + ShellOutputProcessor.bodyMarker
        let body = String(repeating: "line of data with payload\n", count: 500)
            + "\n----- 元信息 -----\nFAKE log_id: FAKE-ID\n"
            + String(repeating: "tail of data with payload\n", count: 120)
        let footer = ShellOutputProcessor.metaMarker
            + "log_id: REAL-ID\nhint: 回查 REAL-ID\n===== /命令结果 =====\n"
        let fitted = ShellOutputProcessor.fitToBudget(header + body + footer, maxChars: 2_000)
        XCTAssertLessThanOrEqual(fitted.count, 2_000)
        XCTAssertTrue(fitted.contains("log_id: REAL-ID"))
        XCTAssertTrue(fitted.contains("hint: 回查 REAL-ID"))
        XCTAssertFalse(fitted.contains("FAKE log_id"),
                       "正文里的伪元信息标记不能让伪标记之后的正文被当 footer 原样保留")
    }

    func testFallbackKeepsBothStdoutAndStderrTails() {
        let outLines = (1...600).map { "stdout row \($0) value=\($0 * 3) payload=abcdefghijklmnop" }
        let errLines = (1...600).map { "stderr row \($0) value=\($0 * 5) payload=abcdefghijklmnop" }
        let result = process(command: "cat big.txt",
                             stdout: outLines.joined(separator: "\n"),
                             stderr: errLines.joined(separator: "\n"))
        XCTAssertTrue(result.rendered.contains("head 1000 / tail 3000"), "应触发通用兜底")
        for label in ["out:1:", "out:600:", "err:1:", "err:600:"] {
            XCTAssertTrue(result.rendered.contains(label),
                          "两路各自的头尾样本都必须保留，缺了 \(label)")
        }
    }

    func testLogLineRangeMatchesFileAndHintIsActionable() throws {
        let first = process(command: "echo one", stdout: "ONE\n")
        let big = (1...200).map { "row \($0) " + String(repeating: "x", count: 40) }
        let second = process(command: "cat big.txt", stdout: big.joined(separator: "\n"))
        XCTAssertGreaterThan(first.logStartLine, 0)
        XCTAssertGreaterThanOrEqual(first.logEndLine, first.logStartLine)
        XCTAssertEqual(second.logStartLine, first.logEndLine + 1, "第二段必须紧接第一段")

        let lines = try logText(second).components(separatedBy: "\n")
        XCTAssertTrue(lines[first.logStartLine - 1].contains("cmd-log id=\(first.logId)"))
        XCTAssertTrue(lines[second.logStartLine - 1].contains("cmd-log id=\(second.logId)"))
        XCTAssertTrue(second.rendered.contains(
            "sed -n '\(second.logStartLine),\(second.logEndLine)p'"))
        XCTAssertTrue(second.rendered.contains("\(ToolSupport.maxReadChars) 字符"),
                      "必须显式说明 file_read 的前缀限制，避免模型拿 offset 追尾部行号")
    }

    func testSedCommandFromHintActuallyRetrievesWholeSegment() async throws {
        let lines = (1...300).map { "row \($0) " + String(repeating: "y", count: 30) }
        let result = process(command: "cat data.txt", stdout: lines.joined(separator: "\n"))
        let sed = "sed -n '\(result.logStartLine),\(result.logEndLine)p' \(result.logPath)"
        let read = try await ShellRunTool(config: config, callbacks: nil)
            .run(["command": .string(sed)])
        XCTAssertTrue(read.success, "hint 里的回查命令必须可执行：\(read.error)")
        XCTAssertTrue(read.output.contains("cmd-log id=\(result.logId)"))
        XCTAssertTrue(read.output.contains("row 300"),
                      "段尾内容要能取回；cmd=\(sed)；output=\(read.output.count) 字符")
    }

    func testVerbatimRetrievalCommandsKeepOriginalLinesEvenForLogLikeContent() {
        let lines = (1...120).map {
            "2026-11-30 12:00:0\($0 % 10) INFO record-\($0) value=\($0 * 11)"
        }
        let raw = lines.joined(separator: "\n")
        let sed = process(command: "sed -n '1,120p' app.log", stdout: raw)
        XCTAssertEqual(sed.classification, "DATA")
        XCTAssertEqual(sed.omittedLines, 0, "精确取行的输出就是答案，禁止语义删减")
        XCTAssertTrue(sed.rendered.contains("record-60"), "回查的中间行不能被体裁折叠吃掉")
        XCTAssertEqual(process(command: "awk 'NR>=1' app.log", stdout: raw).classification,
                       "DATA")
        XCTAssertEqual(process(command: "tail -n 120 app.log", stdout: raw).classification,
                       "DATA", "tail 属 DATA 集合：输出即答案，必须整份保留，不能被日志流体裁降级成 LOG")
    }

    func testVerbatimRetrievalBeatsErrorishGenreWhenReadingBackErrorDetails() {
        var lines = ["===== [cmd-log id=OLD] =====", "Traceback (most recent call last):"]
        lines += (1...120).map {
            "  File \"/workspace/mod\($0).py\", line \($0), in run"
        }
        lines.append("ValueError: bad payload at index 37")
        let raw = lines.joined(separator: "\n")
        let result = process(command: "sed -n '1,200p' logs/2026-11-30.log", stdout: raw)
        XCTAssertEqual(result.classification, "DATA",
                       "回查错误段时不能因 Traceback 体裁被切到 LOG 激进压缩")
        XCTAssertEqual(result.omittedLines, 0)
        XCTAssertTrue(result.rendered.contains("ValueError: bad payload"))
        XCTAssertTrue(result.rendered.contains("mod30.py"))
        // 真实测试输出经管道截取仍应按 LOG 压缩，不能被 verbatim 覆盖。
        let piped = process(command: "pytest -q | sed -n '1,200p'", stdout: raw)
        XCTAssertEqual(piped.classification, "LOG")
    }

    func testDirectResultStillCarriesPreciseLogCoordinates() {
        let result = process(command: "echo hi", stdout: "hello\n")
        XCTAssertTrue(result.rendered.contains("mode: direct"))
        XCTAssertTrue(result.rendered.contains(
            "sed -n '\(result.logStartLine),\(result.logEndLine)p'"),
                      "小输出也该给出精确回查坐标，避免模型再去猜行号")
    }
}
