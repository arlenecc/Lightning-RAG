import Foundation

// MARK: - 工具分发

/// 把内核的 ToolCall 列表变成 ToolResult 列表（顺序一致）。
///
/// 确认、取消、并发这些「如何执行」的细节属于能力层，不放进内核。
public final class AgentToolDispatcher: @unchecked Sendable {
    private weak var agent: Agent?
    private var schemaCache: [JSONValue]?
    private let lock = NSLock()

    private let maxParallel = 8
    /// 请求级只读结果缓存：同一次用户请求内相同（工具+规范化参数）只真实执行一次。
    /// 由 Agent 在每个新请求开始时调用 `beginRequest()` 清空。
    private var readCache: [String: ToolResult] = [:]
    private let cacheLock = NSLock()
    /// 本请求的工具执行截止时间（nil = 不限）。由 beginRequest 设置。
    private var requestDeadline: Date?
    /// 单次工具调用的独立超时（秒）；0 = 不设（保持既有行为）。
    private var perCallTimeout: TimeInterval = 0
    /// 本请求的额外取消源（如 RequestLedger wall-clock / 决策门降级）。
    /// 与截止时间一起构成 ToolExecutionBudget 的 shouldCancel。
    private var requestShouldCancel: (@Sendable () -> Bool)?
    /// 只读结果缓存条目上限（防御性；请求内通常远低于此）。
    private let maxCacheEntries = 200

    /// 只读、无副作用、可并发/可缓存/可自动重试的调用。
    /// 组合工具需按 `op` 判定：`rag_tools(op=ingest)` 会写索引、
    /// `long_memory(op=graph)` 会写图谱、`file_tools(op=write)` 会落盘，绝不能并行。
    private func isReadOnly(_ call: ToolCall) -> Bool {
        let op = call.arguments["op"]?.stringValue ?? ""
        switch call.name {
        case "web_scan", "web_search", "recall_history":
            return true
        case "file_tools":
            return ["read", "list", "search"].contains(op)
        case "rag_tools":
            return ["search", "outline", "status"].contains(op)
        case "skill_tools":
            return ["search", "list"].contains(op)
        case "long_memory":
            return ["search", "read", "list"].contains(op)
        default:
            return false
        }
    }

    public init(agent: Agent) { self.agent = agent }

    public func schemas() -> [JSONValue] {
        lock.lock(); defer { lock.unlock() }
        if let schemaCache { return schemaCache }
        let value = agent?.tools.schemas() ?? []
        schemaCache = value
        return value
    }

    public func invalidateSchemas() {
        lock.lock(); schemaCache = nil; lock.unlock()
    }

    public func dispatch(_ calls: [ToolCall]) async -> [ToolResult] {
        guard let agent else {
            return calls.map { _ in .fail("agent 已释放") }
        }
        var results = [Int: ToolResult]()
        /// 每条调用的真实耗时（毫秒）：未执行（缓存命中/幂等复用/被拦）为 0。
        var durations = [Int: Int]()
        var parallelJobs: [(Int, ToolCall)] = []
        // 本请求的统一执行预算（截止时间 + 取消源 + 操作标签）。
        let budget = currentBudget(operation: "tools.dispatch", agent: agent)
        // 批内幂等：同一批里完全相同的调用只真实执行一次，其余复用结果。
        // 之前两条同参调用会各跑一遍（写文件/发请求等副作用重复发生）。
        var batchSignatures: [String: Int] = [:]
        var duplicates: [Int: Int] = [:]

        for (index, call) in calls.enumerated() {
            let signature = Self.batchCallSignature(call)
            if let first = batchSignatures[signature] {
                duplicates[index] = first
                agent.log("[tool] \(call.name) 与同批第 \(first) 条参数完全相同，复用结果（幂等）")
                continue
            }
            batchSignatures[signature] = index
            let readOnly = isReadOnly(call)
            // 请求级只读缓存：同一请求内同参调用直接回放，省掉重复抓取/检索。
            if readOnly, let cached = cachedResult(for: signature) {
                agent.log("[tool] \(call.name) 命中请求级只读缓存")
                agent.callbacks.onToolStart(call.name, call.arguments)
                agent.callbacks.onToolEnd(call.name, cached)
                results[index] = cached
                continue
            }
            // 日志用脱敏后的参数副本；实际 call.arguments 原样交给工具执行。
            agent.log("[tool] \(call.name) \(LogRedactor.compactDescription(call))")
            AgentLog.info("[tool] 开始 \(call.name) \(LogRedactor.compactDescription(call))")

            if call.arguments["__parse_error__"] != nil {
                let raw = call.arguments["__raw__"]?.stringValue ?? ""
                agent.callbacks.onToolStart(call.name, ["_raw_arguments": .string(raw)])
                // 结构化解析失败：给出原因 + 该工具 schema 的最小示例，避免模型
                // 下一轮又发出同样不合法的 JSON。
                let result = ToolResult.fail(
                    ToolArgumentValidator.parseFailureMessage(
                        tool: call.name, rawArguments: call.rawArguments,
                        schema: agent.tools.get(call.name)?.parameters),
                    kind: .permanent)
                agent.callbacks.onToolEnd(call.name, result)
                results[index] = result
                continue
            }

            // 长工具执行前检查预算：用户取消或请求级 wall-clock 到点时，
            // 剩余调用不再启动；每个 tool_call 都必须补结果，否则下一轮
            // 悬挂 tool_calls 会被 API 400。
            if budget.isCancelled {
                let userCancelled = agent.callbacks.isCancelled()
                let reason = userCancelled ? "用户取消了对话，工具未执行"
                                           : "请求级预算耗尽，工具未执行"
                agent.log("[tool] \(call.name) 已跳过：\(reason)")
                if !userCancelled {
                    AgentTrace.record(phase: "tool_budget_stop",
                                      detail: "tool=\(call.name) \(reason) executedUnknown=true")
                }
                agent.callbacks.onToolStart(call.name, call.arguments)
                let result = ToolResult.fail(reason,
                                             kind: userCancelled ? .needsUser : .executedUnknown)
                agent.callbacks.onToolEnd(call.name, result)
                results[index] = result
                continue
            }

            guard let tool = agent.tools.get(call.name) else {
                agent.callbacks.onToolStart(call.name, call.arguments)
                let result = ToolResult.fail(
                    ToolArgumentValidator.unknownToolMessage(
                        name: call.name, available: agent.tools.allTools.map(\.name)),
                    kind: .permanent)
                agent.callbacks.onToolEnd(call.name, result)
                results[index] = result
                continue
            }

            // 入参集中校验：默认只诊断（工具失败时把字段路径/期望类型/合法值/
            // 最小示例并入错误文本，并写 trace）；严格模式（配置开关或工具声明
            // `StrictArgumentTool`）才在执行前拦截。见 `ToolArgumentValidator`。
            let argReport = ToolArgumentValidator.validate(call.arguments,
                                                          schema: tool.parameters)
            if !argReport.isClean {
                AgentTrace.record(phase: "tool_arg_violation",
                                  detail: "\(call.name) \(argReport.violations.count) 处："
                                    + argReport.violations.prefix(3)
                                        .map { "\($0.path)=\($0.kind.rawValue)" }
                                        .joined(separator: ","))
                if let blocked = Self.strictArgumentBlock(tool: tool, report: argReport,
                                                          config: agent.config) {
                    agent.log("[tool] \(call.name) 入参未通过 schema 校验（严格模式），未执行")
                    agent.callbacks.onToolStart(call.name, call.arguments)
                    agent.callbacks.onToolEnd(call.name, blocked)
                    results[index] = blocked
                    continue
                }
            }

            // 硬策略层：只读模式 / deny-list / 灾难性命令，先于确认弹窗判定。
            // 默认配置下 evaluate 返回 .followDefault，完全保持原有行为。
            if case .deny(let reason) = ToolPolicy.evaluate(
                tool: tool, args: call.arguments, config: agent.config) {
                agent.callbacks.onToolStart(call.name, call.arguments)
                let result = ToolResult.fail(reason, kind: .permanent)
                agent.callbacks.onToolEnd(call.name, result)
                agent.log("[tool] \(call.name) POLICY-DENIED: \(reason)")
                results[index] = result
                continue
            }

            if tool.shouldConfirm(call.arguments) {
                if !readOnly {
                    // 写工具（即使是确认后执行）也会改变后续只读语义：先跑完
                    // 它之前的只读调用，再作废请求级缓存与批内签名。
                    if !parallelJobs.isEmpty {
                        await self.runParallel(parallelJobs, agent: agent,
                                               budget: budget, into: &results,
                                               durations: &durations)
                        parallelJobs.removeAll(keepingCapacity: true)
                    }
                    invalidateReadCache()
                    batchSignatures.removeAll(keepingCapacity: true)
                }
                let message = ToolSupport.confirmationMessage(name: call.name,
                                                              args: call.arguments)
                guard agent.callbacks.confirm(message) else {
                    agent.log("[tool] \(call.name) DENIED by user")
                    let result = ToolResult.fail("User denied \(call.name) (\(message))")
                    agent.callbacks.onToolEnd(call.name, result)
                    results[index] = result
                    continue
                }
                agent.callbacks.onToolStart(call.name, call.arguments)
                let started = Date()
                let result = Self.withDiagnostics(
                    await AgentToolDispatcher.runWithRetry(
                        tool, call, allowRetry: readOnly,
                        budget: budget.withOperation(call.name)),
                    tool: tool, report: argReport)
                durations[index] = Self.noteDuration(call.name, started: started,
                                                     budget: budget)
                if readOnly { storeCache(result, for: signature) }
                agent.logToolResult(call.name, result)
                agent.callbacks.onToolEnd(call.name, result)
                results[index] = result
                continue
            }

            if readOnly {
                parallelJobs.append((index, call))
                continue
            }

            // 写工具之前的只读调用必须先实际执行，否则它们会被延后到写之后，
            // 造成“批内读—写—读”顺序反转；写完立即清空缓存和批内幂等签名，
            // 后续同参只读必须重新读取，不能回放陈旧结果。
            if !parallelJobs.isEmpty {
                await self.runParallel(parallelJobs, agent: agent,
                                       budget: budget, into: &results,
                                       durations: &durations)
                parallelJobs.removeAll(keepingCapacity: true)
            }
            invalidateReadCache()
            batchSignatures.removeAll(keepingCapacity: true)

            agent.callbacks.onToolStart(call.name, call.arguments)
            let started = Date()
            let result = Self.withDiagnostics(
                await AgentToolDispatcher.runWithRetry(
                    tool, call, allowRetry: false,
                    budget: budget.withOperation(call.name)),
                tool: tool, report: argReport)
            durations[index] = Self.noteDuration(call.name, started: started,
                                                 budget: budget)
            agent.logToolResult(call.name, result)
            agent.callbacks.onToolEnd(call.name, result)
            results[index] = result
        }

        if !parallelJobs.isEmpty {
            await runParallel(parallelJobs, agent: agent, budget: budget,
                              into: &results, durations: &durations)
        }
        // 幂等复用的 tool_call 也必须成对发开始/结束回调，否则 UI 工具活动
        // 与 Session 历史（内核为每条 tool_call 都写结果）不一致。
        for (index, first) in duplicates.sorted(by: { $0.key < $1.key }) {
            let call = calls[index]
            let result = results[first] ?? .fail("工具未执行（harness 内部错误）")
            agent.callbacks.onToolStart(call.name, call.arguments)
            agent.callbacks.onToolEnd(call.name, result)
        }

        let finalResults = (0..<calls.count).map { index in
            if let first = duplicates[index] {
                return results[first] ?? .fail("工具未执行（harness 内部错误）")
            }
            return results[index] ?? .fail("工具未执行（harness 内部错误）")
        }
        // RSI 旁路观测：所有工具调用（含参数/完整输出/错误分类）统一落盘，
        // 供空闲自改进的失败挖掘与探针轨迹复用；写盘失败静默忽略，不影响主循环。
        // 耗时取真实执行的那一条（幂等复用的调用复用首条耗时）。
        let durationList = (0..<calls.count).map { index in
            durations[duplicates[index] ?? index] ?? 0
        }
        ToolCallLog.recordBatch(calls, results: finalResults, durationsMs: durationList)
        return finalResults
    }

    /// 单次调用耗时超过该值且**没有配置任何超时**时，写一条诊断（纯观测）：
    /// 请求级 wall-clock 与单次超时默认都是 0 = 不限，一旦工具挂死会无限占用。
    private static let slowToolCallMs = 180_000

    /// 记录真实耗时（毫秒）并在「无超时保护的长调用」时留痕。
    private static func noteDuration(_ name: String, started: Date,
                                     budget: ToolExecutionBudget) -> Int {
        let ms = Int(Date().timeIntervalSince(started) * 1000)
        guard ms >= slowToolCallMs, budget.timeoutSeconds <= 0 else { return ms }
        let detail = "tool=\(name) duration=\(ms)ms timeout=未配置"
        AgentTrace.record(phase: "tool_slow", detail: detail)
        AgentLog.warning("[budget] \(detail)：工具挂死会无限占用本轮，"
            + "可配置 requestWallClockSeconds 或 toolCallTimeoutSeconds 兜底")
        return ms
    }

    /// 批内幂等签名：工具名 + 规范化实参 JSON（jsonString 使用 sortedKeys，
    /// 键顺序与空白差异不影响判定）。
    private static func batchCallSignature(_ call: ToolCall) -> String {
        call.name + "|" + JSONValue.object(call.arguments).jsonString()
    }

    private func runParallel(_ jobs: [(Int, ToolCall)], agent: Agent,
                             budget: ToolExecutionBudget,
                             into results: inout [Int: ToolResult],
                             durations: inout [Int: Int]) async {
        let workerCount = min(maxParallel, jobs.count)
        var offset = 0
        // 用户取消与请求级预算用不同 errorKind：后者禁止自动重试。
        func skipResult() -> ToolResult {
            agent.callbacks.isCancelled()
                ? ToolResult.fail("用户取消了对话，工具未执行", kind: .needsUser)
                : ToolResult.fail("请求级预算耗尽，工具未执行", kind: .executedUnknown)
        }
        while offset < jobs.count {
            // 慢工具运行期间用户取消 / 请求级 wall-clock 到点：剩余调用不再排队，
            // 直接补 fail 结果，避免整批继续空转。
            if budget.isCancelled {
                for (index, call) in jobs[offset...] {
                    agent.callbacks.onToolStart(call.name, call.arguments)
                    let result = skipResult()
                    agent.callbacks.onToolEnd(call.name, result)
                    results[index] = result
                }
                return
            }
            let slice = Array(jobs[offset..<min(offset + workerCount, jobs.count)])
            for (_, call) in slice {
                agent.callbacks.onToolStart(call.name, call.arguments)
            }
            let collected = await withTaskGroup(of: (Int, String, ToolResult, Int).self,
                                                returning: [(Int, String, ToolResult, Int)].self) { group in
                for (index, call) in slice {
                    let tool = agent.tools.get(call.name)
                    let signature = Self.batchCallSignature(call)
                    let callBudget = budget.withOperation(call.name)
                    group.addTask { [weak self] in
                        if callBudget.isCancelled {
                            let skipped: ToolResult = agent.callbacks.isCancelled()
                                ? .fail("用户取消了对话，工具未执行", kind: .needsUser)
                                : .fail("请求级预算耗尽，工具未执行", kind: .executedUnknown)
                            return (index, call.name, skipped, 0)
                        }
                        if let tool {
                            let report = ToolArgumentValidator.validate(call.arguments,
                                                                       schema: tool.parameters)
                            if let blocked = AgentToolDispatcher.strictArgumentBlock(
                                tool: tool, report: report, config: agent.config) {
                                return (index, call.name, blocked, 0)
                            }
                            let started = Date()
                            let result = await AgentToolDispatcher.runWithRetry(
                                tool, call, allowRetry: true, budget: callBudget)
                            let annotated = AgentToolDispatcher.withDiagnostics(
                                result, tool: tool, report: report)
                            self?.storeCache(annotated, for: signature)
                            return (index, call.name, annotated,
                                    Self.noteDuration(call.name, started: started,
                                                      budget: callBudget))
                        }
                        return (index, call.name, ToolResult.fail(
                            ToolArgumentValidator.unknownToolMessage(
                                name: call.name,
                                available: agent.tools.allTools.map(\.name)),
                            kind: .permanent), 0)
                    }
                }
                var output: [(Int, String, ToolResult, Int)] = []
                for await item in group { output.append(item) }
                return output
            }
            for (index, name, result, ms) in collected {
                agent.logToolResult(name, result)
                agent.callbacks.onToolEnd(name, result)
                results[index] = result
                durations[index] = ms
            }
            // 长工具执行后复查预算：命中则后面的批次不再启动。
            offset += slice.count
            if budget.isCancelled && offset < jobs.count {
                for (index, call) in jobs[offset...] {
                    agent.callbacks.onToolStart(call.name, call.arguments)
                    let result = skipResult()
                    agent.callbacks.onToolEnd(call.name, result)
                    results[index] = result
                }
                return
            }
        }
    }

    private static func run(_ tool: AgentTool,
                            _ args: [String: JSONValue]) async -> ToolResult {
        do {
            return try await tool.run(args)
        } catch {
            let message = "\(type(of: error)): \(error.localizedDescription)"
            return ToolResult.fail(message, kind: Self.classify(error))
        }
    }

    /// 严格模式下的前置拦截：配置开关或工具声明 `StrictArgumentTool` 时，
    /// schema 违规的调用不执行。返回 nil = 放行（默认行为）。
    static func strictArgumentBlock(tool: AgentTool,
                                    report: ToolArgumentValidator.Report,
                                    config: AgentConfig) -> ToolResult? {
        guard !report.isClean else { return nil }
        let strict = config.toolArgumentStrictValidation
            || (tool as? StrictArgumentTool)?.strictArguments == true
        guard strict else { return nil }
        let diagnostics = ToolArgumentValidator.diagnostics(
            tool: tool.name, schema: tool.parameters, report: report)
        return .fail("入参未通过 schema 校验，工具未执行。\n" + diagnostics,
                     kind: .permanent)
    }

    /// 失败结果并入结构化入参诊断（成功结果与无违规结果原样返回）。
    static func withDiagnostics(_ result: ToolResult, tool: AgentTool,
                                report: ToolArgumentValidator.Report) -> ToolResult {
        guard !result.success, !report.isClean else { return result }
        let diagnostics = ToolArgumentValidator.diagnostics(
            tool: tool.name, schema: tool.parameters, report: report)
        guard !diagnostics.isEmpty else { return result }
        var out = result
        out.error = result.error.isEmpty ? diagnostics : result.error + "\n" + diagnostics
        return out
    }

    // MARK: - 请求级只读缓存

    /// 新用户请求开始时清空只读缓存（由 Agent.runInternal 调用）。
    /// `deadlineSeconds` > 0 时给本请求内所有工具执行加统一截止时间
    /// （补上「请求级预算只在轮边界检查」的空档：长工具不会无限占用）。
    /// `perCallTimeoutSeconds` > 0 时给**单次**工具调用加独立上限：请求级
    /// wall-clock 未配置（默认 0）时也能防住「一个工具挂死拖垮整轮」。
    public func beginRequest(deadlineSeconds: Double = 0,
                             perCallTimeoutSeconds: Double = 0,
                             shouldCancel: (@Sendable () -> Bool)? = nil) {
        cacheLock.lock()
        readCache.removeAll(keepingCapacity: true)
        requestDeadline = deadlineSeconds > 0
            ? Date().addingTimeInterval(deadlineSeconds) : nil
        perCallTimeout = perCallTimeoutSeconds > 0 ? perCallTimeoutSeconds : 0
        requestShouldCancel = shouldCancel
        cacheLock.unlock()
    }

    private func currentDeadline() -> Date? {
        cacheLock.lock(); defer { cacheLock.unlock() }
        return requestDeadline
    }

    /// 按请求截止时间 + 取消源构造统一预算；`operation` 由调用点覆盖。
    private func currentBudget(operation: String, agent: Agent) -> ToolExecutionBudget {
        cacheLock.lock()
        let deadline = requestDeadline
        let extraCancel = requestShouldCancel
        let perCall = perCallTimeout
        cacheLock.unlock()
        let remaining = max(0, deadline?.timeIntervalSinceNow ?? 0)
        // 单次上限与请求剩余时间取较小者；两者都未配置时保持 0 = 不限。
        let timeout: TimeInterval
        if perCall > 0 {
            timeout = remaining > 0 ? min(remaining, perCall) : perCall
        } else {
            timeout = remaining
        }
        return ToolExecutionBudget(
            timeoutSeconds: timeout,
            shouldCancel: { [weak agent] in
                guard let agent else { return true }
                return (extraCancel?() ?? false) || agent.callbacks.isCancelled()
            },
            operation: operation)
    }

    /// 供旁路执行路径（子代理等）复用本请求的统一预算：截止时间 + 取消源。
    /// 不新建取消源、不触碰只读缓存；agent 已释放时退化为无界预算。
    public func budget(operation: String) -> ToolExecutionBudget {
        guard let agent else { return .unbounded(operation: operation) }
        return currentBudget(operation: operation, agent: agent)
    }

    private func cachedResult(for key: String) -> ToolResult? {
        cacheLock.lock(); defer { cacheLock.unlock() }
        return readCache[key]
    }

    /// 本请求出现写工具后清空只读结果缓存，保证“写后读”拿最新状态。
    func invalidateReadCache() {
        cacheLock.lock()
        readCache.removeAll(keepingCapacity: true)
        cacheLock.unlock()
    }

    /// 只缓存成功结果：瞬时失败不应在请求内被回放成"永久失败"。
    private func storeCache(_ result: ToolResult, for key: String) {
        guard result.success else { return }
        cacheLock.lock()
        if readCache.count >= maxCacheEntries {
            readCache.removeAll(keepingCapacity: true)
        }
        readCache[key] = result
        cacheLock.unlock()
    }

    /// 兼容旧调用点：把 deadline/isCancelled 适配成统一预算。
    static func runWithRetry(
        _ tool: AgentTool, _ call: ToolCall, allowRetry: Bool,
        deadline: Date? = nil,
        isCancelled: @escaping @Sendable () -> Bool
    ) async -> ToolResult {
        let remaining = deadline?.timeIntervalSinceNow ?? 0
        let budget = ToolExecutionBudget(timeoutSeconds: max(0, remaining),
                                         shouldCancel: isCancelled,
                                         operation: call.name)
        return await runWithRetry(tool, call, allowRetry: allowRetry, budget: budget)
    }

    /// 执行工具：只读调用遇到 `.retryable` 错误时按指数退避自动重试
    /// （最多 2 次）。写工具、超时（`.executedUnknown`）与取消一律不重试。
    /// `budget` 由 dispatcher 按请求统一构造（截止时间 + 取消源）。
    static func runWithRetry(
        _ tool: AgentTool, _ call: ToolCall, allowRetry: Bool,
        budget: ToolExecutionBudget
    ) async -> ToolResult {
        var attempt = 0
        while true {
            let result = await runWithBudget(tool, call, budget: budget)
            guard allowRetry, !result.success,
                  result.errorKind == .retryable,
                  result.errorKind != .executedUnknown,
                  attempt < 2, !budget.isCancelled else { return result }
            attempt += 1
            let delay = 0.4 * pow(2.0, Double(attempt - 1))
            var slept = 0.0
            while slept < delay {
                if budget.isCancelled || Task.isCancelled { return result }
                try? await Task.sleep(nanoseconds: 50_000_000)
                slept += 0.05
            }
        }
    }

    /// 统一的预算竞速执行：超时/取消显式标记 `executedUnknown`，并把预算
    /// 下传给支持协作取消的工具（见 `BudgetAwareTool`），避免写工具超时后
    /// 底层还在跑而结果被静默丢弃。
    private static func runWithBudget(
        _ tool: AgentTool, _ call: ToolCall, budget: ToolExecutionBudget
    ) async -> ToolResult {
        if let aware = tool as? BudgetAwareTool {
            aware.toolExecutionBudget = budget
        }
        do {
            return try await withBudgetTimeout(budget, sideEffectsPossible: true) {
                await run(tool, call.arguments)
            }
        } catch let error as ToolExecutionBudgetError {
            let detail = error.localizedDescription
            AgentTrace.record(phase: "tool_budget_stop",
                              detail: "tool=\(call.name) \(detail) executedUnknown=true")
            return .fail(detail, kind: .executedUnknown)
        } catch {
            let message = "\(type(of: error)): \(error.localizedDescription)"
            return ToolResult.fail(message, kind: classify(error))
        }
    }

    /// 结构化错误分类（保守启发式）：只写入 ToolResult.errorKind 供日志与
    /// trace 观测，不改变错误文本与现有恢复提示，零行为回归。
    static func classify(_ error: Error) -> ToolErrorKind? {
        if error is CancellationError { return .needsUser }
        let text = error.localizedDescription.lowercased()
        if text.contains("timeout") || text.contains("timed out") || text.contains("超时") {
            // 超时时副作用可能已发生，禁止盲目重试。
            return .executedUnknown
        }
        if text.contains("denied") || text.contains("permission") || text.contains("权限")
            || text.contains("not found") || text.contains("不存在")
            || text.contains("invalid") || text.contains("非法")
            || text.contains("parse") || text.contains("解析") {
            return .permanent
        }
        if text.contains("network") || text.contains("429") || text.contains("503")
            || text.contains("busy") || text.contains("temporarily") {
            return .retryable
        }
        return nil
    }

}

// MARK: - 内核 hooks

private final class AgentKernelHooks: KernelHooks {
    weak var agent: Agent?
    init(agent: Agent) { self.agent = agent }

    /// 只在「上下文占用 >90%」的自动收缩时折叠到 60% 回水线（逐轮自带
    /// summary 的确定性折叠，不调 LLM），摘要行回注 <earlier_context>。
    /// 每 8 轮的周期性折叠在内核内确定性折叠（同样回注摘要行），不经过这里。
    func consolidated(_ session: Session, reason: String) async -> Bool {
        guard reason == "context-90" else { return false }
        return await agent?.shrinkSession(reason: reason) ?? false
    }

    /// 折叠边界：刷新 system 前缀 + 预热 KV（周期性 / 90% / 提前折叠 / 异常重试）。
    func didFold(_ session: Session, reason: String, tools: [JSONValue]) async {
        // 长期记忆自动召回只在折叠边界注入：每轮注入会改变 user 消息前缀，
        // 导致 token 级 KV 前缀失配、反复全量 prefill。注入改变了
        // <earlier_context>，故显式失效 KV 保证前缀与缓存一致。
        if let config = agent?.config, config.memoryAutoRecallAtFoldBoundary,
           let insight = agent?.memoryDirectory.loadL1(maxChars: 600),
           !insight.isEmpty {
            session.appendDigest(["[L1 记忆召回] " + insight])
            agent?.invalidateKVCache()
        }
        await agent?.onFoldBoundary(reason: reason, tools: tools)
    }

    func finished(_ session: Session, text: String) {
        agent?.fireFinished(text: text)
    }

    func failed(_ session: Session, error: String) {
        agent?.callbacks.onError(error)
    }
}

// MARK: - Agent 门面

/// Agent 退化为门面：`run()` 只负责记录请求、恢复状态、委托内核、回调 UI。
/// 控制流在 `KernelLoop`（三态自动机 + 五级压缩），能力在 `ToolRegistry`，
/// 经验在事实抽取 / L4 蒸馏。
public final class Agent: @unchecked Sendable {
    public var config: AgentConfig
    /// 工具执行扩展点：可改写调用参数（pre）与结果（post）；默认 nil。
    /// 仅在显式注入时启用，不改变任何现有工具行为或消息内容。
    public var preToolHook: (@Sendable (ToolCall) -> ToolCall)?
    public var postToolHook: (@Sendable (ToolCall, ToolResult) -> ToolResult)?
    public var llm: LLMService
    public var auxLLM: LLMService?
    public let callbacks: AgentCallbacks
    public let tools: ToolRegistry
    /// 定时任务存储/调度器（随 Agent 构建；App 侧负责启动与消费到期回调）。
    public var scheduleStore: ScheduleStore? { tools.scheduleStore }
    public var scheduleRunner: ScheduleRunner? { tools.scheduleRunner }
    public let skills: SkillManager
    public let skillIndex: SkillIndex
    public let skillRetriever: SkillRetriever
    /// SQLite 技能静态向量库（blink int8 + shimmer 稀疏加权 RRF）。
    /// 替代 skillIndex(_index.json) 与 skillRetriever(skill_vectors.json) 作为检索路径。
    public let skillStaticRetriever: SkillStaticRetriever?
    /// 记忆 Wiki（`<workspace>/memwiki`）SQLite FTS5 BM25 索引。
    public let memWikiStore: MemWikiStore?
    /// 技能加载判定器（复用决策模型；nil = 判定不可用，全部放行）。
    /// 供自动注入摘要与 skill_tools 检索/加载两条路径共用。
    private let skillJudge: SkillDecisionJudge?
    public let ragEngine: RAGEngine
    /// 多知识分区：默认分区即 ragEngine；其余挂载分区各一个独立 engine（共享模型）。
    /// key = zone.id，value 为对应分区的 engine；默认分区的 id 也在此表中指向 ragEngine。
    public let zoneEngines: [String: RAGEngine]
    /// 自动发现的附加参考索引：由 App 侧扫描 rag_data 目录后注入，
    /// 不写入 config.knowledgeZones，也不参与同步/回填/图谱构建。
    public let referenceRegistry = ReferenceIndexRegistry()
    public let session: Session
    /// 协议主体（BASE）system prompt。默认内置常量；应用启动时可由
    /// `<workspace>/assets/system_prompt.txt` 替换，见 `SystemPromptFile`。
    public let baseSystemPrompt: String
    /// 实际拼进 `baseSystemPrompt` 的 harness 组件树版本（nil = 未挂载）。
    /// 只用于 trace/日志留痕：一次请求到底跑的是哪一版 harness 必须可查，
    /// 否则 RSI 合并出的新版本「有没有真的生效」只能靠猜。
    public let harnessVersion: String?
    /// harness 版本只打一次日志（每次请求都写 trace，避免刷屏）。
    private var harnessVersionLogged = false
    private let harnessLogLock = NSLock()
    /// 多级记忆目录（L0–L4）。与 `.agent/` 下既有 GraphMemory 并存。
    public let memoryDirectory: MemoryDirectory
    public let rawSessionStore: RawSessionStore
    /// 历史归档串行链：避免 zip/大文件读取卡住用户请求，同时保证同一天
    /// 不会被两个后台任务重复归档。
    private let archiveLock = NSLock()
    private var archiveTask: Task<Void, Never>?
    /// 与 FileReadTool 共享的 SOP 去重记录器（reset() 时清空）。
    public let sopReadTracker: SOPReadTracker
    public lazy var dispatcher: AgentToolDispatcher = AgentToolDispatcher(agent: self)
    public private(set) var mcpClients: [MCPClient] = []
    private var mcpConnectTask: Task<Bool, Never>?
    private var mcpTaskGeneration = 0
    private let mcpTaskLock = NSLock()
    private var mcpClosed = false

    private var kernelStorage: KernelLoop?
    private var turnIndex = 0
    /// 计划被显式清空的次数：`runIsolated` 据此判断执行期间用户是否手动清空过计划，
    /// 有则不要再用旧快照覆盖。
    private var planEpoch = 0
    /// 本轮真实用户输入（不含 [WORKING MEMORY] 等内核锚点）。用引用盒让
    /// init 里的 skillContextProvider 闭包在其后读取到最新值，而不必捕获 self。
    private final class UserTextRef: @unchecked Sendable { var text = "" }
    private let userTextRef = UserTextRef()
    private var lastUserText: String {
        get { userTextRef.text }
        set { userTextRef.text = newValue }
    }
    /// 动态上下文按「一次用户请求」冻结：同一轮内的多次工具循环复用同一段，
    /// 保证 system + 历史前缀稳定，KV cache 才能跨调用命中。
    private var cachedDynamicContext: String?
    /// L0/L1 常驻 system 前缀缓存。`systemPrompt()` 每个 THINK 轮都被调用，
    /// 必须按「文件签名 + 内容」缓存，否则每轮同步读盘且前缀可能抖动。
    private var cachedStaticSystem: String?
    private var cachedStaticSignature = ""
    private let staticSystemLock = NSLock()
    /// 冻结的 system prompt：两次折叠之间的所有 THINK 轮（含跨用户请求与
    /// 自动续跑）前缀逐字节一致 → KV 可复用；落盘时也写这一份，历史与实发一致。
    /// 不按请求重读 L0/L1，而是**跨请求冻结到折叠边界** —— 段内即使 L1 被
    /// patch，头部也不抖动；折叠时由 `onFoldBoundary` 刷新并预热 KV。
    private var requestSystemPrompt: String?
    private let requestSystemLock = NSLock()
    /// 折叠纪元：每次折叠 +1；`frozenSystemEpoch` 记录当前快照属于哪个纪元。
    private var systemFoldEpoch = 0
    private var frozenSystemEpoch = -1
    /// 改进1：本用户请求内 `finishTurn` 结束的轮引用快照。
    /// 用引用而非拷贝，且早于 CONSOLIDATE 折叠收集，保证被折掉的轮全文不丢。
    private var finishedTurnSnapshot: [TurnRecord] = []
    private let rawSessionSnapshotLock = NSLock()
    /// 改进8：上次**成功产出整理建议**的轮次，按压缩周期节流，避免每轮都调 LLM。
    private var lastMemoryTidyTurn = 0
    private let tidyStateLock = NSLock()
    private let backgroundLock = NSLock()
    private var backgroundRunning = false
    /// 上一轮结束后启动的辅助模型任务（事实抽取/蒸馏）。
    /// 用户发来新请求时先取消它，避免 2B 模型与主模型争抢同一块 GPU。
    private let backgroundTaskLock = NSLock()
    private var backgroundTask: Task<Void, Never>?
    private var backgroundGeneration = 0
    /// 后台事实抽取的文件游标：每 4 小时一次，增量读当天 raw_session 记录。
    /// 状态全部持久化在 cursor 文件里，不占用会话内存、与折叠边界无关。
    private let factExtractionWorker: FactExtractionWorker
    /// 记忆 Wiki Dreaming 上次运行时间（24h 节流，失败/取消不推进以便下轮重试）。
    private var memWikiLastDreamAt: Date?
    /// 备用模型惰性构造器（App 按配置注入；nil = 不启用降级）。
    /// 惰性构造避免启动时同时加载两份本地模型。
    public var fallbackLLMProvider: (() -> LLMService?)?
    /// 已激活的备用模型（降级后沿用，避免每次请求重建）。
    private var fallbackLLM: LLMService?
    /// 自动续跑段数。每段都重跑完整 prefill 并带着累积的提示，实测 4 段
    /// 可把一次请求放大到 29 次 LLM 调用 / 108s；收缩到 2 段，配合
    /// KernelLoop 已收紧的反思门上限，避免「越提醒越慢」。
    /// 自动续跑段数（配置 0 = 默认 2）。
    private var autoContinueMax: Int {
        let configured = config.autoContinueSegments
        return max(0, configured == 0 ? 2 : configured)
    }
    public var autoContinue = true

    /// 兼容 Python Agent.max_iterations：始终以 config 为唯一真源。
    public var maxIterations: Int {
        // 0 表示「用内核默认」：与 KernelLoop.init 的钳制（0 → 15）保持
        // 一致，避免配置 0 时这里变成 1 轮/段、请求级预算也跟着缩到 4 轮。
        get { config.maxIterations == 0 ? 15 : max(1, config.maxIterations) }
        set { config.maxIterations = max(1, newValue) }
    }

    public init(llm: LLMService,
                config: AgentConfig,
                callbacks: AgentCallbacks,
                toolRegistry: ToolRegistry? = nil,
                skills: SkillManager? = nil,
                skillJudgeOverride: SkillDecisionJudge? = nil,
                baseSystemPrompt: String = BASE_SYSTEM_PROMPT,
                harnessVersion: String? = nil) {
        self.baseSystemPrompt = baseSystemPrompt
        self.harnessVersion = harnessVersion
        self.config = config
        config.ensureWorkspace()
        self.llm = llm
        self.callbacks = callbacks

        let agentDir = (config.workspace as NSString).appendingPathComponent(".agent")
        let skillsDirectory = (agentDir as NSString).appendingPathComponent("skills")
        let builtin = (config.workspace as NSString).appendingPathComponent("skills")
        self.skills = skills ?? SkillManager(skillsDirectory: skillsDirectory,
                                             builtinDirectories: [builtin])
        self.skillIndex = SkillIndex(manager: self.skills)
        let embedding = LocalModelFactory.shared.makeEmbedding(config: config)
        let reranker = LocalModelFactory.shared.makeReranker(config: config)
        self.skillRetriever = SkillRetriever(manager: self.skills, embedding: embedding,
                                             reranker: reranker)
        self.skillStaticRetriever = try? SkillStaticRetriever(config: config, manager: self.skills)
        self.memWikiStore = try? MemWikiStore(workspace: config.workspace)
        self.ragEngine = RAGEngine(config: config, embedding: embedding, reranker: reranker)
        // 多知识分区：默认分区用 ragEngine；每个额外挂载分区独立建 engine，
        // 共享同一 embedding/reranker provider（工厂按 config 缓存，避免重复加载权重）。
        var zoneMap: [String: RAGEngine] = [:]
        if let defaultZone = config.defaultZone {
            zoneMap[defaultZone.id] = self.ragEngine
        }
        for zone in config.knowledgeZones where zone.enabled && !(config.defaultZone?.id == zone.id) {
            var zoneConfig = config
            zoneConfig.knowledgeBase = zone.source
            zoneMap[zone.id] = RAGEngine(config: zoneConfig, embedding: embedding,
                                         reranker: reranker)
        }
        self.zoneEngines = zoneMap
        let memoryDir = MemoryDirectory(workspace: config.workspace)
        memoryDir.ensureLayout()
        self.memoryDirectory = memoryDir
        self.rawSessionStore = RawSessionStore(directory: memoryDir)
        self.factExtractionWorker = FactExtractionWorker(directory: memoryDir)
        let sharedSOPTracker = SOPReadTracker()
        self.sopReadTracker = sharedSOPTracker
        // 内核预算不能超过模型实际生效的上下文，否则消息会撑破 KV 硬上限。
        // 配置为 0 时自动取模型窗口的 90%（见 effectiveKernelContextTokens）。
        let kernelBudget = config.effectiveKernelContextTokens
        self.session = Session(
            budget: ContextBudget(total: kernelBudget),
            // raw 窗口至少覆盖「一个折叠周期 + 折叠时保留的 2 轮」：否则段内
            // 每新增一轮都会挤掉最老轮，KV cache 反复重建（“快两句又慢”）。
            // 挤出的旧轮直接丢弃、不回注摘要。
            rawTurns: max(8,
                          config.kernelRawTurns == 0 ? 20 : config.kernelRawTurns,
                          (config.kernelConsolidateEvery == 0 ? 18 : config.kernelConsolidateEvery) + 2),
            maxDigestLines: config.kernelMaxDigestLines == 0 ? 20 : config.kernelMaxDigestLines
        )
        // 技能加载判定器：测试可注入；正常路径复用决策模型单例，
        // 模型不可用/配置关闭时 nil，全部放行。
        if let skillJudgeOverride {
            self.skillJudge = skillJudgeOverride
        } else {
            let skillScorer = config.skillDecisionGateEnabled
                ? try? ragEngine.sharedDecisionScorer() : nil
            self.skillJudge = skillScorer?.isModelAvailable == true
                ? MeteorSkillJudge(scorer: skillScorer!,
                                   threshold: config.skillDecisionGateThreshold) : nil
        }

        if let toolRegistry {
            self.tools = toolRegistry
        } else {
            // init 未完成前不能在逃逸闭包里捕获 self（存储属性尚未全部初始化），
            // 先用局部转发闭包占位，注册完成后再指向真正的压缩实现。
            var compressorForward: ((String) async -> String?)?
            var multiZoneSearchForward: RagSearchTool.SearchHandler?
            let defaultEngine = self.ragEngine
            let zoneEngineMap = self.zoneEngines
            let referenceRegistry = self.referenceRegistry
            let capturedSession = self.session
            let skillJudge = self.skillJudge
            let userTextRef = self.userTextRef
            let skillContextProvider: (() -> (question: String, state: String))? = skillJudge == nil
                ? nil : {
                    // 用本轮真实用户输入，而不是 turns.last?.prompt 的渲染文本：
                    // 后者在多轮后是 [WORKING MEMORY] / [System] 等内核锚点，
                    // 会让 skill_fit 判定基于噪音打分、把合理加载拦掉。
                    let question = userTextRef.text
                    let plan = capturedSession.getPlan()
                    let state = plan.map { "Plan: \($0.goal)" } ?? ""
                    return (question, state)
                }
            self.tools = AgentToolFactory.build(
                config: config, callbacks: callbacks, session: self.session,
                ragEngine: self.ragEngine, skillManager: self.skills,
                skillIndex: self.skillIndex, skillRetriever: self.skillRetriever,
                skillStaticRetriever: self.skillStaticRetriever,
                checkpointCompressor: { text in
                    await compressorForward?(text)
                },
                multiZoneSearch: { query, topK, source in
                    if let handler = multiZoneSearchForward {
                        return try await handler(query, topK, source)
                    }
                    return try await defaultEngine.searchWithCitations(
                        query: query, topK: topK, source: source)
                },
                // outline 也要跨分区：默认库查不到《病毒星球》时遍历其它分区。
                extraOutlineEngines: config.knowledgeZones.filter { $0.enabled }
                    .compactMap { zoneEngineMap[$0.id] }
                    .filter { $0 !== defaultEngine },
                // 参考索引分区在 Agent 构造后才被发现，按 run 实时解析（构造期
                // 快照必然为空），与检索/状态总览的覆盖面保持一致。
                extraOutlineEngineProvider: {
                    referenceRegistry.snapshot().map(\.engine)
                        .filter { $0 !== defaultEngine }
                },
                zoneSummaryProvider: {
                    func summary(of zone: KnowledgeZone, _ e: RAGEngine)
                        -> (name: String, chunks: Int, sourceCount: Int, sources: [String]) {
                        // 直接查真实状态而非缓存：缓存只在 AppModel 刷新后才有，
                        // 若某分区从未被刷新（新配置/刚启动），cachedStatus 为 nil
                        // 会让该分区从总览中静默消失，模型就会编造分区名与文档数。
                        let st = e.status()
                        let sources = st["sources"]?.arrayValue?.compactMap(\.stringValue) ?? []
                        // 文档数/切片数不能只看 status：
                        // ① sources 受 sourceLimit=256 截断，几千文档的分区会误报成 256；
                        // ② 大库被后台回填持续占用 searchLock 时 status 超时返回跳过
                        //    快照（chunks/source_count 全 0），但库里确有数据。
                        // manifest 记录每个文件完整入库的切片数，不取 searchLock，
                        // 用它与 status 取较大值兜底，避免误报「0 切片 0 文档」。
                        let manifest = e.manifestCounts()
                        let reportedChunks = st["chunks_stored"]?.intValue ?? 0
                        let reportedDocs = st["source_count"]?.intValue ?? 0
                        return (name: zone.name,
                                chunks: max(reportedChunks, manifest.chunks),
                                sourceCount: max(reportedDocs, manifest.documents, sources.count),
                                sources: sources)
                    }
                    var mounted: [(KnowledgeZone, RAGEngine)] = config.knowledgeZones
                        .filter { $0.enabled }
                        .compactMap { zone in
                            guard let engine = zoneEngineMap[zone.id] else { return nil }
                            return (zone, engine)
                        }
                    // 附加参考索引也要让模型知道，否则它会以为知识库只有配置里的分区。
                    for entry in referenceRegistry.snapshot() {
                        mounted.append((entry.zone, entry.engine))
                    }
                    guard mounted.count > 1 else { return [] }
                    return mounted.map { summary(of: $0.0, $0.1) }
                },
                skillJudge: skillJudge,
                skillContextProvider: skillContextProvider,
                memWikiStore: self.memWikiStore,
                sopTracker: sharedSOPTracker)
            // 可选子代理工具：默认不注册（工具 schema 变化会让 KV 前缀重建）。
            // 工具弱引用 owner，运行时取当前 auxLLM/llm，不捕获 init 时的实例。
            if config.enableSubAgentTool {
                let delegate = DelegateTaskTool()
                delegate.owner = self
                self.tools.registerAll([delegate])
                self.dispatcher.invalidateSchemas()
            }
            multiZoneSearchForward = { [weak self] query, topK, source in
                guard let self else {
                    throw AgentError.storage("知识分区不可用")
                }
                if self.config.isDecisionMode {
                    return try await self.decisionMultiZoneSearch(query: query,
                                                                   topK: topK, source: source)
                }
                return try await self.multiZoneSearch(query: query, topK: topK, source: source)
            }
            compressorForward = { [weak self] text in
                await self?.compressCheckpointText(text)
            }
        }
        self.tools.session = self.session
        self.tools.ragEngine = self.ragEngine
        // 改进1/2：每轮结束时收集轮引用，run() 末尾一次性追加落盘。
        session.onTurnFinished = { [weak self] rec in
            guard let self else { return }
            self.rawSessionSnapshotLock.lock()
            self.finishedTurnSnapshot.append(rec)
            self.rawSessionSnapshotLock.unlock()
        }
        // RAG 检索结果的辅助模型精简：动态读取当前 auxLLM（AppModel 可在
        // 运行中替换辅助模型），触发阈值在 RAGEngine.condenseIfNeeded 内，
        // 分片与整合由 RAGEngine 编排（map-reduce 章节摘要）。
        self.ragEngine.auxCondenser = { [weak self] text, stage in
            guard let self, self.auxLLM != nil else { return nil }
            return await self.condenseRAGResult(text, stage: stage)
        }
    }

    private lazy var kernel: KernelLoop = {
        let runtime = KernelRuntime(
            stream: { [weak self] messages, schemas, temperature in
                guard let self else {
                    return AsyncThrowingStream { $0.finish(throwing: AgentError.internalError("agent 已释放")) }
                }
                return self.llm.chatStream(messages: messages, tools: schemas,
                                           temperature: temperature)
            },
            streamWithOptions: { [weak self] messages, schemas, temperature, options in
                guard let self else {
                    return AsyncThrowingStream { $0.finish(throwing: AgentError.internalError("agent 已释放")) }
                }
                return self.llm.chatStream(messages: messages, tools: schemas,
                                           temperature: temperature, options: options)
            },
            execute: { [weak self] calls in
                guard let self else { return calls.map { _ in .fail("agent 已释放") } }
                // pre_tool / post_tool 扩展点（默认 nil = 零行为变化）：
                // 允许外部策略改写参数、否决调用或改写结果。
                let mapped = self.preToolHook.map { hook in calls.map(hook) } ?? calls
                if mapped.count == calls.count {
                    for (original, rewritten) in zip(calls, mapped)
                    where original.name != rewritten.name
                        || original.arguments != rewritten.arguments {
                        // 历史里记录的仍是原始 tool_calls，参数被改写会造成
                        // 「记录参数 X、实际执行参数 Y」的不一致，留痕供诊断。
                        AgentTrace.record(phase: "pre_tool_rewrite",
                                          detail: "\(original.name) -> \(rewritten.name)")
                    }
                }
                let results = await self.dispatcher.dispatch(mapped)
                if let hook = self.postToolHook {
                    return zip(mapped, results).map { hook($0, $1) }
                }
                return results
            },
            schemas: { [weak self] in self?.dispatcher.schemas() ?? [] },
            shouldCancel: { [weak self] in
                guard let self else { return true }
                // LLM 流式看门狗轮询此闭包：请求级 wall-clock 在段中途命中时
                // 也能让消费侧流及时退出，harness 随后归因 .budgetExceeded。
                return self.callbacks.isCancelled()
                    || self.kernel.ledger?.stopReasonIfExceeded() != nil
            },
            invalidateKV: { [weak self] in self?.invalidateKVCache() },
            log: { [weak self] line in self?.log(line) }
        )
        let hooks = AgentKernelHooks(agent: self)
        let kernelLoop = KernelLoop(runtime: runtime, config: config, callbacks: callbacks,
                                    systemPrompt: { [weak self] in self?.systemPrompt() ?? BASE_SYSTEM_PROMPT },
                                    dynamicContext: { [weak self] in await self?.dynamicContextPrompt() ?? "" },
                                    session: session, hooks: hooks, maxTurns: maxIterations)
        // 内核决策门（收尾拦截 + 计划评审）：复用 RAG 决策模型单例（懒加载，
        // 失败/未配置时 judge 返回 nil 静默放行），避免重复加载 0.8B 模型。
        if config.kernelDecisionGateEnabled,
           let scorer = try? ragEngine.sharedDecisionScorer(),
           scorer.isModelAvailable {
            kernelLoop.decisionJudge = MeteorKernelJudge(
                scorer: scorer,
                planThreshold: config.kernelPlanReviewThreshold,
                finishThreshold: config.kernelFinishGateThreshold)
        } else if config.kernelDecisionGateEnabled {
            log("[decision-gate] 决策模型文件不可用，决策门未启用（静默放行）")
        }
        return kernelLoop
    }()

    // MARK: 生命周期

    /// 连接配置中的 MCP 服务。幂等：并发调用共享同一个 Task。
    ///
    /// 全部连接失败时清空任务，使下一次 `run` 还能重试；
    /// `close()` 之后迟到的连接结果会被立即关闭，不会重新挂上。
    public func connectMCP() async {
        mcpTaskLock.lock()
        if let task = mcpConnectTask {
            mcpTaskLock.unlock()
            _ = await task.value
            return
        }
        if mcpClosed {
            mcpTaskLock.unlock()
            return
        }
        let task = Task<Bool, Never> { [weak self] in
            guard let self else { return false }
            let clients = await AgentToolFactory.connectMCP(
                config: self.config, callbacks: self.callbacks,
                registry: self.tools,
                onToolsChanged: { [weak self] in
                    guard let self else { return }
                    Task { @MainActor in
                        self.dispatcher.invalidateSchemas()
                        self.kernel.invalidateSchemas()
                    }
                })
            return await MainActor.run { [weak self] in
                guard let self else {
                    clients.forEach { $0.shutdown() }
                    return false
                }
                if self.mcpClosed {
                    clients.forEach { $0.shutdown() }
                    return false
                }
                self.mcpClients.append(contentsOf: clients)
                self.dispatcher.invalidateSchemas()
                self.kernel.invalidateSchemas()
                // 无服务配置视为成功；配置了服务却一个都没连上则允许下次重试。
                return self.config.mcpServers.isEmpty || !clients.isEmpty
            }
        }
        mcpTaskGeneration += 1
        let generation = mcpTaskGeneration
        mcpConnectTask = task
        mcpTaskLock.unlock()

        let ok = await task.value
        if !ok {
            mcpTaskLock.lock()
            if mcpTaskGeneration == generation { mcpConnectTask = nil }
            mcpTaskLock.unlock()
        }
    }

    public func reset(keepSystemPrefix: Bool = false) {
        session.reset()
        kernel.resetRuntimeState()
        // 清空对话后决策门的禁用/连续超时计数也必须恢复，避免下一轮永远静默放行。
        kernel.decisionJudge?.reset()
        PlanStore.clear(config)
        turnIndex = 0
        lastUserText = ""
        cachedDynamicContext = nil
        // Session.turnIndex 归零后，若不同步复位节流标记，
        // `turn >= lastTidy + 8` 会长期为 false → 清空对话后整理再也不跑。
        markMemoryTidyDone(turn: 0)
        if !keepSystemPrefix {
            // 普通清空（配置重载等）：重新读 L0/L1，别沿用上一段的冻结前缀。
            requestSystemLock.lock()
            requestSystemPrompt = nil
            systemFoldEpoch = 0
            frozenSystemEpoch = -1
            requestSystemLock.unlock()
        }
        // keepSystemPrefix=true 时保持冻结的 system 前缀逐字节不变，
        // 下一轮 prompt 才能命中预热 KV 快照（prefix-reuse / 主对话快照恢复），
        // 避免清空对话后反而整段重跑 7~8k token prefill。
        // L0/L1 文件若真的变了，buildStaticSystemPrompt 的签名缓存会照常
        // 在折叠边界更新并重新预热，不会让模型用过期 system。
        clearFinishedTurnSnapshot()
        sopReadTracker.reset()
        // 清空对话后 Session 已重置，但本地 LLM 仍持有旧会话的 KV cache；
        // 不失效会让下一轮继续复用已经“被清空”的历史。
        // 注意：invalidate 只丢弃会话 KV，不清预热 system+tools 前缀快照。
        invalidateKVCache()
    }

    /// 把过期归档排到后台串行链。每轮只排一次，前一个没跑完就跟着它，
    /// 避免多轮请求同时压缩同一天的历史文件。
    private func scheduleArchive() {
        let store = rawSessionStore
        archiveLock.lock()
        let previous = archiveTask
        let task = Task.detached(priority: .utility) {
            _ = await previous?.value
            _ = store.archivePastSessions()
        }
        archiveTask = task
        archiveLock.unlock()
    }

    /// 丢弃计划（Session 内 + 落盘文件），不触碰对话历史。
    /// 用于启动时清理上次未完成的计划，以及计划面板的「清空计划」。
    @discardableResult
    public func discardPersistedPlan() -> Bool {
        let hadPersisted = PlanStore.load(config) != nil
        session.clearPlan()
        PlanStore.clear(config)
        planEpoch += 1
        return hadPersisted
    }

    /// 参与检索的全部分区：用户配置的挂载分区 + 自动发现的附加参考分区。
    /// 参考分区只在这里出现，绝不写回 config，也不参与同步/回填。
    private func allSearchZones() -> [KnowledgeZone] {
        config.mountedZones + referenceRegistry.zones()
    }

    /// 分区引擎查找：参考分区优先，其余仍走配置分区表。
    private func searchEngine(for zoneID: String) -> RAGEngine? {
        referenceRegistry.engine(for: zoneID) ?? zoneEngines[zoneID]
    }

    /// source 命中分区名/id 时视为「定向到该分区」。多库各模式共用，避免
    /// 同样的 source 在 decision 模式被误当文档名子串过滤。
    static func targetedZoneID(for source: String?, zones: [KnowledgeZone]) -> String? {
        guard let s = source else { return nil }
        return zones.first { $0.id == s || $0.name == s }?.id
    }

    /// 多分区联合检索：并行检索所有挂载分区，RRF 融合后返回单一 outcome。
    /// 只挂一个分区（或无多分区配置）时直接走该 engine，保持既有行为。
    public func multiZoneSearch(query: String, topK: Int,
                                source: String? = nil) async throws -> RAGRetrievalOutcome {
        let zones = allSearchZones()
        // source 语义：若 source 命中某分区名/id，视为「定向到该分区」；
        // 否则视为单库文档名过滤（与联合检索冲突）予以忽略，改查全部分区。
        // 必须在单分区早退之前解析，否则单库路径会把分区名当文档名过滤。
        let targetedZoneID = Self.targetedZoneID(for: source, zones: zones)
        let effectiveSource: String? = targetedZoneID == nil ? source : nil
        let searchZones = targetedZoneID.map { id in zones.filter { $0.id == id } } ?? zones
        guard zones.count > 1 else {
            if let only = zones.first, let engine = searchEngine(for: only.id) {
                return try await engine.searchWithCitations(query: query,
                                                            topK: topK, source: effectiveSource)
            }
            return try await ragEngine.searchWithCitations(query: query,
                                                           topK: topK, source: effectiveSource)
        }
        // wiki 模式：逐分区查各自的词条索引（FTS bm25 很轻，无需选库探查），
        // 跨库按分数合并，top-1 全文进上下文、其余给索引摘要。
        // 只查 wiki.db 已存在的分区：构建统一写默认分区（见 buildKnowledgeWiki），
        // 未构建分区的词条索引恒空，逐库查询是无效功；全部未构建或用户显式
        // 定向分区时不过滤——零命中路径会透传「尚未构建」指引。
        if config.isWikiMode {
            // 查所有分区：wiki 词条轨按设计只在默认库（见 buildKnowledgeWiki），
            // 但原文切片 FTS 轨读各分区自己的 index.sqlite——若按 wiki.db 是否
            // 存在过滤，非默认分区因其 wiki.db 从未创建会被整体跳过，连同它们
            // 的原文 FTS 命中一起丢失。空 wiki 库的 FTS 查询很轻，直接查全部分区。
            let wikiZones = searchZones
            let wikiStarted = Date()
            let results = await withTaskGroup(
                of: (String, String, RAGRetrievalOutcome)?.self) { group in
                for zone in wikiZones {
                    guard let engine = searchEngine(for: zone.id) else { continue }
                    group.addTask {
                        do {
                            let outcome = try await engine.searchWithCitations(
                                query: query, topK: topK, source: effectiveSource)
                            return (zone.id, zone.name, outcome)
                        } catch {
                            AgentLog.warning("[multi-zone] 分区 \(zone.name) wiki 检索失败："
                                + error.localizedDescription)
                            return nil
                        }
                    }
                }
                var collected: [(String, String, RAGRetrievalOutcome)] = []
                for await r in group { if let r { collected.append(r) } }
                return collected
            }
            // 展平引用（id 加 zoneID + 轨道前缀防跨库冲突）。wiki 双轨检索后
            // 每个分区都有「wiki top3 + 原文 top3 + 词条来源切片」共多条气泡，
            // 这里按分区收集**全部**气泡，不再按 score 截断到 topK——截断会丢掉
            // 用户要求展示的来源切片。上下文沿用每分区 engine 已组装好的双轨
            // context（含 wiki top1、原文 top1、核心观点句）。
            var citations: [RAGCitation] = []
            var contextSections: [String] = []
            var seenCitationIDs = Set<String>()
            // 按分区最高分排序，消除 task group 完成顺序带来的不稳定；
            // 每个分区 context 限 8000 字符，避免 N 个分区拼起来把 30k 预算
            // 一次吃光（内核 L1 会把超长工具结果整段裁掉，排在后面的分区
            // 连同核心观点句会静默丢失）。
            let ordered = results.sorted { lhs, rhs in
                if lhs.2.maxScore == rhs.2.maxScore { return lhs.1 < rhs.1 }
                return lhs.2.maxScore > rhs.2.maxScore
            }
            for (zoneID, zoneName, outcome) in ordered {
                guard !outcome.citations.isEmpty else { continue }
                let zoneContext = String(outcome.context.prefix(8_000))
                contextSections.append("""
                【分区：\(zoneName)】
                \(zoneContext)
                """)
                for c in outcome.citations {
                    let id = "\(zoneID)|\(c.id)"
                    guard seenCitationIDs.insert(id).inserted else { continue }
                    citations.append(RAGCitation(
                        id: id, rank: citations.count + 1,
                        source: c.source, heading: c.heading, text: c.text,
                        score: c.score, isPrimary: c.isPrimary))
                }
            }
            guard !citations.isEmpty else {
                // 全部零命中：透传首个分区的提示文案（含未构建指引）。
                let hint = results.first?.2.context ?? "（wiki 检索无命中）"
                return RAGRetrievalOutcome(context: hint, citations: [])
            }
            AgentLog.info("[multi-zone] wiki 联合检索：\(results.count) 分区命中 "
                + "\(citations.count) 条气泡，总耗时 \(Int(Date().timeIntervalSince(wikiStarted) * 1000))ms")
            return RAGRetrievalOutcome(
                context: contextSections.joined(separator: "\n\n---\n\n"),
                citations: citations,
                maxScore: results.map { $0.2.maxScore }.max() ?? 1.0,
                relevanceConfirmed: results.contains { $0.2.relevanceConfirmed })
        }
        let started = Date()
        // 前置选库：轻量 FTS 探查，零命中的无关库直接跳过（用户显式定向时不过滤）。
        // 若全部零命中则保守查全部，避免分词差异导致漏检。
        var selectedZones = searchZones
        if targetedZoneID == nil {
            let hits = Dictionary(uniqueKeysWithValues: searchZones.map { zone in
                (zone.id, (searchEngine(for: zone.id)?.probeRelevance(query: query) ?? 0) > 0)
            })
            let probed = searchZones.filter { hits[$0.id] == true }
            if !probed.isEmpty { selectedZones = probed }
            let probeDesc = searchZones.map { z in
                z.name + "=" + (hits[z.id] == true ? "命中" : "跳过")
            }.joined(separator: ", ")
            let fallbackNote = probed.isEmpty ? "（全部零命中，保守查全部）" : ""
            AgentLog.info("[multi-zone] 选库探查：\(probeDesc)\(fallbackNote)")
        }
        AgentLog.info("[multi-zone] 联合检索开始 query=\(query.prefix(60)) topK=\(topK) "
            + "实际检索分区=\(selectedZones.map(\.name).joined(separator: "、"))"
            + (source != nil ? " source=\(source!)（\(targetedZoneID == nil ? "文档过滤已忽略" : "定向分区")）" : ""))
        // 判定模式选库：用判定模型决定去哪些库（对全部 searchZones 判定，
        // 不先经过 FTS 过滤，避免词法漏检的库进不了判定候选）。失败则沿用 FTS 结果。
        if config.multiZoneUseDecisionJudge, targetedZoneID == nil,
           let scorer = try? ragEngine.sharedDecisionScorer() {
            do {
                let budget = config.ragQueryTimeoutSeconds == 0
                    ? Double.greatestFiniteMagnitude : max(30, config.ragQueryTimeoutSeconds * 3)
                let descriptions = searchZones.map { z in
                    "知识分区【\(z.name)】：" +
                        ((try? searchEngine(for: z.id)?.listDocuments(limit: 6).names) ?? []).joined(separator: "、")
                }
                let scores = try await RAGEngine.withTimeout(budget) {
                    try await scorer.score(query: "用户问句：\(query)", passages: descriptions,
                                           coreSentenceCount: 3, useCoreSentences: false,
                                           progress: nil)
                }
                let ranked = zip(searchZones, scores).sorted { $0.1 > $1.1 }
                let pickCount = min(max(1, config.decisionTopN), ranked.count)
                let picked = ranked.prefix(pickCount).map(\.0)
                if !picked.isEmpty { selectedZones = picked }
                // 日志用判定名次对应的分区与分数，避免张冠李戴（M2）。
                let desc = ranked.prefix(pickCount).map { pair in
                    pair.0.name + "=" + String(format: "%.3f", pair.1)
                }.joined(separator: ", ")
                AgentLog.info("[multi-zone] 判定选库：\(desc)")
                DecisionScoreLog.ranked(
                    label: "zone_select", names: searchZones.map(\.name), scores: scores,
                    picked: picked.map(\.name).joined(separator: ","),
                    question: query,
                    extra: "topN=\(config.decisionTopN) 无及格线(按分数排序)")
            } catch {
                AgentLog.warning("[multi-zone] 判定选库失败，沿用 FTS 选库：\(error.localizedDescription)")
            }
        }

        let isColbert = config.colbertReaderEnabled
        // 每库「只粗筛 10 条」（向量=coarseSearch / 极速=coarseCandidates），
        // 返回带 zoneID 与库内原始 id 的中间候选，供跨库统一 RRF 融合。
        let coarsePerZone = 10
        let groups: [MultiZoneRetrieval.CandidateGroup] = await withTaskGroup(
            of: MultiZoneRetrieval.CandidateGroup?.self) { group in
            for zone in selectedZones {
                guard let engine = searchEngine(for: zone.id) else { continue }
                group.addTask {
                    do {
                        var candidates: [MultiZoneRetrieval.ZoneCandidate] = []
                        if isColbert {
                            let coarse = await engine.colbertCoarse(query: query,
                                                                    coarse: coarsePerZone,
                                                                    source: effectiveSource)
                            candidates = coarse.map {
                                MultiZoneRetrieval.ZoneCandidate(
                                    zoneID: zone.id, zoneName: zone.name, localID: $0.docID,
                                    text: $0.content, source: $0.source, heading: $0.title,
                                    rrfScore: $0.rrf, baseScore: $0.rrf)
                            }
                        } else {
                            let hits = try await engine.coarseSearch(query: query,
                                                                     topK: coarsePerZone,
                                                                     source: effectiveSource)
                            candidates = hits.map { h in
                                MultiZoneRetrieval.ZoneCandidate(
                                    zoneID: zone.id, zoneName: zone.name,
                                    localID: String(h.rowID), text: h.text,
                                    source: h.source, heading: h.heading,
                                    rrfScore: h.rrfScore ?? h.score,
                                    baseScore: h.vectorScore ?? h.ftsScore ?? h.score)
                            }
                        }
                        AgentLog.info("[multi-zone] 分区 \(zone.name) 粗筛 \(candidates.count) 条")
                        return MultiZoneRetrieval.CandidateGroup(zoneID: zone.id,
                                                                 zoneName: zone.name,
                                                                 candidates: candidates)
                    } catch {
                        AgentLog.warning("[multi-zone] 分区 \(zone.name) 粗筛失败："
                            + error.localizedDescription)
                        return nil
                    }
                }
            }
            var collected: [MultiZoneRetrieval.CandidateGroup] = []
            for await g in group { if let g { collected.append(g) } }
            return collected
        }
        let validGroups = groups.filter { !$0.candidates.isEmpty }
        guard !validGroups.isEmpty else {
            AgentLog.warning("[multi-zone] 所有分区均无有效粗筛候选，降级为默认库检索")
            return try await ragEngine.searchWithCitations(query: query, topK: topK,
                                                           source: effectiveSource)
        }
        let fused10 = Array(MultiZoneRetrieval.fuseCandidates(validGroups,
                                                               topK: 10,
                                                               rrfK: config.ragRRFK).prefix(10))
        AgentLog.info("[multi-zone] 跨库 RRF 融合：\(groups.count) 分区 → \(fused10.count) 条候选，"
            + "总耗时 \(Int(Date().timeIntervalSince(started) * 1000))ms")
        guard !fused10.isEmpty else {
            return RAGRetrievalOutcome(context: "（知识库中未找到相关内容）", citations: [])
        }

        // 汇总阶段：判定模式开启时用判定模型对候选核心句打分取 topN；
        // 否则沿用各库原精排（向量 reranker 一次性；极速 MaxSim 按库路由）。
        var citations: [RAGCitation] = []
        var usedDecision = false
        if config.multiZoneUseDecisionJudge,
           let scorer = try? ragEngine.sharedDecisionScorer() {
            do {
                let budget = config.ragQueryTimeoutSeconds == 0
                    ? Double.greatestFiniteMagnitude : max(30, config.ragQueryTimeoutSeconds * 3)
                let passages = fused10.map { $0.text.isEmpty ? "（该分区无正文）" : $0.text }
                let scores = try await RAGEngine.withTimeout(budget) {
                    try await scorer.score(query: query, passages: passages,
                                           coreSentenceCount: self.config.decisionCoreSentenceCount,
                                           useCoreSentences: self.config.decisionUseCoreSentences,
                                           progress: nil)
                }
                // topK（工具契约）与 decisionTopN 取较小，尊重调用方的气泡数量。
                let n = max(1, min(topK, config.decisionTopN, fused10.count))
                let ranked = zip(fused10.indices, scores)
                    .sorted { $0.1 > $1.1 ? true : ($0.1 == $1.1 && $0.0 < $1.0) }
                    .prefix(n)
                citations = ranked.enumerated().map { i, pair in
                    let c = fused10[pair.0]
                    return RAGCitation(id: "\(c.zoneID)|\(c.localID)", rank: i + 1,
                                source: c.source.isEmpty ? c.zoneName : (c.source as NSString).lastPathComponent,
                                heading: c.heading, text: passages[pair.0],
                                score: pair.1, isPrimary: i == 0)
                }
                usedDecision = true
                DecisionScoreLog.ranked(
                    label: "zone_fusion_decision",
                    names: fused10.map { $0.zoneName + "/" + ($0.source as NSString).lastPathComponent },
                    scores: scores, question: query,
                    extra: "取 Top\(n)/\(fused10.count) 无及格线(按分数排序)")
                AgentLog.info("[multi-zone] 判定模式汇总：\(citations.count) 条，"
                    + "耗时 \(Int(Date().timeIntervalSince(started) * 1000))ms")
            } catch {
                AgentLog.warning("[multi-zone] 判定汇总失败，降级到原精排：\(error.localizedDescription)")
            }
        }
        if !usedDecision {
            citations = isColbert
                ? try await colbertFusedRerank(fused10, query: query, topK: topK)
                : try await vectorFusedRerank(fused10, query: query, topK: topK)
        }
        // 移除判定模型的二元相关过滤：弱模型容易把召回的全部切片判成不相关，
        // 让明明命中的材料整个丢掉。改为 top-1 原文直入、其余合并后做一次
        // 核心观点句提取压缩；判定汇总模式仍沿用原来的 top-1 上下文。
        if !usedDecision {
            let outcome = RAGRetrievalOutcome(
                context: try compressedRAGContext(citations, query: query,
                                                  isCancelled: { Task.isCancelled }),
                citations: citations,
                maxScore: citations.map(\.score).max() ?? 0,
                // 极速模式的完成度只认「判定确认」；二元过滤移除后，有精排
                // 命中即视为材料已就位（与决策模式的 BM25 命中口径一致）。
                relevanceConfirmed: isColbert && !citations.isEmpty)
            return await ragEngine.mergedWithKnowledgeGraph(outcome, query: query,
                                                             source: effectiveSource)
        }
        // 判定汇总的候选已经过判定模型打分，有命中即材料就位。
        let outcome = RAGRetrievalOutcome(context: MultiZoneRetrieval.primaryContext(citations),
                                          citations: citations,
                                          maxScore: citations.map(\.score).max() ?? 0,
                                          relevanceConfirmed: !citations.isEmpty)
        // 统一图谱（跨分区聚合抽取）融合：仅增强 context，不改变融合后的跨库 citations。
        return await ragEngine.mergedWithKnowledgeGraph(outcome, query: query,
                                                         source: effectiveSource)
    }

    /// 融合后送出的气泡条数：工具 topK 与面板重排 TopN 取小，至少 1。
    private func multiZoneResultCount(topK: Int) -> Int {
        max(1, min(topK, max(1, config.ragRerankTopN)))
    }

    /// 向量模式融合后精排：reranker 共享无状态，对全部候选文本一次性打分取 topK。
    private func vectorFusedRerank(_ fused: [MultiZoneRetrieval.ZoneCandidate],
                                    query: String, topK: Int) async throws -> [RAGCitation] {
        let hits = fused.map { c in
            SearchHit(rowID: Int64(c.localID) ?? 0, text: c.text, source: c.source,
                      chunkIndex: 0, heading: c.heading, score: c.baseScore,
                      vectorScore: nil, ftsScore: nil, rrfScore: c.rrfScore, binaryScore: nil)
        }
        let reranked = await ragEngine.rerankHits(query: query, hits: hits, topK: topK)
        return reranked.prefix(multiZoneResultCount(topK: topK)).enumerated().map { i, item in
            // 用精排保留的原始索引映射回跨库候选，避免按 text 反查导致重复正文串台。
            let c = fused[item.originalIndex]
            let h = item.hit
            return RAGCitation(id: "\(c.zoneID)|\(c.localID)", rank: i + 1,
                               source: h.source.isEmpty ? c.zoneName : (h.source as NSString).lastPathComponent,
                               heading: h.heading, text: h.text, score: h.score, isPrimary: i == 0)
        }
    }

    /// 极速模式融合后精排：按 zoneID 把候选路由回各库做 MaxSim，合并取 topK。
    private func colbertFusedRerank(_ fused: [MultiZoneRetrieval.ZoneCandidate],
                                     query: String, topK: Int) async throws -> [RAGCitation] {
        struct Scored { let c: MultiZoneRetrieval.ZoneCandidate; let score: Double; let text: String }
        var scored: [Scored] = []
        let byZone = Dictionary(grouping: fused, by: \.zoneID)
        for (zoneID, group) in byZone {
            guard let engine = searchEngine(for: zoneID) else {
                scored += group.map { Scored(c: $0, score: $0.baseScore, text: $0.text) }
                continue
            }
            do {
                let hits = await engine.colbertRerank(query: query, docIDs: group.map(\.localID))
                guard !hits.isEmpty else {
                    AgentLog.warning("[multi-zone] 极速精排空结果 zone=\(zoneID)，用粗筛分兜底")
                    scored += group.map { Scored(c: $0, score: $0.baseScore, text: $0.text) }
                    continue
                }
                let scoreByID = Dictionary(uniqueKeysWithValues: hits.map { ($0.docID, $0.score) })
                let textByID = Dictionary(uniqueKeysWithValues: hits.map { ($0.docID, $0.content) })
                for c in group {
                    // 未回填残差/精排失败会给 0 分，此时回退粗筛分避免排位丢失。
                    let s = scoreByID[c.localID] ?? 0
                    let finalScore = s > 0 ? s : c.baseScore
                    scored.append(Scored(c: c, score: finalScore,
                                         text: textByID[c.localID] ?? c.text))
                }
            } catch {
                AgentLog.warning("[multi-zone] 极速精排失败 zone=\(zoneID)：\(error.localizedDescription)")
                scored += group.map { Scored(c: $0, score: $0.baseScore, text: $0.text) }
            }
        }
        let top = scored.sorted { $0.score > $1.score }.prefix(multiZoneResultCount(topK: topK))
        return top.enumerated().map { i, s in
            RAGCitation(id: "\(s.c.zoneID)|\(s.c.localID)", rank: i + 1,
                        source: s.c.source.isEmpty ? s.c.zoneName : (s.c.source as NSString).lastPathComponent,
                        heading: s.c.heading, text: s.text, score: s.score, isPrimary: i == 0)
        }
    }

    /// 决策模式多分区检索：两次判定。
    /// ① 依据对话状态+问句判定从哪些知识分区检索；② 各分区 FTS 粗筛 50 →
    /// 按判定分加权 RRF 融合取前 20 → 判定模型按核心句评判 → 取 Top3。
    public func decisionMultiZoneSearch(query: String, topK: Int,
                                        source: String? = nil) async throws -> RAGRetrievalOutcome {
        let zones = allSearchZones()
        // 与 multiZoneSearch 同语义：source 命中分区名/id 时定向到该分区，
        // 不再把分区名当文档名子串过滤（否则必然零命中）。
        let targetedZoneID = Self.targetedZoneID(for: source, zones: zones)
        let effectiveSource: String? = targetedZoneID == nil ? source : nil
        let searchZones = targetedZoneID.map { id in zones.filter { $0.id == id } } ?? zones
        guard zones.count > 1 else {
            if let only = zones.first, let engine = searchEngine(for: only.id) {
                return try await engine.searchWithCitations(query: query, topK: topK,
                                                            source: effectiveSource)
            }
            return try await ragEngine.searchWithCitations(query: query, topK: topK,
                                                           source: effectiveSource)
        }
        let started = Date()
        AgentLog.info("[decision-multi] 两次判定联合检索开始 query=\(query.prefix(60)) "
            + "检索分区=\(searchZones.map(\.name).joined(separator: "、"))"
            + (targetedZoneID == nil ? "" : "（source 定向）"))
        guard let scorer = try? ragEngine.sharedDecisionScorer() else {
            // 判定模型不可用：降级为普通多分区联合检索。
            AgentLog.warning("[decision-multi] 判定模型不可用，降级为普通多库联合检索")
            return try await multiZoneSearch(query: query, topK: topK, source: source)
        }
        // 对话状态：最近一条用户输入 + 当前问句。
        let stateText = "用户问句：\(query)"
        // ① 第一次判定：为每个分区构造「领域名 + 代表文档名」描述，模型打分选库。
        let zoneDescriptions = searchZones.map { zone -> String in
            let docs = (try? searchEngine(for: zone.id)?.listDocuments(limit: 8).names) ?? []
            return "知识分区【\(zone.name)】：代表文档 \(docs.joined(separator: "、"))"
        }
        if Task.isCancelled { throw CancellationError() }
        // 与单库 decisionSearch 一致的墙钟预算，避免模型 forward 卡住拖垮整轮。
        let timeout = config.ragQueryTimeoutSeconds
        let budget = timeout == 0 ? Double.greatestFiniteMagnitude : max(30, timeout * 3)
        let zoneScores = try await RAGEngine.withTimeout(budget) {
            try await scorer.score(query: stateText, passages: zoneDescriptions,
                                   coreSentenceCount: 3, useCoreSentences: false,
                                   progress: nil)
        }
        AgentLog.info("[decision-multi] ①选库判定完成：\(zip(searchZones, zoneScores).map { "\($0.0.name)=\(String(format: "%.3f", $0.1))" }.joined(separator: ", "))")
        DecisionScoreLog.ranked(
            label: "zone_select_strict", names: searchZones.map(\.name), scores: zoneScores,
            threshold: 0.4, question: query,
            extra: "及格线=0.40 保底至少选2库")
        var selected: [(zone: KnowledgeZone, weight: Double)] = []
        for (i, zone) in searchZones.enumerated() {
            let s = i < zoneScores.count ? zoneScores[i] : 0
            if s >= 0.4 { selected.append((zone, s)) }
        }
        // 只选中 0/1 个分区时保底扩展到得分最高的 2 个：多分区场景应体现
        // 「联合检索」，避免判定阈值把范围收窄成单库（看起来像没启用多库）。
        // 定向单库时不做此扩展，否则会把未定向的分区拉进来。
        let rankedZones = searchZones.enumerated().sorted { i, j in
            let si = i.offset < zoneScores.count ? zoneScores[i.offset] : 0
            let sj = j.offset < zoneScores.count ? zoneScores[j.offset] : 0
            return si > sj
        }
        if selected.count < 2, rankedZones.count > 1 {
            var seen = Set(selected.map { $0.zone.id })
            for candidate in rankedZones where seen.count < 2 {
                if seen.contains(candidate.element.id) { continue }
                let own = candidate.offset < zoneScores.count ? zoneScores[candidate.offset] : 0
                selected.append((candidate.element, max(0.01, own)))
                seen.insert(candidate.element.id)
            }
        }
        if selected.isEmpty {
            // 全不达标时保守选全部（避免漏检），权重用各分区自己的判定分+0.01。
            selected = searchZones.enumerated().map { i, zone in
                let own = i < zoneScores.count ? zoneScores[i] : 0
                return (zone, own + 0.01)
            }
        }
        AgentLog.info("[decision-multi] 选库 \(selected.map { "\($0.zone.name):\($0.weight)" }.joined(separator: ","))")

        // ② 各选中分区 FTS 粗筛 50。
        let perZone = config.decisionCoarseCandidates
        let coarseResults: [(zone: KnowledgeZone, weight: Double, hits: [SearchHit])] =
            selected.compactMap { item in
                guard let engine = searchEngine(for: item.zone.id) else { return nil }
                let hits = (try? engine.decisionCoarseFTS(query: query, topK: perZone,
                                                          source: effectiveSource)) ?? []
                return hits.isEmpty ? nil : (item.zone, item.weight, hits)
            }
        AgentLog.info("[decision-multi] ②粗筛：\(coarseResults.map { "\($0.zone.name)=\($0.hits.count)" }.joined(separator: ", "))")
        guard !coarseResults.isEmpty else {
            return RAGRetrievalOutcome(context: "（知识库中未找到相关内容）", citations: [])
        }
        // 加权 RRF 融合取前 20。
        let zoneResults = coarseResults.map { item in
            MultiZoneRetrieval.ZoneResult(
                zoneID: item.zone.id,
                zoneName: item.zone.name,
                citations: item.hits.prefix(perZone).map { hit in
                    RAGCitation(id: "\(item.zone.id):\(hit.rowID)", rank: 0,
                                source: (hit.source as NSString).lastPathComponent,
                                heading: hit.heading, text: hit.text,
                                score: hit.score, isPrimary: false)
                },
                weight: item.weight)
        }
        let fused20 = Array(MultiZoneRetrieval.fuse(zoneResults,
                                                     topK: max(20, topK),
                                                     rrfK: config.ragRRFK).prefix(20))
        guard !fused20.isEmpty else {
            return RAGRetrievalOutcome(context: "（知识库中未找到相关内容）", citations: [])
        }
        AgentLog.info("[decision-multi] ③加权 RRF 融合：\(fused20.count) 条候选进入判定")
        // ③ 第二次判定：按核心句评判 20 个候选，取 Top3（或 decisionTopN）。
        if Task.isCancelled { throw CancellationError() }
        let scoreStarted = Date()
        let passages = fused20.map(\.text)
        let scores = try await RAGEngine.withTimeout(budget) {
            try await scorer.score(query: query, passages: passages,
                                   coreSentenceCount: self.config.decisionCoreSentenceCount,
                                   useCoreSentences: self.config.decisionUseCoreSentences,
                                   progress: nil)
        }
        DecisionScoreLog.ranked(
            label: "zone_core_decision",
            names: fused20.map { ($0.source as NSString).lastPathComponent },
            scores: scores, question: query,
            extra: "取 Top\(max(1, min(config.decisionTopN, fused20.count))) 无及格线(按分数排序)")
        AgentLog.info("[decision-multi] ④核心句判定完成 \(scores.count) 条，"
            + "耗时 \(Int(Date().timeIntervalSince(scoreStarted) * 1000))ms")
        let n = max(1, min(config.decisionTopN, fused20.count))
        let ranked = zip(fused20, scores).sorted { $0.1 > $1.1 }.prefix(n)
        let citations = ranked.enumerated().map { index, pair in
            var c = pair.0
            c.rank = index + 1
            c.score = pair.1
            c.isPrimary = index == 0
            return c
        }
        AgentLog.info("[decision-multi] 完成：返回 Top\(citations.count) "
            + "\(citations.map { "\($0.source):\(String(format: "%.3f", $0.score))" }.joined(separator: ", "))，"
            + "总耗时 \(Int(Date().timeIntervalSince(started) * 1000))ms")
        // decision 召回本身即按判定分过滤，有命中即材料就位。
        let outcome = RAGRetrievalOutcome(context: MultiZoneRetrieval.primaryContext(citations),
                                          citations: citations,
                                          maxScore: citations.map(\.score).max() ?? 0,
                                          relevanceConfirmed: !citations.isEmpty)
        // 跨分区判定模式同样融合统一图谱上下文。
        return await ragEngine.mergedWithKnowledgeGraph(outcome, query: query,
                                                         source: effectiveSource)
    }

    /// `closeLLM=false` 供 RSI 探针等共享主 LLM 的旁路 Agent 使用：
    /// 只释放本实例独占资源（工具/MCP/RAG），不卸载与主会话共享的模型。
    public func close(closeLLM: Bool = true) {
        takeBackgroundTask()?.cancel()
        mcpTaskLock.lock()
        mcpClosed = true
        mcpTaskGeneration += 1
        mcpConnectTask?.cancel()
        mcpConnectTask = nil
        mcpTaskLock.unlock()
        tools.close()
        for client in mcpClients { client.shutdown() }
        mcpClients.removeAll()
        skillRetriever.close()
        ragEngine.close()
        // 额外分区 engine 也要关闭；跳过 ragEngine 本身避免重复 close。
        for engine in zoneEngines.values where engine !== ragEngine { engine.close() }
        referenceRegistry.closeAll()
        GraphMemoryStore.flushShared()
        GraphMemoryStore.releaseShared(workspace: config.workspace)
        if closeLLM {
            (llm as? ClosableLLMService)?.close()
            if let auxLLM, auxLLM !== llm {
                (auxLLM as? ClosableLLMService)?.close()
            }
        }
    }

    /// 退出应用前的有序收尾：等待后台任务与 GPU 工作真正结束，再释放模型。
    ///
    /// `close()` 只是发起卸载；若进程紧跟着退出，MLX 仍在执行的 asyncEval
    /// 会与进程退出时销毁 command encoder 并发，触发 Metal 断言 / SIGSEGV。
    public func shutdownForTermination() async {
        if let background = takeBackgroundTask() {
            background.cancel()
            // 退出流程也不能被不响应取消的辅助模型无限拖住。
            let exited = await Self.waitForTaskExit(background,
                                                   timeoutNanos: 4_000_000_000)
            if !exited {
                AgentLog.warning("[background] 退出时后台任务 4s 未结束，继续卸载模型")
            }
        }
        mcpTaskLock.lock()
        mcpClosed = true
        mcpTaskGeneration += 1
        mcpConnectTask?.cancel()
        mcpConnectTask = nil
        mcpTaskLock.unlock()
        tools.close()
        for client in mcpClients { client.shutdown() }
        mcpClients.removeAll()
        skillRetriever.close()
        ragEngine.close()
        for engine in zoneEngines.values where engine !== ragEngine { engine.close() }
        referenceRegistry.closeAll()
        if let service = llm as? AsyncUnloadableLLMService {
            await service.unloadAndWait()
        } else {
            (llm as? ClosableLLMService)?.close()
        }
        if let auxLLM, auxLLM !== llm {
            if let service = auxLLM as? AsyncUnloadableLLMService {
                await service.unloadAndWait()
            } else {
                (auxLLM as? ClosableLLMService)?.close()
            }
        }
        GraphMemoryStore.flushShared()
        GraphMemoryStore.releaseShared(workspace: config.workspace)
    }

    /// 卸载辅助模型，保留主模型与当前会话。
    public func unloadAuxLLM() {
        (auxLLM as? ClosableLLMService)?.close()
        auxLLM = nil
    }

    public func switchLLM(_ newLLM: LLMService) {
        if llm !== newLLM {
            (llm as? ClosableLLMService)?.close()
        }
        llm = newLLM
        cachedDynamicContext = nil
        // 换模型会丢弃 KV cache，下一轮必须全量 prefill 整个历史。
        // 若历史较长（多次工具调用后轻松上万 token），弱模型首字节会到 40~80 秒。
        // 这里按回水线折叠历史为摘要（保留最近 2 轮原文 + <earlier_context>），
        // 既保留紧邻上下文又把首轮 prefill 压到最小；摘要行不调 LLM。
        if session.turns.count > 4 {
            let folded = session.foldToRewatermark(targetRatio: 0.35, keepingRecent: 2)
            log("[context] 换模型后折叠历史 \(folded.count) 轮为摘要，"
                + "保留最近 2 轮（避免首轮全量 prefill 历史）")
        }
        invalidateKVCache()
    }

    public func invalidateKVCache() {
        // 本地后端持有跨轮 KV cache；历史被折叠/回滚或换模型时丢弃。
        (llm as? KVCacheInvalidating)?.invalidateKVCache()
    }

    // MARK: 会话快照（显式 API；默认不自动恢复，启动行为与响应速度不变）

    public var sessionSnapshotURL: URL {
        URL(fileURLWithPath: (config.workspace as NSString)
            .appendingPathComponent("memory/sessions/current.json"))
    }

    /// 显式保存当前会话。开关关闭时不写盘（返回 nil）。
    @discardableResult
    public func saveSessionSnapshot() throws -> URL? {
        guard config.sessionSnapshotEnabled else { return nil }
        let url = sessionSnapshotURL
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        let data = try JSONEncoder().encode(session.makeSnapshot())
        try data.write(to: url, options: .atomic)
        return url
    }

    /// 显式恢复会话。历史替换后必须失效 KV（一次性全量 prefill），
    /// 因此只在用户主动调用时发生，不在启动时自动执行。
    @discardableResult
    public func restoreSessionSnapshot() throws -> Bool {
        guard config.sessionSnapshotEnabled else { return false }
        let url = sessionSnapshotURL
        guard FileManager.default.fileExists(atPath: url.path) else { return false }
        let data = try Data(contentsOf: url)
        let snapshot = try JSONDecoder().decode(SessionSnapshot.self, from: data)
        guard session.restore(from: snapshot) else { return false }
        // 仅当历史确实被替换时才失效 KV：版本不符/空快照不应触发全量 prefill。
        invalidateKVCache()
        return true
    }

    public func reloadRAG() {
        ragEngine.invalidateStatusCache()
        ragEngine.reload()
    }

    public func history() -> [ChatMessage] {
        session.buildMessages(systemPrompt: systemPrompt())
    }

    /// 聚合所有挂载知识分区的图谱抽取源切片（含极速模式的 colbert.db）。
    /// id 与 source 加 zone 前缀，避免跨库同名切片/来源冲突；统一喂给默认库的图谱
    /// 构建，实现多分区知识在一个图谱里融合。
    public func allZonesKnowledgeGraphSourceChunks() -> [KnowledgeGraphStore.ChunkListItem] {
        var out: [KnowledgeGraphStore.ChunkListItem] = []
        var seen = Set<String>()
        for zone in config.mountedZones {
            guard let engine = searchEngine(for: zone.id) else { continue }
            for chunk in engine.knowledgeGraphSourceChunks() {
                let taggedID = "\(zone.id)|\(chunk.id)"
                guard seen.insert(taggedID).inserted else { continue }
                out.append(KnowledgeGraphStore.ChunkListItem(
                    id: taggedID, text: chunk.text,
                    source: "\(zone.name)/\(chunk.source)", heading: chunk.heading))
            }
        }
        return out
    }

    /// 聚合所有挂载分区的「第一阶段初稿」输入：每文件的目录/章节摘要/全书摘要
    /// 合成切片。id/source 加 zone 前缀，与切片轨同契约；喂给 buildKnowledgeWiki
    /// (stage: .draft) 快速产出可用初稿。
    public func allZonesWikiDraftChunks() -> [KnowledgeGraphStore.ChunkListItem] {
        var out: [KnowledgeGraphStore.ChunkListItem] = []
        var seen = Set<String>()
        for zone in config.mountedZones {
            guard let engine = searchEngine(for: zone.id) else { continue }
            for chunk in engine.wikiDraftChunks() {
                let taggedID = "\(zone.id)|\(chunk.id)"
                guard seen.insert(taggedID).inserted else { continue }
                out.append(KnowledgeGraphStore.ChunkListItem(
                    id: taggedID, text: chunk.text,
                    source: "\(zone.name)/\(chunk.source)", heading: chunk.heading))
            }
        }
        return out
    }

    /// 各挂载分区的文档目录树（仅章节标题），键与 allZonesKnowledgeGraphSourceChunks
    /// 的改写来源名（分区名/文档名）一致，供 wiki 构建批次随批下发。
    public func allZonesWikiDocOutlines() -> [String: String] {
        var out: [String: String] = [:]
        for zone in config.mountedZones {
            guard let engine = searchEngine(for: zone.id) else { continue }
            for (docName, outline) in engine.wikiDocOutlines() {
                out["\(zone.name)/\(docName)"] = outline
            }
        }
        return out
    }

    /// 聚合所有挂载分区的待提取热点来源，source 加 zone 名前缀，与构建期
    /// `allZonesKnowledgeGraphSourceChunks`（`分区名/绝对路径`）同格式，供
    /// 第二阶段按热点优先筛选切片。按命中热度已在各引擎内排序，这里再去重。
    /// 热点 source 的跨库标记格式：`zoneID|zoneName/原始source`。
    /// - zoneID 唯一（source 哈希），用于 mark 时精确定位引擎，避免同名分区串标；
    /// - zoneName 段保留，供构建期与 chunk.source（`zoneName/绝对路径`）匹配。
    public func allZonesPendingWikiHotSources(limit: Int = 64) -> [String] {
        var out: [String] = []
        var seen = Set<String>()
        for zone in config.mountedZones {
            guard let engine = searchEngine(for: zone.id) else { continue }
            for source in engine.pendingWikiHotSources(limit: limit) {
                // 各 zone 库里记录的 source 可能已带本分区名前缀（构建期词条
                // 溯源的 "zoneName/相对路径"），先剥掉再统一加一次，避免双前缀
                // 导致热点过滤时路径对不上。
                var raw = source
                let namePrefix = zone.name + "/"
                if raw.hasPrefix(namePrefix) { raw = String(raw.dropFirst(namePrefix.count)) }
                let tagged = "\(zone.id)|\(zone.name)/\(raw)"
                if seen.insert(tagged).inserted { out.append(tagged) }
            }
        }
        return out
    }

    /// 热点 pass 处理完后，跨分区把这些 source 标记为已提取。
    /// 按 `zoneID|` 段精确找到分区引擎，再剥掉该分区的 `zoneName/` 还原为
    /// 检索期原始 source 记账——不依赖 zone.name 唯一，避免同名分区串标。
    public func markWikiHotExtracted(_ taggedSources: [String]) {
        // zoneID → 该分区引擎（精确，不受同名影响）
        var enginesByID: [String: RAGEngine] = [:]
        for zone in config.mountedZones {
            if let engine = zoneEngines[zone.id] { enginesByID[zone.id] = engine }
        }
        var rawByZone: [String: [String]] = [:]
        for tagged in taggedSources {
            guard let bar = tagged.firstIndex(of: "|") else { continue }
            let zoneID = String(tagged[..<bar])
            let rest = String(tagged[tagged.index(after: bar)...])  // "zoneName/原始source"
            guard let zone = config.mountedZones.first(where: { $0.id == zoneID }),
                  let slash = rest.firstIndex(of: "/") else { continue }
            let namePrefix = String(rest[..<slash])  // zoneName（此分区记录时的名字）
            let raw = String(rest[rest.index(after: slash)...])
            guard namePrefix == zone.name else { continue }
            // 同一文档在库里有两种记账 key：原文轨裸路径 raw、词条轨带分区名前缀
            // （构建期溯源格式）。两种都 mark（不存在则 UPDATE 空转），保证清干净。
            rawByZone[zoneID, default: []].append(raw)
            rawByZone[zoneID, default: []].append(namePrefix + "/" + raw)
        }
        for (zoneID, raw) in rawByZone {
            enginesByID[zoneID]?.markWikiHotExtracted(raw)
        }
    }

    /// 全分区数据源指纹：分区 id + 各分区文档清单/内容哈希拼接。
    /// wiki Dreaming 据此判断「知识源是否有更新」，空闲时只在指纹变化后重建。
    public func allZonesWikiSourceFingerprint() -> String {
        var parts: [String] = []
        for zone in config.mountedZones.sorted(by: { $0.id < $1.id }) {
            guard let engine = searchEngine(for: zone.id) else { continue }
            parts.append("\(zone.id)→\(engine.wikiSourceFingerprint())")
        }
        return parts.joined(separator: "\n")
    }

    // MARK: 主入口

    /// - Parameter acceptance: 本次请求的确定性验收断言（收尾前核对文件/轨迹）。
    ///   nil（默认）= 不启用验收，内核行为与接入前完全一致。
    @discardableResult
    public func run(_ userInput: String, images: [Data] = [],
                    acceptance: AcceptanceSpec? = nil) async -> String {
        // 底层组件（MLX/GGUF/RAG/解析）的 AgentLog 输出按本次请求路由到自己的
        // callbacks，而不是进程级全局 sink：并发会话/测试之间不会互相串日志。
        // detached 后台任务不继承 taskSink，仍由全局 sink 兜底。
        await AgentTrace.withNewTrace(enabled: config.agentTraceEnabled) {
            await AgentLog.withTaskSink({ [weak self] line in
                self?.callbacks.onLog(line)
            }) {
                await self.runInternal(userInput, images: images, acceptance: acceptance)
            }
        }
    }

    /// 以「独立任务」方式运行一次（供定时任务使用）。
    ///
    /// 定时任务在后台无人值守执行，不能续跑用户此前遗留的计划：运行前把
    /// 计划（内存 + `plan.json`）暂存并清空，结束后恢复。否则 9:00 的提醒
    /// 可能被模型理解成「继续上次未完成的步骤」而执行错误动作；运行结束时
    /// 也会丢弃定时任务自己建立的计划，避免污染用户接下来的对话。
    @discardableResult
    public func runIsolated(_ userInput: String) async -> String {
        let savedPlan = PlanStore.load(config) ?? session.getPlan()
        let savedBoundary = session.working["__plan_boundary__"]
        let epoch = planEpoch
        if savedPlan != nil {
            session.clearPlan()
            PlanStore.clear(config)
            session.working.removeValue(forKey: "__plan_boundary__")
            callbacks.onPlanUpdated(nil)
        }
        defer {
            // 执行期间用户手动清空过计划：尊重用户操作，不要恢复旧快照。
            if planEpoch == epoch {
                if let savedPlan {
                    try? PlanStore.save(savedPlan, config: config)
                    session.setPlan(savedPlan)
                    if let savedBoundary {
                        session.working["__plan_boundary__"] = savedBoundary
                    }
                    callbacks.onPlanUpdated(savedPlan)
                } else {
                    session.clearPlan()
                    PlanStore.clear(config)
                    session.working.removeValue(forKey: "__plan_boundary__")
                    callbacks.onPlanUpdated(nil)
                }
            }
        }
        return await run(userInput)
    }

    /// 旁路执行路径（子代理等）的工具记账：与主循环共用同一份请求级账本，
    /// 子代理的调用不再对请求级预算「隐形」。限额默认全 0 = 禁用，故默认零影响。
    public func noteAuxiliaryToolCalls(_ count: Int, ragSearchCount: Int = 0) {
        kernel.ledger?.noteToolBatch(count: count, ragSearchCount: ragSearchCount)
    }

    /// 本次请求实际生效的 harness 版本留痕：trace 每次请求都写（按 traceId
    /// 可把「这次回答用了哪版组件树」与结果对齐），日志只在首次打一行。
    /// 纯旁路：不改 prompt、不动 KV 前缀、不触发 invalidateKVCache。
    private func noteHarnessVersion() {
        let detail = harnessVersion.map { "version=\($0)" } ?? "mounted=false"
        AgentTrace.record(phase: "harness_mount", detail: detail)
        harnessLogLock.lock()
        let first = !harnessVersionLogged
        harnessVersionLogged = true
        harnessLogLock.unlock()
        guard first else { return }
        if let version = harnessVersion {
            log("[harness] 本会话挂载 harness 组件树 version=\(version)")
        } else {
            log("[harness] 本会话未挂载 harness 组件树")
        }
    }

    private func runInternal(_ userInput: String, images: [Data],
                             acceptance: AcceptanceSpec? = nil) async -> String {
        // 前台请求优先：上一轮的后台摘要/事实抽取还在跑时，先取消并等它退出，
        // 否则 2B 辅助模型会和主模型抢 GPU（实测主模型会从 ~15 tps 掉到 ~5 tps）。
        await cancelBackgroundWork()
        turnIndex += 1
        cachedDynamicContext = nil
        // 新用户请求：清空工具分发的只读结果缓存（同参调用跨轮直接回放），
        // 并按 requestWallClockSeconds 给工具执行设置统一截止时间。
        dispatcher.beginRequest(
            deadlineSeconds: Double(config.requestWallClockSeconds),
            perCallTimeoutSeconds: Double(config.toolCallTimeoutSeconds),
            shouldCancel: { [weak self] in
                guard let self else { return true }
                return self.callbacks.isCancelled()
                    || self.kernel.ledger?.stopReasonIfExceeded() != nil
            })
        // 新用户请求：动态上下文重新注入一次（内容由本行之后的缓存重建）。
        kernel.beginUserRequest()
        // 验收断言按请求注入：nil 会清掉上一次请求的规格，绝不跨请求残留。
        kernel.acceptanceSpec = acceptance
        noteHarnessVersion()
        clearFinishedTurnSnapshot()
        freezeRequestSystemPrompt()  // 段内冻结 system 前缀；落盘也写这一份
        lastUserText = userInput
        tools.setCurrentUserText(userInput)
        // 同会话内也要抑制旧任务上下文：上一条请求可能已把 CNN 便签写进
        // session.working，仅靠跨会话恢复的门拦不住它。
        session.suppressTaskContextForCurrentRequest =
            !CheckpointStore.allowsPersistentState(for: userInput)
        log("USER: \(userInput)")

        // 确保首轮就能看到 MCP 工具（配置了服务时）。
        await connectMCP()

        // 只有非寒暄/简单问询才进入技能固化统计；是否真正提示还要看本轮
        // 是否用过计划（见本次 run 末尾），避免简单查询被提示保存技能。
        let skillCandidate: Skill? = SkillManager.isTrivialRequest(userInput)
            ? nil
            : skills.recordRequest(userInput)

        // 跨会话恢复：只在 Session 尚无 key_info、且本请求不是寒暄/能力问询时
        // 恢复持久化检查点。否则「你能干什么」会被上一任务残留的便签带偏去
        // 重新执行旧任务；明确「继续/上次…」的续接请求不受影响。
        if session.getKeyInfo().isEmpty,
           CheckpointStore.allowsPersistentState(for: userInput) {
            let checkpoint = CheckpointStore.readPersisted(config)
            if !checkpoint.isEmpty {
                session.setKeyInfo(checkpoint)
            }
        }

        // 任务边界：已收尾的旧计划清空；未收尾的注入一次性判断提示。
        if session.getPlan() == nil,
           CheckpointStore.allowsPersistentState(for: userInput),
           let stored = PlanStore.load(config) {
            session.setPlan(stored)
        }
        noteSkillLearningSignal(userInput)
        if session.getPlan() != nil {
            if session.planOpenSteps().isEmpty {
                session.clearPlan()
                PlanStore.clear(config)
                // 跨任务隔离规则已恒定放在 system 前缀（见 CROSS_TASK_BOUNDARY_RULE）。
                // 不要再往 extraDigest 写 [边界] 行：它会进入 <earlier_context>（消息
                // 索引 1），每个新任务都改写前缀、让整段历史 KV 全量重建。
                log("[plan] 上一任务已收尾，清空计划以便重新规划")
            } else {
                let open = session.planOpenSteps().prefix(5)
                    .map { "\($0.id).\($0.title)" }.joined(separator: "; ")
                session.working["__plan_boundary__"] = .string(
                    "上一个任务的计划还有未完成步骤：\(open)。请先判断本条消息的意图："
                    + "若是一个**新任务**（与旧计划的目标无关），立即用 update_plan"
                    + "(op=\"create\", goal=..., steps=[...]) 建立新计划替换旧计划，"
                    + "不要沿用无关步骤；若是要求**继续**上一个任务，则从剩余步骤接着执行。")
                log("[plan] 上一任务计划未收尾，已注入新任务/继续任务的判断提示")
            }
        }
        callbacks.onPlanUpdated(session.getPlan())

        // 本轮是否真正创建/更新过计划：简单问询、单次查询不会变，
        // 因此不触发技能固化建议。
        let planRevisionBefore = session.planRevision
        kernel.maxTurns = maxIterations
        // 请求级预算：默认上限与旧版「3 段 × 每段配额」等价（+1 避免边界差一轮），
        // 但配额按请求累计而非每段重置；所有新增限额默认 0 = 禁用。
        let requestLimits = RequestLedger.Limits(
            wallClockSeconds: Double(config.requestWallClockSeconds),
            maxTotalTurns: maxIterations * (autoContinueMax + 1) + 1,
            maxToolCalls: config.requestMaxToolCalls,
            maxCumulativeTokens: config.requestMaxCumulativeTokens,
            maxConsecutiveFailures: config.requestMaxConsecutiveFailures,
            maxRagSearches: config.requestMaxRagSearches)
        kernel.ledger = RequestLedger(limits: requestLimits)
        var result = await kernel.run(userInput, resume: false,
                                      emitFinished: false,
                                      images: images)

        // ---- 主模型失败降级：本请求内最多切换一次备用提供方 ----
        // 只处理硬失败（.error）；取消/预算/工具中断不降级。降级后不关闭主模型
        // （保留恢复可能，且本地模型卸载代价高），仅切换当前生效服务。
        if result.reason == .error, let provider = fallbackLLMProvider {
            let fallback = fallbackLLM ?? provider()
            if let fallback {
                fallbackLLM = fallback
                log("[agent] 主模型请求失败，切换到备用模型重试本轮")
                session.rollbackTurn()
                llm = fallback
                cachedDynamicContext = nil
                invalidateKVCache()
                result = await kernel.run(userInput, resume: false,
                                          emitFinished: false, images: images)
            } else {
                log("[agent] 未配置可用的备用模型，保留主模型的失败结果")
            }
        }

        // distillRequested 是「本段内调用过 start_long_term_update」；
        // 自动续跑会重置它，因此必须在门面层跨段累计。
        var distillRequested = result.distilled
        // 请求终态埋点用：跨降级重试与自动续跑累计轮数。
        var totalTurns = result.turns
        var carry = kernel.failureSnapshot()

        // ---- 自动续跑：消灭「必须人工输入继续」 ----
        var segments = 0
        while segments < autoContinueMax,
              autoContinue,
              (result.reason == .maxTurns ||
               (result.reason == .done && !session.planOpenSteps().isEmpty)),
              !callbacks.isCancelled() {
            segments += 1
            kernel.seedFailures(carry)
            let open = session.planOpenSteps().prefix(5)
                .map { "\($0.id).\($0.title)" }.joined(separator: "; ")
            var failText = ""
            if let lastFail = carry.lastFail {
                failText = "\n上一段最后一次失败：`\(lastFail.name)` → "
                    + "\(lastFail.error.prefix(200))。请先读完整错误定位原因，再换一种"
                    + "**没试过**的方法（换工具 / 换参数 / 用 code_run 写最小诊断脚本验证假设）。"
                    + "不要原样重试，也不要只回答文字。"
            } else {
                // 上段没有失败但仍被判提前收尾：这是「验收没过→原样重跑」的高发
                // 路径。明确列出最近已执行过的调用目标，要求换方法/补信息，
                // 禁止把已成功执行的调用再原样发一遍（内核 preset 也会拦截）。
                let replayed = carry.lastCallSigs.prefix(5).joined(separator: " | ")
                if !replayed.isEmpty {
                    failText = "\n最近已执行过这些调用：\(replayed)。它们的结果已经拿到，"
                        + "原样重发不会再带来新信息。本段必须**换方法**：换检索词/换目标/"
                        + "换工具，或补充缺失的信息；若这些工作实际已完成就直接收尾，"
                        + "不要重复执行。"
                }
            }

            if result.reason == .maxTurns {
                log("[agent] 达到轮次上限，自动续跑 \(segments)/\(autoContinueMax)")
                // 最后一段续跑必须强制收尾：2B 模型拿到结果后容易一直调工具
                // 不总结，把 3 段额度全部耗光，用户等 8 分钟仍拿不到答复。
                if segments == autoContinueMax {
                    session.working["__truncated__"] = .string(
                        "[系统提示] 这是**最后一次**自动续跑。**不要再调用任何工具**："
                        + "基于已获得的工具结果直接输出最终答复"
                        + "（<summary>…</summary> 加正文）。确实无法完成的步骤，"
                        + "在答复里说明原因即可。")
                } else {
                    session.working["__truncated__"] = .string(
                        "[系统提示] 上一段在达到轮次上限（\(maxIterations)）后被自动续跑。"
                        + "请先用一句话总结当前进展，然后**立即继续执行**计划中的剩余步骤；"
                        + "若全部步骤已完成，用 update_plan 收尾并给出最终答复。\(failText)")
                }
                result = await kernel.run(
                    "[System] 任务在上一段达到轮次上限被截断，已自动续跑。"
                    + (segments == autoContinueMax
                       ? "这是最后一次续跑：不要再调用工具，立即基于已有结果给出最终答复。"
                       : "请继续执行计划中的剩余步骤；不要询问用户是否继续。"),
                    resume: true, emitFinished: false)
            } else {
                log("[agent] 模型提前收尾但计划未完成（\(open)），自动续跑 "
                    + "\(segments)/\(autoContinueMax)")
                session.working["__plan_boundary__"] = .string(
                    "你上一条回复被判为提前收尾，但计划中仍有未完成步骤：\(open)。\(failText)\n"
                    + "若这些步骤的工作**实际已经完成**，立即用 update_plan"
                    + "(op=\"patch\", step_id=..., status=\"done\", note=\"结论\") 逐一收尾，"
                    + "然后给出最终答复；若尚未完成，继续执行；"
                    + "只有至少 3 种不同方法都确认不可行，才标为 blocked/skipped "
                    + "并写明原因后再给出最终答复。不要再次只给出文字总结就停止。")
                result = await kernel.run(
                    "[System] 上一条回复被判定为提前收尾，已自动续跑。"
                    + "请按上面的指示处理计划中的剩余步骤；不要询问用户是否继续。",
                    resume: true, emitFinished: false)
            }
            distillRequested = distillRequested || result.distilled
            totalTurns += result.turns
            carry = kernel.failureSnapshot()
        }

        // 评估埋点：把本请求的终态写入 trace，供离线统计任务成功率/续跑率/失败工具数。
        // 纯旁路观测，不参与任何消息渲染。
        AgentTrace.record(
            turn: session.currentTurn, phase: "task_outcome",
            detail: "reason=\(String(describing: result.reason))"
                + " segments=\(segments)"
                + " open_steps=\(session.planOpenSteps().count)"
                + " failed_tools=\(carry.failedTotal)")
        // 请求结束事件：reason / turns / segments / stopReason / tokens 全部落
        // phase=request_end，与上面的 task_outcome 并存（旧埋点格式不动）。
        AgentTrace.recordRequestEnd(
            reason: String(describing: result.reason),
            turns: totalTurns,
            segments: segments,
            stopReason: kernel.ledger?.stopReasonIfExceeded()?.reason
                ?? result.reason.rawValue,
            tokens: kernel.ledger?.snapshot["tokens"] ?? 0,
            detail: "open_steps=\(session.planOpenSteps().count)"
                + " failed_tools=\(carry.failedTotal)")

        if result.reason == .maxTurns {
            if segments > 0 {
                log("[agent] 轮次上限且自动续跑额度用尽，停车等待用户指示。")
                session.working["__truncated__"] = .string(
                    "[系统提示] 任务已连续 \(segments + 1) 段达到最大轮次上限"
                    + "（每段 \(maxIterations) 轮），已自动停止。"
                    + "请先总结已完成的进展与剩余工作，等待用户指示后再继续。")
            } else {
                session.working["__truncated__"] = .string(
                    "[系统提示] 上一轮在达到最大轮次上限（\(maxIterations)）后被中断，"
                    + "任务可能尚未完成。请先总结已完成的进展，再继续执行剩余步骤。")
            }
        }

        var text = result.text
        if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            // 按终止原因给出准确文案，避免把取消/报错都误报成「连续空响应」。
            switch result.reason {
            case .cancelled:
                text = "（已取消本次生成。）"
            case .error:
                text = "（生成失败，未收到模型回复。请检查网络/API 配置后重试，"
                    + "或查看日志中的错误详情。）"
            case .done:
                text = "（模型多次重试后仍未返回可见正文，已停止。"
                    + "请换个说法再试，或检查模型的输出设置。）"
            case .maxTurns:
                text = "（已达到本轮最大轮次上限，本轮自动停止，尚未取得可见结果。）"
            case .budgetExceeded:
                text = "（请求级预算已达上限，本轮自动停止；已取得的工具结果请查看引用气泡。）"
            case .interrupt:
                text = "（工具要求中断本轮，请查看引用气泡中的工具结果。）"
            }
            log("[agent] 空回复（reason=\(result.reason.rawValue)）：已向用户返回可见提示")
        }
        // 自动续跑额度用尽后，旧实现只把状态写进 session.working（用户
        // 看不见），前台依旧像「卡住了没结果」。把停车原因追加到可见答复。
        if result.reason == .maxTurns && segments > 0 {
            text += "\n\n---\n（已连续 \(segments + 1) 段达到轮次上限，系统已自动停止；"
                + "以上为本轮已取得的结果，剩余步骤需要你再发一句继续。）"
        }
        // 技能固化只针对「建过多步骤计划且已收尾」或「显式触发长期蒸馏」的任务。
        // 寒暄、简单查询、未完成的任务即使重复出现，也不会再提示保存技能。
        let planTouched = session.planRevision != planRevisionBefore
        let plan = session.getPlan()
        let planDone = (plan?.steps.count ?? 0) >= 2
            && (plan?.steps.allSatisfy { $0.status == "done" } ?? false)
        let substantive = distillRequested || (planTouched && planDone)
        // 只有「计划至少 3 步 + 用户中途纠正/补充 + 全部完成」才建议固化；
        // 一轮内直接做完的任务、定时任务都不进入学习。
        if !tools.isUnattended,
           session.isSkillLearningEligible(),
           let skillCandidate, skills.match(userInput) == nil {
            let signal = session.skillLearningSignal()
            AgentLog.info("[skill] 建议固化 name=\(skillCandidate.name) "
                + "steps=\(plan?.steps.count ?? 0) interventions=\(signal.guidanceTurns) "
                + "corrected=\(signal.corrected) supplemented=\(signal.supplemented)")
            callbacks.onSkillSuggested(SkillSuggestion(
                name: skillCandidate.name,
                description: skillCandidate.description,
                score: Double(skillCandidate.keywords.count)))
        }
        // 改进1/2：本用户请求的完整轨迹落盘（无条件、不依赖辅助模型）。
        // 用 `finishedTurnSnapshot`（早于 CONSOLIDATE 收集）而非 session.turns，
        // 否则被折掉的轮全文会永久丢失。
        // `requestSystemPrompt` 是本折叠段冻结的那一份（本轮模型实际看到的前缀），
        // 不能用请求结束后的 systemPrompt()：本轮若 patch 过 L1，签名已变，写进去
        // 的会是"未来"的提示，历史与实发不一致。
        // 不再在请求末尾释放：段内跨请求复用同一前缀，直到折叠边界才刷新。
        rawSessionStore.appendSession(
            systemText: takeRequestSystemPrompt() ?? systemPrompt(),
            userText: lastUserText.isEmpty ? userInput : lastUserText,
            turns: takeFinishedTurnSnapshot(),
            finalText: text,
            traceId: AgentTrace.current?.enabled == true
                ? AgentTrace.current?.traceId : nil)

        // 改进7 前半：过期记录预处理/打包（纯文件，单次最多 1 天）。
        // 归档只处理「今天之前」的文件，与上面的当天追加写不冲突，因此
        // 放到后台串行链：它会读最多 2000 万字符并 zip 压缩，旧实现同步
        // 卡在 run 返回前，直接拉长「本轮结束 → 用户可再发送」的间隔。
        scheduleArchive()

        // 记忆维护消费的是持久化队列，即使本轮内容很少也要跑，
        // 否则归档的 session 会一直挂在队列里等不到提炼。
        fireFinished(text: text, distillRequested: distillRequested,
                     substantive: substantive)
        callbacks.onFinished()
        return text
    }

    // MARK: 系统提示

    private func clearFinishedTurnSnapshot() {
        rawSessionSnapshotLock.lock()
        finishedTurnSnapshot.removeAll()
        rawSessionSnapshotLock.unlock()
    }

    /// 段内（两次折叠之间）system 前缀逐字节冻结，只有折叠边界才重新读
    /// L0/L1：否则 L1 在段中被 patch 会让头部变化 → KV 全量重建。
    private func freezeRequestSystemPrompt(force: Bool = false) {
        requestSystemLock.lock()
        let needsRebuild = force
            || frozenSystemEpoch != systemFoldEpoch
            || requestSystemPrompt == nil
        requestSystemLock.unlock()
        guard needsRebuild else { return }
        let frozen = buildStaticSystemPrompt()
        requestSystemLock.lock()
        requestSystemPrompt = frozen
        frozenSystemEpoch = systemFoldEpoch
        requestSystemLock.unlock()
    }

    /// 折叠边界（周期性 / 90% / 提前折叠 / 异常重试）：
    /// ① L0/L1 变更到此才生效，段内 system 前缀保持恒定（C）；
    /// ② 用新 system 预热 KV，让折叠后的首轮只 prefill 增量而非全量（D）。
    private func advanceSystemFoldEpoch() {
        requestSystemLock.lock()
        systemFoldEpoch += 1
        requestSystemLock.unlock()
    }

    func onFoldBoundary(reason: String, tools: [JSONValue]) async {
        // 事实抽取已改为按 4h 增量读落盘的 raw_session 文件，不依赖折叠边界；
        // 被清掉的旧轮全文早由 RawSessionStore 逐轮落盘，不会丢。
        advanceSystemFoldEpoch()
        freezeRequestSystemPrompt(force: true)
        guard let warmup = llm as? WarmupLLMService else { return }
        let current = takeRequestSystemPrompt() ?? buildStaticSystemPrompt()
        do {
            // 只预热永不变化的 system + tools 前缀。earlier_context 每次折叠
            // 都会变，交给 chatStream 从快照复制前缀、只 prefill 增量。
            try await warmup.warmup(systemPrompt: current, tools: tools)
            log("[context] 折叠后已预热 system 前缀（\(reason)）")
        } catch {
            AgentLog.warning("[context] 折叠后预热失败（\(reason)）："
                + error.localizedDescription)
        }
    }

    private func takeRequestSystemPrompt() -> String? {
        requestSystemLock.lock(); defer { requestSystemLock.unlock() }
        return requestSystemPrompt
    }

    /// 测试用：模拟段内冻结 system 前缀，以及读取当前冻结值。
    func freezeSystemPrefixForTesting() {
        freezeRequestSystemPrompt(force: true)
    }
    func frozenSystemPrefixForTesting() -> String? {
        requestSystemLock.lock(); defer { requestSystemLock.unlock() }
        return requestSystemPrompt
    }

    private func markMemoryTidyDone(turn: Int) {
        tidyStateLock.lock()
        lastMemoryTidyTurn = turn
        tidyStateLock.unlock()
    }

    private func readLastMemoryTidyTurn() -> Int {
        tidyStateLock.lock(); defer { tidyStateLock.unlock() }
        return lastMemoryTidyTurn
    }

    private func takeFinishedTurnSnapshot() -> [TurnRecord] {
        rawSessionSnapshotLock.lock()
        defer { rawSessionSnapshotLock.unlock() }
        let snapshot = finishedTurnSnapshot
        finishedTurnSnapshot.removeAll()
        return snapshot
    }

    /// 稳定的系统提示 = BASE 协议 + L0 META-SOP + L1 全局索引。
    ///
    /// 改进3/4：L0 与 L1 **常驻** system prompt，L1 跟在 L0 之后。
    /// 段内冻结：两次折叠之间的所有 THINK 轮（含跨用户请求）都拿到逐字节
    /// 相同的 system 字符串，即使中途 patch 了 L1 也不会让 KV 前缀抖动。
    /// L0/L1 变更延迟到折叠边界，由 `onFoldBoundary` 按文件签名重建并预热；
    /// 文件变 → 前缀变 → 该轮 KV 失效一次（低频、可预期，且本来就要重建）。
    public func systemPrompt() -> String {
        if let frozen = takeRequestSystemPrompt() { return frozen }
        return buildStaticSystemPrompt()
    }

    /// 按 L0/L1 文件内容签名重建 system 前缀。签名计算与缓存更新放在同一临界区，
    /// 避免并发调用缓存出「旧签名 + 新内容」的不一致组合。
    private func buildStaticSystemPrompt() -> String {
        staticSystemLock.lock()
        defer { staticSystemLock.unlock() }
        // 关闭时常驻段只有 BASE：签名也要区分开关状态，否则从开切到关会命中旧缓存。
        let includeHierarchy = config.memoryHierarchyInSystemPrompt
        let signature = "\(includeHierarchy)|\(memoryDirectory.signature())"
        if signature == cachedStaticSignature, let cachedStaticSystem {
            return cachedStaticSystem
        }
        var text = baseSystemPrompt
        if includeHierarchy {
            let sop = memoryDirectory.loadSOP(maxChars: SystemPromptLimits.maxSOPChars)
            let l1 = memoryDirectory.loadL1(maxChars: SystemPromptLimits.maxL1Chars)
            if !sop.isEmpty {
                text += "\n\n# [L0 META-SOP: memory_management_sop]\n" + sop
            }
            if !l1.isEmpty {
                text += "\n\n# [L1 Global Memory Insight]\n" + l1
            }
        }
        // 跨任务隔离规则恒定追加在 system 前缀尾部（随 baseSystemPrompt 一起缓存）。
        // 过去它作为一行 digest 注入 <earlier_context>（消息索引 1），每完成任务就
        // 改写一次前缀、击穿整段历史 KV；放进 system 后文本不再随任务切换变化。
        if !text.isEmpty {
            text += "\n\n" + CROSS_TASK_BOUNDARY_RULE
        }
        cachedStaticSystem = text
        cachedStaticSignature = signature
        return text
    }

    /// 当前日期时间行。模型不知道真实日期时会凭训练数据编造（实测答 2024-06-19），
    /// 因此每次请求都注入；放在动态尾部而不是 system 前缀，避免每天半夜改动
    /// system 后触发整段历史重新 prefill。
    static func currentDateTimeContext(
        now: Date = Date(),
        timeZone: TimeZone = .current,
        locale: Locale = Locale(identifier: "zh_CN")
    ) -> String {
        let formatter = DateFormatter()
        formatter.locale = locale
        formatter.timeZone = timeZone
        formatter.dateFormat = "yyyy-MM-dd HH:mm EEEE"
        return "# 当前日期时间\n\(formatter.string(from: now))（\(timeZone.identifier)）。"
            + "回答日期、时间、星期等问题必须以此为准，不得使用训练数据或历史消息中的旧日期。"
    }

    /// 动态上下文（命中技能、知识库状态）。工作检查点由 `anchorPrompt` 每轮注入，
    /// 不在这里重复。
    ///
    /// 由 `KernelLoop` 追加到当前轮 user 消息尾部，而不是放进 system 消息：
    /// 这样动态内容只影响提示词尾部，前面的大段历史仍能命中 KV cache。
    /// 同一次用户请求内缓存一次，避免每轮工具循环都改写前缀。
    public func dynamicContextPrompt() async -> String {
        if let cachedDynamicContext { return cachedDynamicContext }
        var sections: [String] = [Self.currentDateTimeContext()]

        // 工作检查点不在这里注入：Session.anchorPrompt 每轮已带 <key_info>，
        // 再放一份会让首个请求重复占两份 token。

        // 长期记忆 Wiki：用户画像常驻，其余按需检索（相关性阈值 + 结构化过滤 +
        // 相关性/新近度/重要性/使用率融合打分，最多 5 条），命中后回读 markdown 原文。
        if let wiki = memWikiStore {
            try? wiki.sync()
            var injected = 0
            let maxItems = MemWikiStore.defaultAutoInjectLimit
            // ① 画像常驻（profile 类型，active 状态）。
            let profiles = wiki.allPages(status: .active, type: .profile)
            for page in profiles where injected < maxItems {
                guard let markdown = wiki.readOriginal(filePath: page.filePath) else { continue }
                sections.append("# Memory profile: \(page.1)\n"
                    + String(markdown.prefix(1_200)))
                injected += 1
            }
            // ② 按需检索：回复生成前自动检索，先过纯相关性阈值，再做结构化过滤，
            // 最后按融合分（相关性/新近度/重要性/使用率）排序注入，上限 5 条。
            if !lastUserText.isEmpty, injected < maxItems {
                let candidateTypes = Set(MemWikiType.allCases).subtracting([.profile])
                let hits = (try? wiki.search(query: lastUserText,
                                            limit: max(12, maxItems - injected),
                                            includeArchived: false,
                                            types: candidateTypes)) ?? []
                let selected = hits.filter { hit in
                    hit.relevance >= MemWikiStore.defaultMinRelevance
                        && hit.score >= MemWikiStore.defaultAutoInjectThreshold
                        && !hit.meta.type.isAlwaysInjected
                        && hit.meta.status == .active
                }
                for hit in selected where injected < maxItems {
                    guard let markdown = wiki.readOriginal(filePath: hit.filePath) else { continue }
                    sections.append("# Memory[\(hit.meta.type.rawValue)]: \(hit.title)\n"
                        + String(markdown.prefix(1_200)))
                    injected += 1
                }
                wiki.recordUse(filePaths: selected.map(\.filePath))
            }
        }

        // 每次用户请求（建计划前）自动做一次技能混合检索（blink int8 稠密 +
        // shimmer 稀疏加权 RRF，top3）。通过符合度判定的候选只把名称、描述、
        // 文件路径放进上下文，由模型决定最终使用哪个；选定后用
        // skill_tools(op="load") 加载完整 SKILL.md（内核保证不截断）。
        if !lastUserText.isEmpty, let retriever = skillStaticRetriever {
            let hits = await retriever.search(query: lastUserText,
                                              topK: SkillStaticStore.defaultTopK)
            let state = currentPlanState()
            var candidates: [String] = []
            for hit in hits {
                let candidate = (name: hit.name, description: hit.description, tags: hit.tags)
                let allowed = await Self.evaluateAutoSkillInjection(
                    judge: skillJudge, skill: candidate,
                    question: lastUserText, conversationState: state)
                guard allowed else {
                    AgentLog.info("[skill] 判定不合适，跳过候选 name=\(hit.name) "
                        + "score=\(String(format: "%.4f", hit.score))")
                    continue
                }
                let path = hit.directory.isEmpty ? hit.skillKey : hit.directory
                let desc = hit.description.trimmingCharacters(in: .whitespacesAndNewlines)
                candidates.append("- \(hit.name): \(desc.isEmpty ? "（无描述）" : desc) | path=\(path)")
                AgentLog.info("[skill] 候选入上下文 name=\(hit.name) "
                    + "score=\(String(format: "%.4f", hit.score)) path=\(path)")
            }
            if !candidates.isEmpty {
                sections.append("""
                # Candidate skills（已检索并通过符合度判定；按任务需要选用其中一个，\
                用 skill_tools(op="load", name|path=...) 加载完整 SKILL.md，\
                加载后内核会按技能步骤生成执行计划并监督推进）
                \(candidates.joined(separator: "\n"))
                """)
            }
        }

        // 知识库状态只读各 RAGEngine 的内存快照：绝不在这里同步打开/扫描向量库。
        // 千万级切片的库上 COUNT(*) 需要数分钟，会把首轮 LLM 调用卡住。
        // 多分区时汇总所有启用分区，明确引导模型做跨库联合检索、不要按单一
        // 文档名限定 source（否则只有默认库命中，其它库被过滤空）。
        var mounted = config.mountedZones
        let referenceEntries = referenceRegistry.snapshot()
        mounted.append(contentsOf: referenceEntries.map(\.zone))
        if mounted.count > 1 {
            var lines: [String] = ["# Knowledge base（\(mounted.count) 个分区，含 \(referenceEntries.count) 个附加参考索引，检索默认覆盖全部分区）"]
            var totalChunks = 0
            for zone in mounted {
                guard let engine = searchEngine(for: zone.id),
                      let st = engine.cachedStatus(maxAge: .infinity) else { continue }
                let chunks = Int(st["chunks_stored"]?.intValue ?? 0)
                let sources = st["sources"]?.arrayValue?.compactMap(\.stringValue) ?? []
                let cnt = Int(st["source_count"]?.intValue ?? sources.count)
                totalChunks += chunks
                // 只给分区名与规模，不列文档名：文档名由 status 工具按需提供。
                // 两处都列完整清单时，模型会把「知识库里有什么」复述两遍。
                let referenceTag = zone.id.hasPrefix("ref:") ? "附加参考 " : ""
                lines.append("- 分区【\(referenceTag)\(zone.name)】：\(chunks) 切片 / \(cnt) 文档")
            }
            if totalChunks == 0 {
                lines.append("（各分区尚无已索引内容，请先同步）")
            }
            lines.append(KNOWLEDGE_BASE_HINT)
            lines.append("多分区默认跨全部分区联合检索，不要传 source 限定到单个文档名。")
            if !referenceEntries.isEmpty {
                lines.append("带【附加参考】的分区来自工作目录 rag_data 中自动发现的已有索引，"
                    + "仅作检索参考，不参与同步与写入。")
            }
            lines.append("本段是内部检索上下文，勿复述给用户；用户问知识库清单时用 "
                + "rag_tools(op=\"status\") 查真实数据并只回答一次。")
            sections.append(lines.joined(separator: "\n"))
        } else if let status = ragStatus() {
            let chunks = Int(status["chunks_stored"]?.intValue ?? 0)
            let sources = status["sources"]?.arrayValue?.compactMap(\.stringValue) ?? []
            let sourceCount = status["source_count"]?.intValue ?? sources.count
            if chunks > 0 {
                let shown = min(8, sources.count)
                var names = sources.prefix(shown).map { ($0 as NSString).lastPathComponent }
                    .joined(separator: ", ")
                if sourceCount > shown { names += " (and \(sourceCount - shown) more)" }
                sections.append("# Knowledge base\n\(chunks) chunks in \(sourceCount) file(s): "
                    + "\(names). " + KNOWLEDGE_BASE_HINT)
            } else {
                sections.append("# Knowledge base\nConfigured but empty. Use `rag_tools(op=\"ingest\")` to index.")
            }
        } else if FileManager.default.fileExists(atPath: ragEngine.indexDBPath) {
            sections.append("# Knowledge base\nIndexed locally. " + KNOWLEDGE_BASE_HINT)
        }

        let text = sections.joined(separator: "\n\n")
        cachedDynamicContext = text
        return text
    }

    /// 自动注入摘要技能的判定：判定不可用（judge=nil / 返回 nil）时放行。
    func shouldInjectAutoSkill(_ skill: Skill, question: String) async -> Bool {
        await Self.evaluateAutoSkillInjection(judge: skillJudge, skill: skill,
                                              question: question,
                                              conversationState: currentPlanState())
    }

    private func currentPlanState() -> String {
        session.getPlan().map { "Plan: \($0.goal)" } ?? ""
    }

    /// 纯逻辑版（便于独立验证）：judge 缺失/判定返回 nil 一律放行。
    static func evaluateAutoSkillInjection(judge: SkillDecisionJudge?,
                                           skill: Skill, question: String,
                                           conversationState: String) async -> Bool {
        await evaluateAutoSkillInjection(
            judge: judge,
            skill: (name: skill.name, description: skill.description, tags: skill.tags),
            question: question, conversationState: conversationState)
    }

    /// 轻量元组版：混合检索命中只有 name/description/tags，无需构造完整 `Skill`。
    static func evaluateAutoSkillInjection(
        judge: SkillDecisionJudge?,
        skill: (name: String, description: String, tags: [String]),
        question: String, conversationState: String) async -> Bool {
        guard let judge else { return true }
        guard let fit = await judge.isAppropriate(
            question: question, conversationState: conversationState,
            skill: skill) else { return true }
        return fit
    }

    private func ragStatus() -> [String: JSONValue]? {
        // 快照由 AppModel 启动后/同步后刷新，写操作会主动失效；轮次路径只读
        // 缓存且不设过期时间，避免长对话中途丢统计后反复走「无统计」提示。
        ragEngine.cachedStatus(maxAge: .infinity)
    }

    // MARK: 上下文 >90% 自动收缩（带回水线的摘要回注路径）

    /// 触发线 90%（`Budget.needsAutoShrink`），收缩目标 = 可用预算的 60%
    ///（触发线下 30 个百分点回水）：`foldToRewatermark` 从最老轮逐轮折叠、
    /// 每轮摘要行回注 `<earlier_context>`，降到位即停——收缩一次到位，
    /// 避免贴着触发线反复收缩、反复付 KV 重建。全程不调 LLM（逐轮摘要
    /// 早在响应时存入 `TurnRecord.summary`）。
    /// 周期性折叠走 `discardHistory`，同样回注摘要行，两条路径都不调模型。
    func shrinkSession(reason: String) async -> Bool {
        guard session.turns.count > 1 else { return false }
        let foldedLines = session.foldToRewatermark(targetRatio: 0.60, keepingRecent: 1)
        guard !foldedLines.isEmpty else { return false }
        // memory.md / UI 展示用的折叠总览（与回注行同源，只读不改上下文）。
        let final = l3Fold(foldedLines, maxLines: session.maxDigestLines)
        appendMemorySummary(final, reason: reason)
        // 回注区有字数上限：保头保尾，避免只留最老几轮、丢掉最近的结论。
        let brief = final.count <= 400
            ? final
            : String(final.prefix(200)) + "\n…\n" + String(final.suffix(180))
        let digestLine = "[摘要 \(Self.timeString())] \(brief)"
        // 折叠摘要追加进当天 digest 文件，保证"当天对话摘要历史"不缺项。
        rawSessionStore.appendFoldedDigest([digestLine])
        log("[context] 自动收缩：折叠 \(foldedLines.count) 轮（回水目标 60%），"
            + "摘要行已回注 earlier_context（reason: \(reason)）")
        callbacks.onContextShrunk(final, reason)
        return true
    }

    private func appendMemorySummary(_ summary: String, reason: String) {
        let path = (config.workspace as NSString).appendingPathComponent("memory.md")
        let existing = (try? String(contentsOfFile: path, encoding: .utf8)) ?? ""
        let entry = "\n## 上下文摘要 - \(Self.timestamp())\n- 触发原因: \(reason)\n\n\(summary)\n"
        try? AtomicFile.write(existing + entry, to: path)
    }

    // MARK: update_working_checkpoint 超长压缩

    /// 便签超过 `CheckpointStore.maxKeyInfo` 字符时的一次有损压缩（工具经
    /// ToolFactory 注入此入口）。与其它后台任务同策略：辅助模型优先、主模型
    /// isolated 兜底；失败/不可用返回 nil，由工具侧走保头保尾兜底。
    /// 工具执行点在主模型两轮生成之间，GPU 空闲，可直接用 `collectChat`；
    /// `beginBackgroundIfIdle` 顺带挡住与后台记忆任务并发抢辅助模型。
    func compressCheckpointText(_ text: String) async -> String? {
        guard beginBackgroundIfIdle() else { return nil }
        defer { endBackground() }
        let system = "你负责压缩 Agent 的工作便签。只输出压缩后的便签正文，不要任何解释或前后缀。"
        let user = """
        把下面的工作便签压缩到 \(CheckpointStore.maxKeyInfo) 字符以内（硬上限）。
        保留全部具体事实：已验证的路径/ID/端口/命令、决策及其理由、已排除的方案、
        下一步计划。删除重复表述、流水账和与当前任务无关的内容。只输出压缩后的正文。
        --- 便签 ---
        \(text)
        """
        let output = await collectChat(
            [ChatMessage(role: .system, content: system),
             ChatMessage(role: .user, content: user)],
            temperature: 0.1)
        let compressed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !compressed.isEmpty else { return nil }
        return compressed
    }

    // MARK: 结束后：后台事实抽取 + L4 蒸馏

    /// 只有计划仍在进行时用户追加的消息才算「引导」；计划已完成则重置，
    /// 避免下一轮寒暄或新任务继承旧信号。
    private func noteSkillLearningSignal(_ input: String) {
        guard let plan = session.getPlan(), !session.planOpenSteps().isEmpty else {
            session.resetSkillLearningSignal()
            return
        }
        let corrective = SkillManager.isCorrectiveFeedback(input)
        let supplemental = !corrective && SkillManager.isSupplementalFeedback(input)
        session.noteSkillGuidance(planGoal: plan.goal,
                                  corrective: corrective,
                                  supplemental: supplemental)
        let signal = session.skillLearningSignal()
        AgentLog.info("[skill] 记录介入 plan=\(String(plan.goal.prefix(60))) "
            + "turns=\(signal.guidanceTurns) corrected=\(signal.corrected) "
            + "supplemented=\(signal.supplemented)")
    }

    /// 事实抽取是**文件驱动的后台任务**：每 4 小时最多一次，增量读取当天
    /// `raw_session/<date>.txt` 里新增的完整 SESSION 块，只用辅助模型、只写
    /// memory graph。既不逐轮跑、也绝不回退主模型，因此不会与前台抢 GPU。
    /// 其它后台工作（历史提炼 / 记忆整理 / L4 蒸馏）仍按原策略执行。
    private func shouldRunMemWikiDream() -> Bool {
        guard memWikiStore != nil, config.memoryWikiDreamingEnabled else { return false }
        backgroundTaskLock.lock(); defer { backgroundTaskLock.unlock() }
        return memWikiLastDreamAt == nil
            || Date().timeIntervalSince(memWikiLastDreamAt!) >= MemWikiLifecycle.dreamingInterval
    }

    private func markMemWikiDreamDone() {
        backgroundTaskLock.lock()
        memWikiLastDreamAt = Date()
        backgroundTaskLock.unlock()
    }

    func fireFinished(text: String, distillRequested: Bool? = nil,
                      substantive: Bool = true) {
        let user = lastUserText.trimmingCharacters(in: .whitespacesAndNewlines)
        // 只判断本轮是否值得做 L4 经验蒸馏。
        let substantiveTurn = user.count >= 6 && text.count >= 8

        // 改进7：待提炼队列是**持久化**的，寒暄轮、辅助模型暂不可用、后台任务
        // 被下一次 run 取消等情况都不会丢，本轮或下一轮重新拾起即可。
        // 历史提炼产物当前无下游消费者，默认关闭生产端：session 仍由 RawSessionStore
        // 入队保留，开启开关后可从队列继续消化。
        let hasPending = config.memoryHistoryInsightEnabled
            && !memoryDirectory.pendingInsightIds().isEmpty
        // 改进8：至少 8 轮做一次整理建议（与折叠周期对齐），
        // 后台用辅助引擎产出建议、不改记忆文件。
        let tidyEvery = max(8, config.kernelConsolidateEvery)
        let shouldTidy = config.memoryTidyEnabled
            && session.currentTurn >= readLastMemoryTidyTurn() + tidyEvery
        let shouldDistill = substantiveTurn && substantive
            && (distillRequested ?? kernel.distillRequested)
        // 事实抽取必须满足：距上次成功 ≥4h + 当天文件有新增的完整 session
        // + 至少有一个可用模型（辅助模型，或支持 isolated 的主模型兜底）。
        let factModelReady = auxLLM != nil || llm.supportsConcurrentIsolatedRequests
        let factDue = factModelReady && factExtractionWorker.isDue()
        let memWikiDreamDue = shouldRunMemWikiDream()
        let hasLLMWork = factDue || hasPending || shouldTidy || shouldDistill
            || memWikiDreamDue
        guard hasLLMWork else { return }

        // 其余后台 LLM 工作影响整体功能：辅助优先、主模型 isolated 兜底；
        // 主模型连 isolated 都不支持时跳过（持久化队列保留）。
        let service = auxLLM ?? llm
        if service === llm,
           Self.backgroundRequestOptions(for: service, isMain: true) == nil {
            log("[memory] 主模型不支持独立会话，跳过后台 LLM；待提炼队列已保留")
            return
        }

        let transcript = session.allDigestLines().suffix(25).joined(separator: "\n")
        backgroundTaskLock.lock()
        // 已有后台任务在跑：不 cancel 重建，避免前台每轮多过一次看门狗。
        if backgroundTask != nil {
            backgroundTaskLock.unlock()
            return
        }
        backgroundGeneration += 1
        let generation = backgroundGeneration
        // 同步记下这次调度：任务可能被下一次 run 立刻取消，不能在 4h 内
        // 反复重试（那会重新变成「每轮拉起后台模型」）。游标未推进，
        // 下一个窗口会把积压增量一次性读完。
        if factDue { factExtractionWorker.markAttempt() }
        let task = Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            defer { self.finishBackgroundTask(generation) }
            if factDue { await self.runFactExtraction() }
            guard !Task.isCancelled else { return }
            if shouldDistill { await self.distillExperience(transcript: transcript) }
            guard !Task.isCancelled else { return }
            // 改进7：从持久化队列消费（不依赖本次归档结果），成功才出队。
            // 改进8：辅助引擎产出整理建议，不改写 L1/L2/L3。
            if hasPending || shouldTidy {
                let maintenance = MemoryMaintenance(
                    directory: self.memoryDirectory,
                    log: { [weak self] line in self?.log(line) },
                    collect: { [weak self] messages, temperature in
                        guard let self, self.beginBackgroundIfIdle() else { return "" }
                        defer { self.endBackground() }
                        return await self.collectChat(messages, temperature: temperature)
                    })
                if hasPending { await maintenance.mineHistoryInsights() }
                guard !Task.isCancelled else { return }
                if shouldTidy, await maintenance.tidyMemory() {
                    // 仅在整理**成功产出建议**后才推进节流标记；被取消 / 校验失败
                    // 会保留待办，下一轮重试，不会"标记已消费却没干活"。
                    self.markMemoryTidyDone(turn: self.session.currentTurn)
                }
            }
            // 记忆 Wiki：抽取统一由 4h FactExtractionWorker 负责；这里按 24h 节流
            // 做 Dreaming 整理（遗忘/归档/矛盾复核），避免重复抽取同一段对话。
            guard !Task.isCancelled else { return }
            if memWikiDreamDue, let wiki = self.memWikiStore {
                let collect: ([ChatMessage], Double) async -> String = { messages, temperature in
                    guard self.beginBackgroundIfIdle() else { return "" }
                    defer { self.endBackground() }
                    return await self.collectChat(messages, temperature: temperature)
                }
                _ = await MemWikiLifecycle.dream(store: wiki, collect: collect)
                if !Task.isCancelled { self.markMemWikiDreamDone() }
            }
        }
        backgroundTask = task
        backgroundTaskLock.unlock()
    }

    /// 一次性 continuation 保护：`task.value` 与超时任务赛跑，先到者 resume。
    private final class ExitWaiter: @unchecked Sendable {
        private let lock = NSLock()
        private var resumed = false
        private let continuation: CheckedContinuation<Bool, Never>
        init(_ continuation: CheckedContinuation<Bool, Never>) {
            self.continuation = continuation
        }
        func finish(_ value: Bool) {
            lock.lock()
            guard !resumed else { lock.unlock(); return }
            resumed = true
            lock.unlock()
            continuation.resume(returning: value)
        }
    }

    /// 等待后台任务退出，带看门狗。辅助模型的一次生成可能正卡在 GPU 上、
    /// 迟迟不响应取消；无限 `await task.value` 会把新请求（甚至退出流程）卡死。
    /// 用两个非结构化任务赛跑，超时即可返回，返回 false 表示任务仍在跑。
    public static func waitForTaskExit(_ task: Task<Void, Never>,
                                       timeoutNanos: UInt64) async -> Bool {
        await withCheckedContinuation { cont in
            let waiter = ExitWaiter(cont)
            Task.detached {
                _ = await task.value
                waiter.finish(true)
            }
            Task.detached {
                try? await Task.sleep(nanoseconds: timeoutNanos)
                waiter.finish(false)
            }
        }
    }

    /// 取消上一轮的后台辅助任务，并等它让出 GPU（最多 3s）。
    private func cancelBackgroundWork() async {
        guard let task = takeBackgroundTask() else { return }
        let started = Date()
        task.cancel()
        let exited = await Self.waitForTaskExit(task, timeoutNanos: 3_000_000_000)
        let waited = Int(Date().timeIntervalSince(started) * 1000)
        AgentLog.info("[background] 取消上轮后台任务 waited=\(waited)ms exited=\(exited)")
        if !exited {
            AgentLog.warning("[background] 后台任务取消 3s 未退出，主请求不再等待")
        }
    }

    /// 取走并清空后台任务引用（同步方法，避免在 async 上下文直接操作 NSLock）。
    private func takeBackgroundTask() -> Task<Void, Never>? {
        backgroundTaskLock.lock()
        defer { backgroundTaskLock.unlock() }
        let task = backgroundTask
        backgroundTask = nil
        return task
    }

    /// 后台任务自然结束；只有仍是最新任务时才清空引用。
    private func finishBackgroundTask(_ generation: Int) {
        backgroundTaskLock.lock()
        if backgroundGeneration == generation { backgroundTask = nil }
        backgroundTaskLock.unlock()
    }

    /// 后台辅助任务是否已完全空闲（AppModel 空闲回收前检查）。
    public func isBackgroundIdle() -> Bool {
        backgroundTaskLock.lock()
        let hasTask = backgroundTask != nil
        backgroundTaskLock.unlock()
        if hasTask { return false }
        if backgroundLock.try() {
            backgroundLock.unlock()
            return true
        }
        return false
    }

    /// 在同步 helper 里调用 `try()`，避免 async 上下文直接使用 NSLock 的
    /// 非 async-safe 接口（Swift 6 会升级为错误）。
    private func beginBackgroundIfIdle() -> Bool {
        backgroundLock.try()
    }

    private func endBackground() {
        backgroundLock.unlock()
    }

    /// 一次后台增量抽取：文件游标取批次 → 辅助模型 → 写 graph → 成功才提交。
    /// 失败 / 被取消不推进游标，下次重跑（图谱写入本身幂等）。
    private func runFactExtraction() async {
        guard let batch = factExtractionWorker.takePending() else { return }
        let text = batch.transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        if text.isEmpty {
            // 整段只有 system/tool、没有 USER/AGENT 正文：也要推进游标，
            // 否则这些空块会被之后的每一轮反复重读。
            factExtractionWorker.commit(batch)
            return
        }
        // 每 4 小时自动处理当前对话历史：memwiki 就绪时走 wiki 抽取链路，
        // 对比已有记忆去重防矛盾、记录双时间轴与分类 TTL、允许空输出。
        if let wiki = memWikiStore {
            let done = await extractMemWikiFacts(conversation: text, store: wiki)
            guard done, !Task.isCancelled else { return }
            factExtractionWorker.commit(batch)
            AgentLog.info("[memory] 记忆 Wiki 抽取完成 sessions=\(batch.sessionCount) "
                + "offset=\(batch.newOffset)（4h 节流）")
            return
        }
        let done = await extractFacts(conversation: text)
        guard done, !Task.isCancelled else { return }
        factExtractionWorker.commit(batch)
        AgentLog.info("[memory] 事实抽取完成 sessions=\(batch.sessionCount) "
            + "offset=\(batch.newOffset)（4h 节流）")
    }

    /// 4h 事实抽取的 memwiki 实现：复用辅助模型后台通道，结果落 `<workspace>/memwiki`。
    private func extractMemWikiFacts(conversation: String, store: MemWikiStore) async -> Bool {
        guard beginBackgroundIfIdle() else { return false }
        defer { endBackground() }
        if auxLLM == nil {
            log("[memory] 辅助模型不可用，记忆 Wiki 抽取改用主模型 isolated 兜底"
                + "（抽取期间系统响应会变慢）")
        }
        let text = String(conversation.prefix(FactExtractionWorker.maxTranscriptChars))
        _ = await MemWikiLifecycle.extract(transcript: text, store: store) {
            [weak self] messages, temperature in
            guard let self else { return "" }
            return await self.collectChat(messages, temperature: temperature)
        }
        return !Task.isCancelled
    }

    /// 返回 true 表示这批对话已抽取过（模型有响应，无论是否解析出事实），
    /// 调用方据此推进文件游标；false = 被取消 / 模型无响应，保留待重试。
    private func extractFacts(conversation: String) async -> Bool {
        // 辅助模型优先；辅助不可用时由 collectChat 回退主模型 isolated 副本。
        // 主模型若连 isolated 都不支持（如 llama.cpp），collectChat 会跳过本轮。
        guard beginBackgroundIfIdle() else { return false }
        defer { endBackground() }
        if auxLLM == nil {
            log("[memory] 辅助模型不可用，事实抽取改用主模型 isolated 兜底"
                + "（抽取期间系统响应会变慢）")
        }
        let text = String(conversation.prefix(FactExtractionWorker.maxTranscriptChars))
        let raw = await collectChat([
            ChatMessage(role: .system, content: FACT_EXTRACT_SYSTEM),
            ChatMessage(role: .user, content: factExtractPrompt(conversation: text)),
        ], temperature: 0.1)
        guard !Task.isCancelled, !raw.isEmpty else { return false }
        let json = Self.stripJSONFence(raw)
        guard let value = JSONValue.parse(json), let data = value.objectValue else { return true }
        let draft = FactExtractionDraft(
            entities: (data["entities"]?.arrayValue ?? []).compactMap { item -> FactEntityDraft? in
                guard let object = item.objectValue else { return nil }
                return FactEntityDraft(
                    name: object["name"]?.stringValue ?? "",
                    type: object["type"]?.stringValue ?? "",
                    observations: (object["observations"]?.arrayValue ?? [])
                        .compactMap(\.stringValue))
            },
            relations: (data["relations"]?.arrayValue ?? []).compactMap { item -> FactRelationDraft? in
                guard let object = item.objectValue else { return nil }
                return FactRelationDraft(
                    source: object["source"]?.stringValue ?? "",
                    target: object["target"]?.stringValue ?? "",
                    label: object["label"]?.stringValue ?? "")
            })
        // 小模型会概率性犯规：空观察实体、泛化实体名、孤立关系一旦入库就是
        // 永久噪声（createRelation 还会自动补建空实体），必须在写入前过滤。
        let cleaned = FactExtractionValidator.sanitize(draft)
        guard !cleaned.draft.entities.isEmpty else {
            log("[memory] 本批对话无可持久化事实"
                + (cleaned.report.totalDropped > 0
                   ? "（护栏丢弃 \(cleaned.report.totalDropped) 项）" : ""))
            return true
        }
        if cleaned.report.totalDropped > 0 {
            log("[memory] 事实抽取护栏丢弃：实体 \(cleaned.report.droppedEntities)、"
                + "观察 \(cleaned.report.droppedObservations)、关系 \(cleaned.report.droppedRelations)")
        }

        let graph = GraphMemoryStore.shared(
            workspace: config.workspace,
            embedding: LocalModelFactory.shared.makeEmbedding(config: config))
        // 消歧 + 合并统一在 store 层完成：同一实体不重复入库，只追加观察与关系。
        let merged = await graph.mergeFactDraft(cleaned.draft)
        log("[memory] 写入 memory graph：\(cleaned.draft.entities.count) 个实体候选（已消歧合并）、"
            + "\(merged.observations) 条 observation + \(merged.relations) 条新增 relation")
        return true
    }

    private func distillExperience(transcript: String) async {
        guard !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        let raw = await collectChat([
            ChatMessage(role: .system, content: DISTILL_SYSTEM),
            ChatMessage(role: .user, content: makeDistillPrompt(transcript: String(transcript.prefix(4_000)))),
        ], temperature: 0.2)
        let data = l4Normalize(l4ExtractJSON(raw))
        let observations = data.facts + data.lessons
        if !observations.isEmpty {
            let graph = GraphMemoryStore.shared(
                workspace: config.workspace,
                embedding: LocalModelFactory.shared.makeEmbedding(config: config))
            graph.upsertEntity("Experience", type: "distilled", observations: observations)
            log("[distill] 写入 \(observations.count) 条经验到知识图谱")
        }
        if !data.skill.isEmpty {
            let skill = data.skill
            do {
                _ = try skills.save(name: skill.name, description: skill.summary,
                                    whenToUse: skill.whenToUse, steps: skill.steps,
                                    pitfalls: data.lessons.joined(separator: "; "))
                log("[distill] 固化技能 \(skill.name)")
            } catch {
                log("[distill] 技能保存失败: \(error.localizedDescription)")
            }
        }
    }

    // MARK: 模型辅助

    /// 用辅助模型整理 RAG 检索结果：先写一段简短的全局摘要，再原样保留
    /// Top 片段的原文。只压缩重复，不重写原文，避免主模型拿到的细节失真。
    /// 输出为空或失败由调用方回退原文。
    private func condenseRAGResult(_ text: String,
                                   stage: RAGCondenseStage) async -> String? {
        guard beginBackgroundIfIdle() else { return nil }
        defer { endBackground() }
        let system: String
        switch stage {
        case .chapter:
            system = "你是检索结果摘要器。输入是单个章节或文档片段的检索结果。"
                + "只输出要点摘要：提取关键事实、数值、名称、结论与因果，并标注来源。"
                + "总长不超过 300 字；若有极关键的原文句（不超过 80 字）可原样附 1 条，"
                + "其余一律概括。禁止复制整段原文、禁止逐句改写、禁止输出「原文片段」列表。"
                + "不要编造或添加原文没有的信息，不要发表评论。只输出摘要正文。"
        case .merge:
            system = "你是检索结果整合器。输入是同一问题下多个章节/文档的要点摘要。"
                + "请合并去重，输出一段总摘要：关键事实、数值、名称、结论与因果，"
                + "并保留来源标注；随后用 `原文片段:` 开头、以 `---` 分隔，"
                + "摘录最有价值的原文片段（各不超过 120 字），不要改写、不要编造、不要评论。"
                + "总输出必须严格控制在 1800 字以内：优先保证摘要完整，"
                + "原文片段按价值取舍，宁少勿超（超出部分会被硬截断）。"
                + "输出格式：先 `摘要:` 一段，再 `原文片段:` 若干段。"
        }
        // 输出侧断流上限：目标长度 + 余量。断流立即取消底层生成，
        // 是「模型不守约」时的硬止损；截断到目标长度由调用方负责。
        let maxOutputChars: Int?
        switch stage {
        case .chapter: maxOutputChars = 700      // 目标 300 字 + 1 条原句 + 余量
        case .merge: maxOutputChars = 2_000      // 目标 1800 字 + 余量
        }
        let output = await collectChat([
            ChatMessage(role: .system, content: system),
            ChatMessage(role: .user, content: text),
        ], temperature: 0.2, maxOutputChars: maxOutputChars)
        let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        log("[rag] 辅助模型整理（\(stage == .chapter ? "章节" : "整合")）："
            + "\(text.count) 字 -> \(trimmed.count) 字")
        return trimmed
    }

    private static func stripJSONFence(_ raw: String) -> String {
        var text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard text.hasPrefix("```") else { return text }
        var lines = text.components(separatedBy: "\n")
        if !lines.isEmpty { lines.removeFirst() }
        if let last = lines.last, last.hasPrefix("```") { lines.removeLast() }
        text = lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        return text
    }

    /// 后台辅助请求的覆盖项。
    ///
    /// - 主模型 + 支持独立会话（MLX / ONNX / 远端 HTTP）：走 isolated 副本并关闭
    ///   thinking。后台 prompt 与主会话完全不同，共用 KV 必然全量重建并覆盖主会话
    ///   的 `rawCache/sessionTranscript`，下一次用户消息只能重新 prefill。
    /// - 主模型 + 不支持独立会话（llama.cpp 的 isolated 会清共享缓存）：返回 nil，
    ///   调用方直接跳过后台任务。
    /// - 辅助模型：与主会话无关，按默认选项调用即可。
    static func backgroundRequestOptions(for service: LLMService,
                                         isMain: Bool) -> LLMRequestOptions? {
        // 支持独立会话的后端（MLX/GGUF 的 isolated 副本池）一律走 isolated：
        // 辅助模型同样能复用稳定前缀，避免每次摘要都全量 prefill。
        if service.supportsConcurrentIsolatedRequests {
            return LLMRequestOptions(enableThinking: false, isolated: true)
        }
        // 主模型必须支持独立会话才允许后台调用；辅助模型可用普通会话兜底。
        return isMain ? nil : .default
    }

    /// 后台辅助任务的统一 LLM 入口（事实抽取 / 经验蒸馏 / 记忆整理 /
    /// RAG 检索浓缩）。折叠摘要已改为逐轮自带 summary 的确定性折叠。
    ///
    /// 这些任务影响整体功能（记忆/检索质量），因此**辅助模型优先、主模型
    /// 兜底**：辅助不可用时走主模型 isolated 副本（关闭 thinking、不碰主
    /// 会话 KV）；主模型连 isolated 都不支持时任务跳过。章节目录摘要不属
    /// 于此类——它是锦上添花，只用辅助模型（见 BookSummaryCoordinator）。
    private func collectChat(_ messages: [ChatMessage],
                             temperature: Double,
                             maxOutputChars: Int? = nil) async -> String {
        let service = auxLLM ?? llm
        guard let options = Self.backgroundRequestOptions(for: service,
                                                          isMain: service === llm) else {
            log("[llm] 主模型不支持独立会话，跳过后台调用")
            return ""
        }
        var output = ""
        do {
            for try await event in service.chatStream(messages: messages, tools: [],
                                                      temperature: temperature,
                                                      options: options) {
                // AsyncThrowingStream 的迭代不会自动感知 Task 取消；主动退出后
                // 流销毁会触发 onTermination，进而取消底层 MLX 生成。
                if Task.isCancelled { break }
                if event.kind == .content {
                    output += event.content
                    // 2B 模型偶尔无视 prompt 的长度约束把输入整段复述回来；
                    // 摘要类任务靠输出侧提前断流止损（断流即取消底层生成），
                    // 而不是等它把几千字生成完再截断。
                    if let maxOutputChars, output.count >= maxOutputChars {
                        log("[llm] 后台输出超过 \(maxOutputChars) 字符，提前终止生成")
                        break
                    }
                }
                if event.kind == .done { break }
            }
        } catch is CancellationError {
            // 前台请求抢占，后台任务主动让出 GPU。
        } catch AgentError.cancelled {
            // 同上：MLX 服务会把取消映射成 AgentError.cancelled。
        } catch {
            log("[llm] 后台调用失败: \(error.localizedDescription)")
        }
        // 辅助模型默认（`aux_llm_kv_reuse=false`）在调用结束后丢弃 KV：后台摘要 /
        // 事实抽取的内容每次都不同、跨调用命中率低，长 KV 常驻不划算；
        // 开启复用后保留缓存，相同前缀（system prompt）可跨调用复用。
        // 主模型（兜底路径）的常驻会话缓存始终不能在这里清。
        if service !== llm, !config.auxKvReuse {
            (service as? KVCacheInvalidating)?.invalidateKVCache()
        }
        return output.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: 日志

    func log(_ line: String) {
        callbacks.onLog(line)
    }

    func logToolResult(_ name: String, _ result: ToolResult) {
        // 结构化错误分类写入日志/trace：让离线诊断能区分「可重试/参数错误/
        // 超时但副作用未知」，而不是只在 ToolResult 里留一个死字段。
        let kind = result.errorKind?.rawValue ?? "-"
        // 结果正文/错误可能回显 token、Authorization 或 PEM；写日志前统一脱敏。
        // 原始 result 仍按原样返回给内核，不影响工具语义。
        let safe = LogRedactor.redact(result)
        let line = "[tool] \(name) -> success=\(safe.success) out_len=\(safe.output.count) "
            + "error_kind=\(kind) err=\(String(safe.error.prefix(120)))"
        log(line)
        // 工具执行结果同时落日志文件：UI 日志面板不持久化，事后无法定位
        // 「模型说调用了工具但没执行」这类问题。
        AgentLog.info(line)
        if !result.success {
            AgentTrace.record(phase: "tool_error", detail: "name=\(name) kind=\(kind)")
        }
    }

    private static func dayString() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"
        return formatter.string(from: Date())
    }

    private static func timestamp() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return formatter.string(from: Date())
    }

    private static func timeString() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm"
        return formatter.string(from: Date())
    }
}
