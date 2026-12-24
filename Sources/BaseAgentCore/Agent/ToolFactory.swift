import Foundation

/// 工具注册表工厂：集中装配所有原生工具、别名与 MCP 工具。
public enum AgentToolFactory {

    /// 创建已注册全部本地工具的注册表。RAG 引擎由 Agent 注入，保证工具与
    /// 系统提示看到同一实例。
    public static func build(config: AgentConfig,
                             callbacks: AgentCallbacks,
                             session: Session,
                             ragEngine: RAGEngine,
                             skillManager: SkillManager,
                             skillIndex: SkillIndex,
                             skillRetriever: SkillRetriever,
                             skillStaticRetriever: SkillStaticRetriever? = nil,
                             checkpointCompressor: ((String) async -> String?)? = nil,
                             multiZoneSearch: RagSearchTool.SearchHandler? = nil,
                             extraOutlineEngines: [RAGEngine] = [],
                             extraOutlineEngineProvider: (() -> [RAGEngine])? = nil,
                             zoneSummaryProvider: RagStatusTool.ZoneSummaryProvider? = nil,
                             skillJudge: SkillDecisionJudge? = nil,
                             skillContextProvider: (() -> (question: String, state: String))? = nil,
                             memWikiStore: MemWikiStore? = nil,
                             sopTracker: SOPReadTracker = SOPReadTracker()) -> ToolRegistry {
        let registry = ToolRegistry(config: config, callbacks: callbacks)
        registry.session = session
        registry.ragEngine = ragEngine
        // 改进5：file_read 使用调用方（Agent）持有的 tracker，reset() 才能清空。
        let sharedSOPTracker = sopTracker

        var tools: [AgentTool] = []

        // 文件操作 → file_tools（op: read/write/modify/patch/list/search）。
        let fileModify = FileModifyTool(config: config, callbacks: callbacks, registry: registry)
        tools.append(CompositeTool(
            name: "file_tools",
            description:
                "Workspace file operations. Choose the action via `op`:\n"
                + "- op=\"read\": read a text file (path, offset, limit, line_numbers); returns "
                + "lines, optionally numbered for precise patching.\n"
                + "- op=\"write\": overwrite or create a file (path, content).\n"
                + "- op=\"modify\" (alias \"patch\"): replace the first occurrence of `old` with "
                + "`new` (path, old, new, replace_all).\n"
                + "- op=\"list\": list directory entries in batches of 100 "
                + "(path, glob, recursive, max_depth, batch). Result reports total entries "
                + "and total batches; returns batch 1 by default. Request batch=2,3,… "
                + "to enumerate all entries.\n"
                + "- op=\"search\": regex-search file contents, returns \"path:line: text\" "
                + "(pattern, path, glob, case_sensitive, context, max_results).",
            subcommands: [
                ("read", FileReadTool(config: config, callbacks: callbacks, registry: registry,
                                      sopTracker: sharedSOPTracker)),
                ("write", FileWriteTool(config: config, callbacks: callbacks, registry: registry)),
                ("modify", fileModify),
                ("patch", fileModify),
                ("list", FileListTool(config: config, callbacks: callbacks, registry: registry)),
                ("search", FileSearchTool(config: config, callbacks: callbacks, registry: registry)),
            ]))

        // 网络 → web_scan（op: scan/render）；webexec_js 已删除。
        tools.append(CompositeTool(
            name: "web_scan",
            description:
                "Fetch or render a web page. Choose via `op`:\n"
                + "- op=\"scan\" (default): fetch a URL and return visible text (HTML stripped); "
                + "auto-renders JS-driven pages with the built-in WebKit (url, raw, render).\n"
                + "- op=\"render\": explicit WebKit render — wait for a CSS selector, run JS, "
                + "return text / rendered HTML / script result / screenshot "
                + "(url, wait_ms, wait_selector, script, raw_html, screenshot).",
            subcommands: [
                ("scan", WebScanTool(config: config, callbacks: callbacks, registry: registry)),
                ("render", WebRenderTool(config: config, callbacks: callbacks, registry: registry)),
            ],
            defaultOp: "scan"))

        // 长期记忆 → long_memory（op: search/read/list/write/graph）。
        // search/read/list/write 走 memwiki 的 FTS5 BM25 加权检索并回读 markdown 原文；
        // graph 保留旧实体关系图兼容。
        let wikiStore = memWikiStore ?? (try? MemWikiStore(workspace: config.workspace))
        tools.append(CompositeTool(
            name: "long_memory",
            description:
                "Long-term memory wiki (FTS5 BM25 weighted). Choose via `op`:\n"
                + "- op=\"search\": jieba MixSegment + bm25(title 10 / tags 5 / links 3 / body 1) "
                + "search of memwiki, returning full markdown originals for model reference. "
                + "Use the user's original wording for query.\n"
                + "- op=\"read\": read one wiki markdown by path.\n"
                + "- op=\"list\": list wiki entries.\n"
                + "- op=\"write\": save a reusable memory as a wiki entry.\n"
                + "- op=\"graph\": legacy entity/relation/observation graph operations.",
            subcommands: [
                ("search", MemWikiSearchTool(store: wikiStore)),
                ("read", MemWikiReadTool(store: wikiStore)),
                ("list", MemWikiListTool(store: wikiStore)),
                ("write", MemWikiWriteTool(store: wikiStore)),
                ("graph", MemoryGraphTool(config: config, callbacks: callbacks, registry: registry)),
            ]))

        // 技能 → skill_tools（op: search/load/save/list）。
        // search 统一走 blink int8 + shimmer 稀疏加权 RRF 混合检索，不再区分关键词/语义。
        let staticSkillRetriever = skillStaticRetriever
            ?? (try? SkillStaticRetriever(config: config, manager: skillManager))
        tools.append(CompositeTool(
            name: "skill_tools",
            description:
                "Reusable skills. Choose via `op`:\n"
                + "- op=\"search\": hybrid search of all skills (blink int8 dense 60% + "
                + "shimmer-multilingual sparse 40% weighted RRF, top3); "
                + "use the user's original wording for query.\n"
                + "- op=\"load\": load the chosen skill's full SKILL.md (path or name, entry). "
                + "The kernel injects it untruncated and generates an execution plan from its steps.\n"
                + "- op=\"save\": save a reusable workflow as a skill "
                + "(name, description, steps, when_to_use, pitfalls, tags).\n"
                + "- op=\"list\": list all saved skills (no arguments).",
            subcommands: [
                ("search", SkillSearchTool(config: config, callbacks: callbacks, registry: registry,
                                           manager: skillManager,
                                           staticRetriever: staticSkillRetriever, judge: skillJudge,
                                           contextProvider: skillContextProvider)),
                ("list", SkillListTool(config: config, callbacks: callbacks, registry: registry,
                                       manager: skillManager)),
                ("load", SkillLoadTool(config: config, callbacks: callbacks, registry: registry,
                                       manager: skillManager,
                                       judge: skillJudge, contextProvider: skillContextProvider)),
                ("save", SkillSaveTool(config: config, callbacks: callbacks, registry: registry,
                                       manager: skillManager,
                                       staticRetriever: staticSkillRetriever)),
            ]))

        // 知识库 → rag_tools（op: search/outline/status/ingest）。
        tools.append(CompositeTool(
            name: "rag_tools",
            description:
                "Local knowledge-base (RAG). Prefer this over web for domain/factual questions — "
                + "search ALL mounted partitions by default; do NOT skip RAG just because one "
                + "library seems unrelated, and do NOT set `source` unless targeting one "
                + "document/partition explicitly. Choose via `op`:\n"
                + "- op=\"search\": retrieve relevant chunks (query, source, top_k); "
                + "use the user's original wording for query. Top-ranked chunks are returned "
                + "in the tool result; all retrieved chunks are also shown "
                + "to the user as citation bubbles. If insufficient, re-search with different "
                + "wording.\n"
                + "- op=\"outline\": view chapter outline/summaries of ONE known document "
                + "(book_name). Do NOT use it to list documents or count a partition's books.\n"
                + "- op=\"status\": THE entry point for ANY request to list/count/enumerate "
                + "indexed documents ('what documents are in the KB', 'list all docs', 'what does "
                + "partition X contain'). Returns every partition's document-name list plus index "
                + "status. Never use op=\"search\" or op=\"outline\" for document lists.\n"
                + "- op=\"ingest\": build/update the index (force).\n"
                + "- op=\"rebuild_outline\": rebuild ONE document's chapter outline "
                + "from cached markdown (book_name); does not re-OCR or re-chunk.",
            subcommands: [
                ("search", RagSearchTool(config: config, callbacks: callbacks, registry: registry,
                                         engine: ragEngine, searchHandler: multiZoneSearch)),
                ("outline", RagOutlineTool(config: config, callbacks: callbacks, registry: registry,
                                           engine: ragEngine, extraEngines: extraOutlineEngines,
                                           extraEngineProvider: extraOutlineEngineProvider)),
                ("status", RagStatusTool(config: config, callbacks: callbacks, registry: registry,
                                         engine: ragEngine,
                                         zoneSummaryProvider: zoneSummaryProvider)),
                ("ingest", RagIngestTool(config: config, callbacks: callbacks, registry: registry,
                                         engine: ragEngine)),
                ("rebuild_outline", RagRebuildOutlineTool(
                    config: config, callbacks: callbacks, registry: registry,
                    engine: ragEngine)),
            ],
            // 模型偶尔漏传 op：带 query 时按检索处理，避免直接报 unknown op。
            queryDefaultOp: "search"))

        // 定时任务：任务清单落盘到 workspace，ScheduleRunner 由 App 启动。
        let scheduleStore = ScheduleStore(
            path: ToolSupport.stateFile("schedules.json", workspace: config.workspace))
        let scheduleRunner = ScheduleRunner(store: scheduleStore)
        registry.scheduleStore = scheduleStore
        registry.scheduleRunner = scheduleRunner

        // 未合并的独立工具。
        let standaloneTools: [AgentTool] = [
            WebSearchTool(config: config, callbacks: callbacks, registry: registry),
            RecallHistoryTool(config: config),
            CodeRunTool(config: config, callbacks: callbacks, registry: registry),
            ShellRunTool(config: config, callbacks: callbacks, registry: registry),
            AskUserTool(config: config, callbacks: callbacks, registry: registry),

            UpdateWorkingCheckpointTool(config: config, callbacks: callbacks, registry: registry,
                                        compressor: checkpointCompressor),
            StartLongTermUpdateTool(config: config, callbacks: callbacks, registry: registry),
            UpdatePlanTool(config: config, callbacks: callbacks, registry: registry),
            ScheduleTaskTool(config: config, callbacks: callbacks, registry: registry,
                             store: scheduleStore, runner: scheduleRunner),
        ]
        tools.append(contentsOf: standaloneTools)

        registry.registerAll(tools)
        return registry
    }

    /// 连接配置中的 MCP 服务并注册其工具。失败只记录日志，不阻塞 Agent 启动。
    ///
    /// `onToolsChanged` 在服务端推送 `notifications/tools/list_changed` 后调用，
    /// 供上层失效工具 schema 缓存。
    @discardableResult
    public static func connectMCP(config: AgentConfig,
                                  callbacks: AgentCallbacks,
                                  registry: ToolRegistry,
                                  onToolsChanged: (() -> Void)? = nil) async -> [MCPClient] {
        var clients: [MCPClient] = []
        for server in config.mcpServers {
            let client = MCPClient(
                config: server,
                toolCallTimeout: TimeInterval(config.mcpToolCallTimeoutSeconds))
            // 自动重连后的首次调用走主循环同一套确认策略：headless 默认拒绝，
            // AutoConfirmCallbacks 显式放行；带 _idempotencyKey 的调用可跳过。
            client.setReconnectAuthorizer { [weak callbacks] _, toolName in
                guard let callbacks else { return false }
                return callbacks.confirm(
                    "MCP 服务 '\(server.name)' 已自动重连。首次调用工具 \(toolName) "
                    + "可能产生重复副作用，是否继续？")
            }
            do {
                try await client.start()
                try await client.refreshTools()
                let names = MCPToolNameBox()
                let registered = installMCPTools(
                    client: client, serverName: server.name,
                    definitions: client.listTools(), registry: registry, names: names)
                client.onToolsChanged = { [weak client, weak registry, weak callbacks] definitions in
                    guard let client, let registry else { return }
                    let count = installMCPTools(
                        client: client, serverName: server.name,
                        definitions: definitions, registry: registry, names: names)
                    callbacks?.onLog("[mcp] \(server.name) 工具清单已更新，当前 \(count) 个工具")
                    onToolsChanged?()
                }
                clients.append(client)
                callbacks.onLog("[mcp] \(server.name) 已连接，注册 \(registered) 个工具")
            } catch {
                client.stop()
                callbacks.onLog("[mcp] \(server.name) 连接失败: \(error.localizedDescription)")
            }
        }
        return clients
    }

    /// 注册并同步 MCP 工具；刷新时移除服务端已删除的工具。
    @discardableResult
    private static func installMCPTools(client: MCPClient, serverName: String,
                                        definitions: [JSONValue], registry: ToolRegistry,
                                        names: MCPToolNameBox) -> Int {
        let previous = names.snapshot
        var newTools: [String: AgentTool] = [:]
        for definition in definitions {
            guard let plain = MCPTool(client: client, definition: definition,
                                      serverName: serverName, prefixName: false) else {
                continue
            }
            var chosen: AgentTool = plain
            // 与内置/其它服务重名时加前缀；如果冲突的是本服务上一版的同名工具，
            // 允许直接覆盖（这正是刷新场景）。
            if registry.get(plain.name) != nil, !previous.contains(plain.name) {
                guard let prefixed = MCPTool(client: client, definition: definition,
                                             serverName: serverName, prefixName: true),
                      registry.get(prefixed.name) == nil else {
                    AgentLog.warning("MCP \(serverName): 工具名冲突，已跳过 \(plain.name)")
                    continue
                }
                chosen = prefixed
            }
            newTools[chosen.name] = chosen
        }
        for stale in previous.subtracting(newTools.keys) {
            registry.unregister(stale)
        }
        registry.registerAll(Array(newTools.values))
        names.replace(Set(newTools.keys))
        return newTools.count
    }
}

/// 记录某个 MCP 服务上一版注册过的工具名（刷新时用于清理）。
private final class MCPToolNameBox: @unchecked Sendable {
    private let lock = NSLock()
    private var names: Set<String> = []

    var snapshot: Set<String> {
        lock.lock(); defer { lock.unlock() }
        return names
    }

    func replace(_ newNames: Set<String>) {
        lock.lock(); names = newNames; lock.unlock()
    }
}
