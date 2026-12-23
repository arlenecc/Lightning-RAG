import Foundation

// MARK: - 参数辅助

private extension Dictionary where Key == String, Value == JSONValue {
    func trimmedString(_ key: String) -> String {
        (self[key]?.stringValue ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    func boundedInt(_ key: String, default defaultValue: Int, range: ClosedRange<Int>) -> Int {
        let value = self[key]?.intValue ?? defaultValue
        return Swift.min(Swift.max(value, range.lowerBound), range.upperBound)
    }

    func stringList(_ key: String) -> [String] {
        guard let raw = self[key] else { return [] }
        if let array = raw.arrayValue {
            return array.compactMap(\.stringValue)
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
        }
        if let text = raw.stringValue {
            return text.split(whereSeparator: { $0 == "," || $0 == "，" || $0 == "\n" })
                .map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
        }
        return []
    }
}

private func rounded(_ value: Double) -> Double {
    (value * 10_000).rounded() / 10_000
}

// MARK: - 技能检索意图

/// 区分「列举有哪些技能」与「挑一个技能来使用」两种意图。
/// 前者应返回 topK 全部候选，不能被 pickSkill 裁成 1 个（实测用户问
/// 「你有哪些辅助思考类的技能」时，语义检索已召回 5 个，却被裁成 1 个
/// 反复返回同一个 bdi-mental-states，空跑 17 分钟结论反而更差）。
enum SkillQueryIntent {
    /// 列举 / 清单类问题：跳过 pickSkill 裁剪与「列举类完成度拦截」。
    static func isEnumeration(_ text: String) -> Bool {
        let lower = text.lowercased()
        let patterns = [
            "有哪些", "有哪几", "什么技能", "哪些技能", "列出", "列举",
            "全部技能", "所有技能", "技能清单", "技能列表", "目录",
            "都有什么", "都有哪", "show all", "list all", "list skills",
            "what skills", "which skills", "enumerate",
        ]
        if patterns.contains(where: { lower.contains($0) }) { return true }
        // 单独的 "list" 词（如 "list" / "skill list"）
        return lower == "list" || lower.hasSuffix(" list") || lower.contains("skill list")
    }

    /// query 含中日韩字符：关键词索引（英文 token）易 hits=0，需补召回。
    static func hasCJK(_ text: String) -> Bool {
        text.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }
    }
}

// MARK: - skill_search

/// 关键词技能检索工具：等价于 Python `SkillSearchTool`。
///
/// 注意：本工具**不得**声明 `op` 参数。它是 `skill_tools` 组合工具的子命令，
/// 组合工具独占 `op` 键并在分发前将其删除；早期版本自带的 `op`(search/list)
/// 因此永远收不到，`list` 动作实际失效。现在 `list` 由 `SkillListTool` 承担，
/// 这里只做关键词检索。
public final class SkillSearchTool: AgentTool {
    public let name = "skill_search"
    public let description = "混合检索全部技能（blink int8 稠密 60% + shimmer-multilingual 稀疏 40% 加权 RRF）；返回 top3 名称/描述/路径。"
    public let parameters: JSONValue = .object([
        "type": .string("object"),
        "properties": .object([
            "query": .object([
                "type": .string("string"),
                "description": .string("用用户原始措辞描述要找的技能"),
            ]),
            "top_k": .object([
                "type": .string("integer"),
                "description": .string("返回条数，默认 3，范围 1-5"),
            ]),
        ]),
        "required": .array([.string("query")]),
    ])

    private let manager: SkillManager
    private let staticRetriever: SkillStaticRetriever?
    /// 决策模型判定器：检索结果在返回模型加载使用前，按问句/对话状态筛选。
    private let judge: SkillDecisionJudge?
    private let contextProvider: (() -> (question: String, state: String))?

    public init(config: AgentConfig,
                callbacks: AgentCallbacks? = nil,
                registry: ToolRegistry? = nil,
                manager: SkillManager? = nil,
                staticRetriever: SkillStaticRetriever? = nil,
                judge: SkillDecisionJudge? = nil,
                contextProvider: (() -> (question: String, state: String))? = nil) {
        self.manager = manager ?? SkillManager(workspace: config.workspace)
        self.staticRetriever = staticRetriever
        self.judge = judge
        self.contextProvider = contextProvider
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        // 兼容旧调用方：若仍传 op=list / skill_op=list，转发给共享实现。
        let legacy = args.trimmedString("skill_op").isEmpty
            ? args.trimmedString("op") : args.trimmedString("skill_op")
        if legacy == "list" { return listAllSkills(manager) }

        let query = args.trimmedString("query")
        guard !query.isEmpty else { return .fail("缺少参数: query") }
        let topK = args.boundedInt("top_k", default: SkillStaticStore.defaultTopK, range: 1...5)
        var hits = await staticRetriever?.search(query: query, topK: topK) ?? []
        if hits.isEmpty {
            // 静态向量库未就绪（blink/shimmer 模型尚未就绪）时兜底：直接从技能
            // 目录扫描 + 词面匹配。候选来自 SKILL.md 内存扫描（非旧 json 索引），
            // 仍交给判定器二次筛选，避免技能系统在模型缺失时彻底失效。
            hits = fallbackHits(query: query, topK: topK)
        }

        let names = hits.map(\.name).joined(separator: ",")
        AgentLog.info("[skill] 混合检索 query=\(String(query.prefix(80))) top=\(topK) "
            + "hits=\(hits.count) names=\(names)")
        // 列举类问题（有哪些/列出/list）返回全部候选，不能被 pickSkill 裁成 1 个；
        // 只有「挑一个技能来使用」的场景才做单技能选择。
        let ctx = contextProvider?()
        let isEnumeration = ctx.map { SkillQueryIntent.isEnumeration($0.question) } ?? false
        if let judge, !hits.isEmpty, !isEnumeration, let ctx {
            let candidates = hits.map {
                (name: $0.name, description: $0.description, tags: $0.tags)
            }
            if let picked = await judge.pickSkill(question: ctx.question,
                                                  conversationState: ctx.state,
                                                  candidates: candidates) {
                if picked < 0 || picked >= hits.count {
                    AgentLog.info("[skill] 判定结果：无合适技能，拦截加载")
                    return .ok("根据当前问句和对话状态，没有合适的技能需要使用。")
                }
                hits = [hits[picked]]
                AgentLog.info("[skill] 判定选中 name=\(hits[0].name)")
            }
        }
        if hits.isEmpty {
            return .ok("找不到匹配的技能。")
        }
        // 只给候选的名称、描述与文件路径，由模型自行决定最终使用哪一个。
        let payload: JSONValue = .array(hits.map { hit in
            .object([
                "name": .string(hit.name),
                "description": .string(hit.description),
                "path": .string(hit.directory),
            ])
        })
        return .ok(payload.jsonString(pretty: true))
    }

    /// 静态向量库未就绪时的兜底：从技能目录扫描并按词面分数排序。
    /// 返回的候选仍会经过 judge 二次筛选，保持与混合检索一致的加载门槛。
    private func fallbackHits(query: String, topK: Int) -> [SkillSearchHit] {
        let scored = manager.matchScoredAll(query)
        var ordered = scored.map(\.skill)
        let seen = Set(ordered.map(\.id))
        ordered.append(contentsOf: manager.list().filter { !seen.contains($0.id) })
        AgentLog.info("[skill] 静态检索未就绪，回退词面扫描 query=\(String(query.prefix(80))) "
            + "candidates=\(ordered.count)")
        return Array(ordered.prefix(topK)).map { skill in
            SkillSearchHit(
                skillKey: skill.id, name: skill.name, description: skill.description,
                keywords: skill.keywords, tags: skill.tags,
                directory: skill.directory, entry: skill.entry,
                score: 0, denseScore: 0, sparseScore: 0)
        }
    }
}

// MARK: - skill_list

/// 列出全部已保存技能。作为 `skill_tools(op="list")` 的子命令独立存在，
/// 避免任何子工具再声明与组合工具 `op` 同名的参数。
public final class SkillListTool: AgentTool {
    public let name = "skill_list"
    public let description = "列出全部技能（含下载/内置，最多展示 50 个；名称、路径、描述）。"
    public let parameters: JSONValue = .object([
        "type": .string("object"),
        "properties": .object([:]),
        "required": .array([]),
    ])

    private let manager: SkillManager

    public init(config: AgentConfig,
                callbacks: AgentCallbacks? = nil,
                registry: ToolRegistry? = nil,
                manager: SkillManager? = nil) {
        self.manager = manager ?? SkillManager(workspace: config.workspace)
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        listAllSkills(manager)
    }
}

/// `list` 动作的共享实现（原 `SkillSearchTool(op="list")` 分支）。
private func listAllSkills(_ manager: SkillManager) -> ToolResult {
    let skills = manager.scan(force: true)
    AgentLog.info("[skill] 列出技能 total=\(skills.count)")
    if skills.isEmpty {
        return .ok("暂无已保存的技能。")
    }
    let compact: [JSONValue] = skills.prefix(50).map { skill in
        .object([
            "name": .string(skill.name),
            "path": .string(skill.directory),
            "description": .string(String(skill.description.prefix(100))),
        ])
    }
    var output = JSONValue.array(compact).jsonString(pretty: true)
    if skills.count > 50 {
        output += "\n… (共 \(skills.count) 个技能，仅显示前 50 个；用 skill_tools(op=\"search\") + query 精确查找)"
    }
    return .ok(output)
}

// MARK: - skill_load

/// 技能加载工具：等价于 Python `SkillLoadTool`。
public final class SkillLoadTool: AgentTool {
    public let name = "skill_load"
    public let description = "按目录加载技能的完整说明（默认 SKILL.md）。path 为技能目录相对路径，也可传 name 按技能名解析。"
    public let parameters: JSONValue = .object([
        "type": .string("object"),
        "properties": .object([
            "path": .object([
                "type": .string("string"),
                "description": .string("技能目录相对路径，例如 my-skill 或 nested/my-skill"),
            ]),
            "entry": .object([
                "type": .string("string"),
                "description": .string("入口文件名，默认 SKILL.md"),
            ]),
        ]),
        "required": .array([.string("path")]),
    ])

    private let manager: SkillManager
    private let judge: SkillDecisionJudge?
    private let contextProvider: (() -> (question: String, state: String))?

    public init(config: AgentConfig,
                callbacks: AgentCallbacks? = nil,
                registry: ToolRegistry? = nil,
                manager: SkillManager? = nil,
                judge: SkillDecisionJudge? = nil,
                contextProvider: (() -> (question: String, state: String))? = nil) {
        self.manager = manager ?? SkillManager(workspace: config.workspace)
        self.judge = judge
        self.contextProvider = contextProvider
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        var rawPath = args.trimmedString("path")
        if rawPath.isEmpty {
            // CompositeTool 把所有子命令参数合并进同一 schema，`save` 的 `name`
            // 与 `load` 的 `path` 同时可见；模型按用户口吻填 `name` 时，解析成
            // 对应技能目录的相对路径，避免 "缺少参数: path" 白跑一轮。
            let name = args.trimmedString("name")
            if !name.isEmpty {
                rawPath = manager.load(name: name)?.directory ?? name
            }
        }
        guard !rawPath.isEmpty else { return .fail("缺少参数: path") }
        // 兜底判定：即使模型跳过 search 直接 load，也要按问句/对话状态判定是否合适。
        if let judge, let ctx = contextProvider?(),
           let skill = manager.list().first(where: {
               $0.directory == rawPath || $0.name == rawPath
           }) {
            let candidate = (name: skill.name, description: skill.description, tags: skill.tags)
            if let ok = await judge.isAppropriate(question: ctx.question,
                                                  conversationState: ctx.state,
                                                  skill: candidate), !ok {
                AgentLog.info("[skill] load 判定不合适，禁止加载 name=\(skill.name)")
                return .fail("根据当前问句和对话状态，该技能不合适，已禁止加载使用。")
            }
        }
        guard !(rawPath as NSString).isAbsolutePath,
              !(rawPath as NSString).pathComponents.contains("..") else {
            return .fail("path 必须是技能目录相对路径")
        }

        var entry = args.trimmedString("entry")
        if entry.isEmpty { entry = "SKILL.md" }
        guard !(entry as NSString).isAbsolutePath,
              !(entry as NSString).pathComponents.contains("..") else {
            return .fail("entry 必须是技能目录内的相对文件名")
        }

        if let directory = manager.resolveSkillDirectory(rawPath) {
            var candidates = [entry]
            if entry == "SKILL.md" { candidates.append("prompt.md") }
            for name in candidates {
                if let content = manager.readFile(inDirectory: directory, entry: name) {
                    let resolvedBase = URL(fileURLWithPath: manager.skillsDirectory)
                        .resolvingSymlinksInPath().path
                    let external = !(directory == resolvedBase || directory.hasPrefix(resolvedBase + "/"))
                    AgentLog.info("[skill] 加载 path=\(rawPath) entry=\(name) "
                        + "chars=\(content.count) external=\(external)")
                    return .ok(external ? "[external skill: \(directory)]\n\n\(content)" : content)
                }
            }
        }
        AgentLog.info("[skill] 加载失败 path=\(rawPath) entry=\(entry)")
        return .fail("技能不存在或入口文件缺失: \(rawPath)")
    }
}

// MARK: - skill_save

/// 技能保存工具：等价于 Python `SkillSaveTool`。
public final class SkillSaveTool: AgentTool {
    public let name = "skill_save"
    public let description = "把可复用流程保存为技能（写入 .agent/skills/<slug>/SKILL.md；"
        + "主技能目录为 workspace/skills 时同时镜像）。仅当计划至少 3 步、"
        + "用户中途纠正或补充要求并全部完成时允许新建；更新已有技能不受限；"
        + "定时任务/无人值守任务不允许新建。"
    public let capabilities = ToolCapabilities(
        sideEffects: [.workspaceWrite, .modelState], idempotent: false, sharesModel: true)
    public let parameters: JSONValue = .object([
        "type": .string("object"),
        "properties": .object([
            "name": .object([
                "type": .string("string"),
                "description": .string("技能名称（会转成目录 slug）"),
            ]),
            "description": .object([
                "type": .string("string"),
                "description": .string("一句话说明技能用途"),
            ]),
            "when_to_use": .object([
                "type": .string("string"),
                "description": .string("适用场景"),
            ]),
            "steps": .object([
                "type": .string("string"),
                "description": .string("可复用的操作步骤"),
            ]),
            "pitfalls": .object([
                "type": .string("string"),
                "description": .string("注意事项 / 踩坑记录"),
            ]),
            "tags": .object([
                "type": .string("string"),
                "description": .string("逗号分隔的检索标签（可选）"),
            ]),
        ]),
        "required": .array([.string("name"), .string("description"), .string("steps")]),
    ])

    private let manager: SkillManager
    private let staticRetriever: SkillStaticRetriever?
    private weak var registry: ToolRegistry?
    private let legacySkillsDirectory: String

    public init(config: AgentConfig,
                callbacks: AgentCallbacks? = nil,
                registry: ToolRegistry? = nil,
                manager: SkillManager? = nil,
                staticRetriever: SkillStaticRetriever? = nil) {
        let resolvedManager = manager ?? SkillManager(workspace: config.workspace)
        self.manager = resolvedManager
        self.registry = registry
        self.legacySkillsDirectory = URL(fileURLWithPath: config.workspace)
            .appendingPathComponent(".agent")
            .appendingPathComponent("skills")
            .path
        self.staticRetriever = staticRetriever
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        let name = args.trimmedString("name")
        let description = args.trimmedString("description")
        guard !name.isEmpty else { return .fail("缺少参数: name") }
        guard !description.isEmpty else { return .fail("缺少参数: description") }

        let whenToUse = args.trimmedString("when_to_use")
        let steps = args.trimmedString("steps")
        let pitfalls = args.trimmedString("pitfalls")
        let tags = args.stringList("tags")
        guard !steps.isEmpty else { return .fail("steps is required") }

        // 学习门控只限制「新建」：计划至少 3 步、用户中途纠正/补充过，
        // 且全部完成，才允许沉淀新技能；修订已有技能不受限。
        let isUpdate = manager.hasSkill(named: name)
        AgentLog.info("[skill] 保存请求 name=\(name) update=\(isUpdate)")
        if !isUpdate {
            if registry?.isUnattended == true {
                AgentLog.info("[skill] 保存被拒绝 name=\(name) 原因=无人值守")
                return .fail("定时任务/无人值守任务不允许新建技能。")
            }
            guard let session = registry?.session,
                  session.isSkillLearningEligible() else {
                AgentLog.info("[skill] 保存被拒绝 name=\(name) 原因=计划/介入条件不满足")
                return .fail("技能保存被拒绝：只有计划至少 3 步、用户中途纠正或补充要求、"
                    + "并且所有步骤都已完成的任务，才允许固化新技能。"
                    + "模型一轮直接完成的简单任务无需保存。")
            }
        }

        do {
            let skill = try manager.save(name: name,
                                         description: description,
                                         whenToUse: whenToUse,
                                         steps: steps,
                                         pitfalls: pitfalls,
                                         tags: tags)
            staticRetriever?.markStale()
            let mirrored = URL(fileURLWithPath: legacySkillsDirectory)
                .appendingPathComponent(skill.directory)
                .appendingPathComponent("SKILL.md")
                .path
            var note = "下次可用 skill_tools(op=\"search\") 混合检索召回（SQLite 索引会自动增量同步）"
            if FileManager.default.fileExists(atPath: mirrored) {
                note += "；已镜像到 \(mirrored) 以便关键词检索命中"
            }
            AgentLog.info("[skill] 已保存 name=\(skill.name) update=\(isUpdate) "
                + "path=\(skill.absolutePath) chars=\(skill.body.count)")
            return .ok("skill saved: \(skill.absolutePath)\n\(note)。")
        } catch {
            AgentLog.warning("[skill] 保存失败 name=\(name): \(error.localizedDescription)")
            return .fail("技能保存失败: \(error.localizedDescription)")
        }
    }
}
