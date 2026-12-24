import Foundation

/// 记忆 Wiki 的抽取与 Dreaming 整理。
///
/// 严格区分「不进记忆」与「值得存」：
/// - 不进：工具原始输出、中间推理链、寒暄、一次性临时数值、没有教训的失败尝试、
///   密钥/凭证/敏感个人信息、未经确认的推断；
/// - 值得存：会改变未来决策/行为的信息（含双时间轴与 TTL）、不问就得不到/推不出的信息、
///   纠正/指令、约束/负面记忆、流程性记忆、稳定画像/偏好、实体与别名、情节摘要、任务状态。
///
/// 抽取时必须对比已有相关记忆，避免重复和矛盾；明确允许抽取器什么都不输出。
public enum MemWikiLifecycle {

    /// 确定性排除：密钥、凭证、敏感个人信息、工具原始输出/推理链的常见形态。
    /// 即使抽取模型误判，这些也绝不落盘。
    static func shouldExclude(_ text: String) -> Bool {
        let lower = lowercased(text)
        let forbidden = [
            "api_key", "apikey", "secret_key", "access_token", "bearer ",
            "password", "passwd", "private_key", "-----begin",
            "sk-", "ghp_", "github_pat_", "aws_secret", "身份证号", "银行卡号",
            "手机号:", "验证码", "密码:", "token=", "authorization:",
            "<tool_data", "<thinking>", "tool_result", "raw_output",
        ]
        if forbidden.contains(where: { lower.contains($0) }) { return true }
        // 系统提示 / 工具清单 / 助手自身能力说明属于每次都随 prompt 提供的固有信息，
        // 不是「用户独有、不问就得不到」的长期记忆，绝不入库。
        let systemPromptMarkers = [
            "工具列表", "工具分类", "能力概览", "典型使用场景", "操作确认机制",
            "base-agent", "基座智能体", "知识库分区", "交互协议", "行动原则",
            "任务推进", "<summary>", "@@system", "@@tool", "@@turn-prompt",
            "具备代码执行、文件操作", "操作机制", "使用场景",
        ]
        if systemPromptMarkers.contains(where: { lower.contains($0) }) { return true }
        // 超长的 JSON / 堆栈 / 数据边界块才视为工具原始输出；
        // 流程性记忆里可能包含简短 JSON 配方，不能仅凭 400 字 + 花括号误杀。
        if text.count > 8_000, text.contains("{"), text.contains("\"") { return true }
        return false
    }

    /// 防御性清洗：即使调用方传入未剥离的 raw_session 或 allDigestLines，
    /// 也只保留 `@@USER` / `@@AGENT` 与纯对话正文，剥离 `@@SYSTEM`、
    /// `@@TURN-PROMPT`、`@@TOOL`、`[System]` 等注入块与工具轨迹。
    public static func sanitizeTranscript(_ raw: String) -> String {
        var kept: [String] = []
        var skipping = false
        for rawLine in raw.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(rawLine)
            if line.hasPrefix("@@") {
                if line.hasPrefix("@@USER") || line.hasPrefix("@@AGENT") {
                    skipping = false
                    kept.append(line)
                } else {
                    skipping = true
                }
                continue
            }
            if line.hasPrefix("[System]") {
                skipping = true
                continue
            }
            if skipping {
                if line.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    skipping = false
                }
                continue
            }
            kept.append(line)
        }
        return kept.joined(separator: "\n")
    }

    /// `profile`（常驻画像）必须是关于用户身份/偏好/价值观的信息，
    /// 防止小模型把助手能力或工具清单误标为常驻画像。
    static func isPlausibleProfile(title: String, body: String) -> Bool {
        let text = (title + " " + body).lowercased()
        let signals = ["用户", "偏好", "喜欢", "不喜欢", "职业", "年龄", "性别",
                       "居住", "收入", "价值观", "兴趣", "要求用", "习惯",
                       "user", "prefers", "likes", "works as", "lives in"]
        return signals.contains { text.contains($0) }
    }

    private static func lowercased(_ text: String) -> String {
        text.lowercased()
    }

    // MARK: 记忆质量护栏（参考 WikiBuilder 的同名机制）

    /// 标题归一化键（忽略大小写与标点空格），用于精确判重。
    public static func normalizedTitleKey(_ title: String) -> String {
        title.lowercased().unicodeScalars
            .filter { CharacterSet.alphanumerics.contains($0) }
            .map { String($0) }.joined()
    }

    /// 正文词项：英文/数字词 + CJK bigram，用于近重复 Jaccard 判定。
    public static func contentTerms(_ text: String) -> Set<String> {
        let cleaned = text.lowercased()
        var terms: Set<String> = []
        for word in cleaned.split(whereSeparator: { !$0.isLetter && !$0.isNumber }) {
            if word.count >= 2 { terms.insert(String(word)) }
        }
        let cjk = cleaned.unicodeScalars
            .filter { (0x4E00...0x9FFF).contains($0.value) }
            .map { Character($0) }
        if cjk.count >= 2 {
            for i in 0..<(cjk.count - 1) { terms.insert(String(cjk[i...i + 1])) }
        }
        return terms
    }

    /// 复写度量（参考 WikiBuilder.copyMetrics）：coverage = 旧文词项被新文覆盖的比例，
    /// novelty = 新文中旧文没有的词项占比。
    public static func copyMetrics(oldBody: String, newBody: String) -> (coverage: Double, novelty: Double) {
        let old = contentTerms(oldBody)
        let new = contentTerms(newBody)
        guard !old.isEmpty, !new.isEmpty else { return (0, 1) }
        let inter = old.intersection(new).count
        return (Double(inter) / Double(old.count),
                Double(new.count - inter) / Double(new.count))
    }

    /// 近重复判定（参考 WikiBuilder.isNearDuplicate / nearDuplicateSlug）：
    /// 标题不同但正文高度雷同或互为子集（换 slug 的复写）的记忆也不应重复入库。
    public static func isNearDuplicate(oldBody a: String, newBody b: String) -> Bool {
        let forward = copyMetrics(oldBody: a, newBody: b)
        let reverse = copyMetrics(oldBody: b, newBody: a)
        // 双向兜住「扩写复写」与「缩水复写」两种形态。
        return (forward.coverage >= 0.80 && forward.novelty <= 0.20)
            || (forward.coverage >= 0.50 && forward.novelty < 0.15)
            || (reverse.coverage >= 0.50 && reverse.novelty < 0.15)
    }

    /// 覆写保护（参考 WikiBuilder.shouldSkipOverwrite）：新正文不足旧正文 60%
    /// 视为丢事实，拒绝覆盖已有记忆。
    public static func shouldSkipOverwrite(oldBody: String, newBody: String) -> Bool {
        let old = oldBody.trimmingCharacters(in: .whitespacesAndNewlines)
        let new = newBody.trimmingCharacters(in: .whitespacesAndNewlines)
        guard old.count >= 80 else { return false }
        return new.count < old.count * 3 / 5
    }

    /// 抽取模型对已有记忆的元评论不是事实，绝不入库。
    public static func hasMetaCommentary(_ text: String) -> Bool {
        let lower = text.lowercased()
        let markers = [
            "duplicate:", "与提供的相关记忆", "与已有记忆一致", "与已有记忆重复",
            "无冲突", "无需更新", "无需新增", "本条不重复", "已存在相同记忆",
            "as an ai", "i cannot",
        ]
        return markers.contains { lower.contains($0) }
    }

    /// 退化正文清理：去除重复行、压掉连续空行，防小模型复读堆叠。
    public static func cleanBody(_ body: String) -> String {
        var lines: [String] = []
        var seen: Set<String> = []
        for raw in body.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(raw)
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                if lines.last?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != true {
                    lines.append("")
                }
                continue
            }
            // 标题行是结构标记，不去重；正文行去重防止复读。
            if !trimmed.hasPrefix("#"), trimmed.count >= 8 {
                if seen.contains(trimmed) { continue }
                seen.insert(trimmed)
            }
            lines.append(line)
        }
        return lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// 纯寒暄 / 确认语不构成值得长期保留的记忆。
    static func isTrivialChatter(_ text: String) -> Bool {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "。！!.，, "))
        let chatter = ["好的", "收到", "明白", "谢谢", "不客气", "已记录", "已完成",
                       "ok", "yes", "thanks", "done", "got it"]
        return chatter.contains { t.lowercased() == $0 }
    }

    /// 抽取提示词：明确边界、允许空输出、要求双时间轴与分类 TTL、对比已有记忆。
    public static func extractionPrompt(transcript: String,
                                        existing: String,
                                        now: Date = Date()) -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd HH:mm"
        let date = formatter.string(from: now)
        return """
        你是长期记忆抽取器。从对话历史中抽取**值得长期保留**的记忆，输出 JSON 数组；
        若没有值得保存的内容，必须输出 []（允许什么都不输出，禁止硬凑）。

        当前时间：\(date)

        明确不进记忆：工具原始输出、中间推理链、寒暄、一次性临时数值、没有教训的失败尝试、
        密钥/凭证/敏感个人信息、未经确认的推断。
        特别注意：助手自身的能力、工具清单、工具分类、系统提示、知识库分区说明、操作协议
        （如 <summary>、任务推进规则）、本次任务的执行过程与工具返回结果，都属于系统固有信息
        或一次性过程，每次已随系统提示提供或仅为完成任务服务，绝不算记忆、绝不入库。
        只抽「用户独有、系统提示里读不到、不问就得不到、且会改变未来决策或行为」的信息。
        值得存的记忆：用户纠正/明确指令、约束/负面记忆（不能做什么、被拒绝过的方案）、
        可复用成功套路与工具配方、稳定画像/偏好、实体与别名、情节摘要（任务/做法/结果/教训）、
        任务状态(TODO/进度/未闭环)。注明信息稳定还是易变、何时知道、何时生效/过期、TTL。
        若对话中只有任务执行、工具调用与结果，没有上述用户独有信息，必须输出 []，禁止硬凑。

        正文只写客观事实句，禁止写「与已有记忆一致」「DUPLICATE」「无冲突」等对已有记忆的
        元评论或自指描述；同一主题已有记忆时优先不重复输出，确有新事实才写增量并 [[双链]] 关联。
        仅当新事实与已有记忆直接冲突时，在正文开头写「CONFLICT: 与xxx冲突」，不擅自裁决。

        已有相关记忆（必须对比，避免重复和矛盾）：
        \(existing.isEmpty ? "（无）" : existing)

        对话历史：
        \(transcript)

        每条记忆一个对象，字段：
        - title: 具体且唯一的简短标题（<=40字，避免「用户偏好」这类泛化标题；同主题复用已有词条标题）
        - body: markdown 正文，用 [[实体]] 双链关联其它词条，注明双时间轴（何时知道/何时生效/过期）
        - type: profile|preference|correction|constraint|procedure|entity|episode|taskStatus
        - tags: 字符串数组（别名/标签）
        - ttl_days: 数字（taskStatus 0.5、episode 21、procedure 365、constraint/correction 730、
          preference/profile 3650；可按稳定性调整）
        - importance: 0~1
        仅输出 JSON 数组，不要解释。
        """
    }

    /// 从对话历史抽取并写入记忆 wiki。返回实际写入条数。
    /// `collect` 复用 Agent 的辅助模型后台通道（见 MemoryMaintenance）。
    @discardableResult
    public static func extract(transcript: String,
                               store: MemWikiStore,
                               collect: ([ChatMessage], Double) async -> String,
                               now: Date = Date()) async -> Int {
        let trimmed = sanitizeTranscript(transcript)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 40 else { return 0 }
        // 对比已有相关记忆：优先取对话中的用户问句做检索（避免整段历史前 200 字
        // 混入寒暄/工具日志，产生过宽 OR 查询），作为去重/防矛盾参考。
        let userLines = trimmed.split(separator: "\n")
            .filter { $0.hasPrefix("USER:") || $0.hasPrefix("用户:") || $0.hasPrefix("@@USER") }
            .map(String.init).joined(separator: " ")
        let referenceQuery = String((userLines.isEmpty ? trimmed : userLines).prefix(200))
        let existing = (try? store.search(query: referenceQuery,
                                          limit: 8, includeArchived: true)) ?? []
        let existingText = existing.map { hit -> String in
            let body = store.readOriginal(filePath: hit.filePath) ?? ""
            return "- \(hit.title): \(String(body.prefix(300)))"
        }.joined(separator: "\n")
        let prompt = extractionPrompt(transcript: String(trimmed.prefix(16_000)),
                                      existing: existingText, now: now)
        let raw = await collect([
            ChatMessage(role: .system, content: "你是严格的长期记忆抽取器，只输出 JSON 数组。"),
            ChatMessage(role: .user, content: prompt),
        ], 0.1)
        let items = parseItems(raw)
        var written = 0
        for item in items {
            let title = item.title.trimmingCharacters(in: .whitespacesAndNewlines)
            let body = cleanBody(item.body)
            guard title.count >= 2, body.count >= 20,
                  !shouldExclude(title), !shouldExclude(body),
                  !hasMetaCommentary(title), !hasMetaCommentary(body),
                  !isTrivialChatter(body) else { continue }
            // profile 常驻画像必须真正描述用户，防止助手能力/工具清单被误标常驻。
            let type = item.type == .profile && !isPlausibleProfile(
                title: title, body: body) ? .episode : item.type
            // ① 标题归一化判重：跨 slug 直接命中 memory_meta.title_key 索引，
            // 防止「用户偏好 / 用户偏好设置」这类同义标题散成多个词条。
            let titleKey = normalizedTitleKey(title)
            guard !store.hasTitleKey(titleKey) else { continue }
            // ② 写入路径冲突（slug 折叠后同名）跳过，避免覆盖已有记忆。
            let expectedPath = (store.directory as NSString)
                .appendingPathComponent("\(MemWikiStore.slugify(title)).md")
            if FileManager.default.fileExists(atPath: expectedPath) { continue }
            // ③ 正文近重复判重：换标题复写同一事实同样拒收。
            // 分别用标题与正文片段检索候选，再回读原文做词项复写度量。
            var candidatePaths: Set<String> = []
            for query in [title, String(body.prefix(120))] where !query.isEmpty {
                let hits = (try? store.search(query: query, limit: 4,
                                              includeArchived: true)) ?? []
                candidatePaths.formUnion(hits.map(\.filePath))
            }
            let duplicate = candidatePaths.contains(where: { path in
                guard let markdown = store.readOriginal(filePath: path) else { return false }
                let record = WikiPageParser.parse(markdown: markdown, filePath: path)
                if normalizedTitleKey(record.title) == titleKey { return true }
                return isNearDuplicate(oldBody: record.body, newBody: body)
            })
            if duplicate { continue }
            let meta = MemWikiMeta(type: type,
                                   knownAt: now, effectiveAt: now,
                                   ttlDays: item.ttlDays ?? item.type.defaultTTLDays,
                                   importance: item.importance ?? 0.5)
            do {
                try store.write(title: title, body: body,
                                tags: item.tags, type: type, meta: meta)
                written += 1
            } catch {
                continue
            }
        }
        return written
    }

    public struct ExtractedItem: Sendable, Equatable {
        public var title: String = ""
        public var body: String = ""
        public var type: MemWikiType = .episode
        public var tags: [String] = []
        public var ttlDays: Double?
        public var importance: Double?

        public init() {}
    }

    /// 从模型输出中提取 JSON 对象（容忍 ```json 围栏与前后解释文字）。
    public static func parseJSONObject(_ raw: String) -> [String: Any]? {
        guard let start = raw.firstIndex(of: "{"),
              let end = raw.lastIndex(of: "}"), start < end else { return nil }
        let jsonText = String(raw[start...end])
        guard let data = jsonText.data(using: .utf8) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    /// 解析抽取模型的 JSON 数组（容忍 ```json 围栏与前后解释文字）。
    public static func parseItems(_ raw: String) -> [ExtractedItem] {
        guard let start = raw.firstIndex(of: "["),
              let end = raw.lastIndex(of: "]"), start < end else { return [] }
        let jsonText = String(raw[start...end])
        guard let data = jsonText.data(using: .utf8),
              let array = (try? JSONSerialization.jsonObject(with: data)) as? [Any] else {
            return []
        }
        return array.compactMap { obj in
            guard let dict = obj as? [String: Any] else { return nil }
            var item = ExtractedItem()
            item.title = (dict["title"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            item.body = (dict["body"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            item.type = (dict["type"] as? String).flatMap(MemWikiType.init(rawValue:)) ?? .episode
            item.tags = (dict["tags"] as? [Any])?.compactMap { $0 as? String } ?? []
            item.ttlDays = (dict["ttl_days"] as? NSNumber)?.doubleValue
            item.importance = (dict["importance"] as? NSNumber)?.doubleValue
            return item.title.isEmpty || item.body.isEmpty ? nil : item
        }
    }

    // MARK: 退化页清理与重复归并（参考 WikiBuilder）

    /// 退化页清理：空壳/纯寒暄/对已有记忆的元评论页直接删除，
    /// 复读正文按 cleanBody 去重复行后回写。返回 (删除数, 修复数)。
    @discardableResult
    public static func purgeDegeneratePages(store: MemWikiStore) -> (removed: Int, repaired: Int) {
        var removed = 0
        var repaired = 0
        for page in store.allPages() {
            guard let markdown = store.readOriginal(filePath: page.filePath) else { continue }
            let (frontmatter, body) = WikiPageParser.splitFrontmatter(markdown)
            let cleaned = cleanBody(body)
            let trimmed = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.count < 6 || isTrivialChatter(trimmed) || hasMetaCommentary(trimmed) {
                try? FileManager.default.removeItem(atPath: page.filePath)
                removed += 1
                continue
            }
            if cleaned != body {
                let rebuilt = frontmatter.isEmpty
                    ? cleaned + "\n"
                    : "---\n" + frontmatter.joined(separator: "\n") + "\n---\n\n" + cleaned + "\n"
                try? rebuilt.write(toFile: page.filePath, atomically: true, encoding: .utf8)
                repaired += 1
            }
        }
        if removed > 0 || repaired > 0 { try? store.sync() }
        return (removed, repaired)
    }

    /// 解析归并计划：容忍 JSON 围栏与前后解释文字（同 WikiBuilder.parseMergePlan）。
    public static func parseMergePlan(_ output: String) -> [(from: String, into: String)] {
        guard let obj = parseJSONObject(output),
              let pairs = (obj["merges"] ?? obj["plan"]) as? [[String: Any]] else { return [] }
        return pairs.compactMap { pair in
            guard let from = pair["from"] as? String,
                  let into = pair["into"] as? String,
                  !from.isEmpty, !into.isEmpty, from != into else { return nil }
            return (from, into)
        }
    }

    public static func consolidationPrompt(listing: String) -> String {
        """
        你是记忆词条归并员。输入是若干记忆词条的「标题 — 摘要」清单。
        找出其中指同一事实/同一实体的重复词条，输出 JSON 合并计划：
        {"merges":[{"from":"被合并的标题","into":"保留的标题"}]}
        规则：
        1. 只合并确属同一事实/同一实体的重复词条；语义相关但事实不同（尤其是偏好或
           约束相反、标有 CONFLICT 的词条）绝不能合并。
        2. into 选标题更通用、内容更完整的那个。
        3. 只能引用清单里出现的标题；from 与 into 必须不同。
        4. 没有可合并项时输出 {"merges":[]}。
        只输出 JSON，不要输出任何其它文字。
        清单：
        \(listing)
        """
    }

    private static func frontmatterWithTags(_ frontmatter: [String], tags: [String]) -> [String] {
        let tagLine = tags.isEmpty ? "[]" : "[" + tags.joined(separator: ", ") + "]"
        var out: [String] = []
        var inTagsBlock = false
        var inserted = false
        for line in frontmatter {
            if let (key, value) = WikiPageParser.parseFrontmatterField(line), key == "tags" {
                if !inserted { out.append("tags: \(tagLine)"); inserted = true }
                inTagsBlock = value.isEmpty
                continue
            }
            if inTagsBlock && (line.hasPrefix("- ") || line.hasPrefix("  - ")) { continue }
            inTagsBlock = false
            out.append(line)
        }
        if !inserted { out.insert("tags: \(tagLine)", at: min(1, out.count)) }
        return out
    }

    /// 机械执行一次合并：全库双链 [[from]] → [[into]]，保留页去重追加源页正文与标签，
    /// 删除源页。冲突词条不合并，交给人工复核。
    @discardableResult
    public static func applyMerge(fromTitle: String, intoTitle: String,
                                  store: MemWikiStore) -> Bool {
        let fromKey = normalizedTitleKey(fromTitle)
        let intoKey = normalizedTitleKey(intoTitle)
        guard fromKey != intoKey,
              let fromPath = store.path(forTitleKey: fromKey),
              let intoPath = store.path(forTitleKey: intoKey),
              fromPath != intoPath,
              let fromMarkdown = store.readOriginal(filePath: fromPath),
              let intoMarkdown = store.readOriginal(filePath: intoPath),
              !fromMarkdown.contains("CONFLICT:"), !intoMarkdown.contains("CONFLICT:") else {
            return false
        }
        let (fromFM, fromBody) = WikiPageParser.splitFrontmatter(fromMarkdown)
        let fromRecord = WikiPageParser.parse(markdown: fromMarkdown, filePath: fromPath)
        let intoRecord = WikiPageParser.parse(markdown: intoMarkdown, filePath: intoPath)
        // 全库双链改写（含保留页自身与第三方页）。
        for page in store.allPages() {
            let path = page.filePath
            guard let text = store.readOriginal(filePath: path) else { continue }
            let rewritten = text
                .replacingOccurrences(of: "[[\(fromRecord.title)]]", with: "[[\(intoTitle)]]")
                .replacingOccurrences(of: "[[\(fromRecord.title)|", with: "[[\(intoTitle)|")
            if rewritten != text {
                try? rewritten.write(toFile: path, atomically: true, encoding: .utf8)
            }
        }
        guard let updatedInto = store.readOriginal(filePath: intoPath) else { return false }
        let (intoFM, rawIntoBody) = WikiPageParser.splitFrontmatter(updatedInto)
        let intoBody = cleanBody(rawIntoBody)
        let appended = cleanBody(intoBody.trimmingCharacters(in: .whitespacesAndNewlines)
            + "\n\n## 合并自 [[\(fromRecord.title)]]\n\n"
            + fromBody.trimmingCharacters(in: .whitespacesAndNewlines))
        guard !shouldSkipOverwrite(oldBody: intoBody, newBody: appended) else { return false }
        let fromFMRecord = WikiPageParser.parse(markdown: fromMarkdown, filePath: fromPath)
        var tags = intoRecord.tags
        for tag in fromFMRecord.tags where !tags.contains(tag) { tags.append(tag) }
        let lines = frontmatterWithTags(intoFM, tags: tags)
        let assembled = "---\n" + lines.joined(separator: "\n") + "\n---\n\n" + appended + "\n"
        try? assembled.write(toFile: intoPath, atomically: true, encoding: .utf8)
        try? FileManager.default.removeItem(atPath: fromPath)
        return true
    }

    public static let consolidateMinPages = 8
    public static let consolidateListPerCall = 60
    public static let consolidateMaxMerges = 8

    /// 重复词条归并（参考 WikiBuilder.consolidate）：
    /// ① 确定性：标题归一化键相同，或正文近重复（词项复写度量）→ 机械合并；
    /// ② 辅助模型：词条数达阈值时产出一次合并计划，机械执行。
    /// 返回实际合并数；单次上限 `consolidateMaxMerges`，避免 24h 整理失控。
    @discardableResult
    public static func consolidate(store: MemWikiStore,
                                   collect: ([ChatMessage], Double) async -> String) async -> Int {
        struct Candidate {
            let filePath: String
            let title: String
            let key: String
            let body: String
        }
        var items: [Candidate] = []
        for page in store.allPages(status: .active).prefix(300) {
            guard let markdown = store.readOriginal(filePath: page.filePath),
                  !markdown.contains("CONFLICT:") else { continue }
            let record = WikiPageParser.parse(markdown: markdown, filePath: page.filePath)
            items.append(Candidate(filePath: page.filePath, title: record.title,
                                   key: normalizedTitleKey(record.title), body: record.body))
        }
        guard items.count >= 2 else { return 0 }
        var merges = 0
        var consumed: Set<String> = []
        // 倒排索引预筛：只比对有共有词项的候选对，避免 O(n²) 全文比对。
        var inverted: [String: [Int]] = [:]
        for (i, item) in items.enumerated() {
            for term in contentTerms(item.body + " " + item.title) {
                inverted[term, default: []].append(i)
            }
        }
        var shared: [Int: Int] = [:]
        for (_, indices) in inverted where indices.count > 1 && indices.count <= 40 {
            for i in indices {
                for j in indices where j > i {
                    shared[i * 1_000 + j, default: 0] += 1
                }
            }
        }
        for pair in shared.keys.sorted(by: { (shared[$0] ?? 0) > (shared[$1] ?? 0) })
        where merges < Self.consolidateMaxMerges {
            let i = pair / 1_000, j = pair % 1_000
            guard i < items.count, j < items.count,
                  !consumed.contains(items[i].filePath),
                  !consumed.contains(items[j].filePath) else { continue }
            let a = items[i], b = items[j]
            guard a.key == b.key
                    || ((shared[pair] ?? 0) >= 4
                        && isNearDuplicate(oldBody: a.body, newBody: b.body)) else { continue }
            let keep = a.body.count >= b.body.count ? a : b
            let drop = keep.filePath == a.filePath ? b : a
            guard applyMerge(fromTitle: drop.title, intoTitle: keep.title, store: store) else { continue }
            consumed.insert(drop.filePath)
            merges += 1
        }
        let remaining = items.filter { !consumed.contains($0.filePath) }
        if remaining.count >= Self.consolidateMinPages,
           merges < Self.consolidateMaxMerges {
            let listing = remaining.sorted { $0.title < $1.title }
                .prefix(Self.consolidateListPerCall)
                .map { "- \($0.title) — \(String($0.body.prefix(60)))" }
                .joined(separator: "\n")
            let answer = await collect([
                ChatMessage(role: .system, content: "只输出 JSON，不要解释。"),
                ChatMessage(role: .user, content: consolidationPrompt(listing: listing)),
            ], 0.0)
            for pair in parseMergePlan(answer) where merges < Self.consolidateMaxMerges {
                let fromKey = normalizedTitleKey(pair.from)
                let intoKey = normalizedTitleKey(pair.into)
                guard fromKey != intoKey,
                      let fromPath = store.path(forTitleKey: fromKey),
                      let intoPath = store.path(forTitleKey: intoKey),
                      fromPath != intoPath,
                      !consumed.contains(fromPath), !consumed.contains(intoPath) else { continue }
                let fromMarkdown = store.readOriginal(filePath: fromPath) ?? ""
                let intoMarkdown = store.readOriginal(filePath: intoPath) ?? ""
                let fromTitle = WikiPageParser.parse(markdown: fromMarkdown, filePath: fromPath).title
                let intoTitle = WikiPageParser.parse(markdown: intoMarkdown, filePath: intoPath).title
                guard applyMerge(fromTitle: fromTitle, intoTitle: intoTitle,
                                 store: store) else { continue }
                consumed.insert(fromPath)
                merges += 1
            }
        }
        if merges > 0 { try? store.sync() }
        return merges
    }

    // MARK: Dreaming 定期整理

    /// Dreaming 周期（参考 wiki 的抽检/整理节奏）。
    public static let dreamingInterval: TimeInterval = 24 * 3_600

    /// 定期整理：① 遗忘过期记忆、归档长期未用记忆；② 抽样复核矛盾/重复，
    /// 利用辅助模型产出整理建议并保守应用（只补 CONFLICT 标记，不擅自裁决）。
    /// 返回 (遗忘数, 归档数, 复核条数)。
    @discardableResult
    public static func dream(store: MemWikiStore,
                             collect: ([ChatMessage], Double) async -> String,
                             now: Date = Date()) async -> (forgotten: Int, archived: Int, reviewed: Int) {
        let maintenance = store.maintain(now: now)
        _ = purgeDegeneratePages(store: store)
        _ = await consolidate(store: store, collect: collect)
        let active = store.allPages(status: .active)
        guard !active.isEmpty else { return (maintenance.forgotten, maintenance.archived, 0) }
        // 时间种子抽样，逐轮覆盖不同记忆（同 wiki Dreaming 抽检思路）。
        let seed = Int(now.timeIntervalSince1970) % active.count
        let sample = active.indices.prefix(5).map { active[($0 + seed) % active.count] }
        var conficted = 0
        for page in sample {
            guard let body = store.readOriginal(filePath: page.filePath),
                  !body.contains("CONFLICT:") else { continue }
            let record = WikiPageParser.parse(markdown: body, filePath: page.filePath)
            // 用原文真实标题检索相关记忆（FTS5 的 page.1 是分词 token 序列，不适合直接当 query）。
            let related = (try? store.search(query: record.title, limit: 5,
                                             includeArchived: true)) ?? []
                .filter { $0.filePath != page.filePath }
            guard !related.isEmpty else { continue }
            let relatedText = related.map { hit -> String in
                let text = store.readOriginal(filePath: hit.filePath) ?? ""
                return "- \(WikiPageParser.parse(markdown: text, filePath: hit.filePath).title): "
                    + String(text.prefix(300))
            }.joined(separator: "\n")
            let prompt = """
            你是记忆质检器。判断下面这条记忆是否与相关记忆矛盾、重复或已过时。
            只输出 JSON：{"conflict": true/false, "duplicate": true/false, "reason": "..."}。
            记忆：\(record.title)
            \(body.prefix(800))
            相关记忆：
            \(relatedText)
            """
            let answer = await collect([
                ChatMessage(role: .system, content: "只输出 JSON，不要解释。"),
                ChatMessage(role: .user, content: prompt),
            ], 0.0)
            guard let obj = Self.parseJSONObject(answer) else { continue }
            // 只对明确的矛盾标注 CONFLICT；duplicate 不改写正文——小模型常把
            //「与提供的相关记忆一致」这类对 prompt 的元评论当 reason 写回，污染记忆。
            guard let conflict = obj["conflict"] as? Bool, conflict else { continue }
            // 补入相关记忆双链建立关联，排除与当前标题相同的自指双链。
            let relatedLinks = related.compactMap { hit -> String? in
                let text = store.readOriginal(filePath: hit.filePath) ?? ""
                let title = WikiPageParser.parse(markdown: text, filePath: hit.filePath).title
                return title == record.title ? nil : "[[\(title)]]"
            }.prefix(3).joined(separator: " ")
            let note = "CONFLICT: 与相关记忆存在冲突，需人工复核"
                + (relatedLinks.isEmpty ? "" : " 相关 \(relatedLinks)")
            let (frontmatter, content) = WikiPageParser.splitFrontmatter(body)
            let markedBody = note + "\n\n" + content
            let marked = frontmatter.isEmpty
                ? markedBody
                : "---\n" + frontmatter.joined(separator: "\n") + "\n---\n\n" + markedBody
            try? marked.write(toFile: page.filePath, atomically: true, encoding: .utf8)
            conficted += 1
        }
        if conficted > 0 { try? store.sync() }
        return (maintenance.forgotten, maintenance.archived, sample.count)
    }
}
