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
        // 超长的 JSON / 堆栈 / 数据边界块才视为工具原始输出；
        // 流程性记忆里可能包含简短 JSON 配方，不能仅凭 400 字 + 花括号误杀。
        if text.count > 8_000, text.contains("{"), text.contains("\"") { return true }
        return false
    }

    private static func lowercased(_ text: String) -> String {
        text.lowercased()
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
        值得存的记忆：会改变未来某个决策或行为的信息（注明信息稳定还是易变、何时知道、
        何时生效/过期、TTL）、不问就得不到也推不出的信息、用户纠正/明确指令、
        约束/负面记忆（不能做什么、被拒绝过的方案）、可复用成功套路与工具配方、
        稳定画像/偏好、实体与别名、情节摘要（任务/做法/结果/教训）、任务状态(TODO/进度/未闭环)。

        已有相关记忆（必须对比，避免重复和矛盾；矛盾时在新记忆正文开头标注 CONFLICT:，不擅自裁决）：
        \(existing.isEmpty ? "（无）" : existing)

        对话历史：
        \(transcript)

        每条记忆一个对象，字段：
        - title: 简短标题（<=40字）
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
        let trimmed = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= 40 else { return 0 }
        // 对比已有相关记忆：优先取对话中的用户问句做检索（避免整段历史前 200 字
        // 混入寒暄/工具日志，产生过宽 OR 查询），作为去重/防矛盾参考。
        let userLines = trimmed.split(separator: "\n")
            .filter { $0.hasPrefix("USER:") || $0.hasPrefix("用户:") }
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
            guard item.title.count >= 2, item.body.count >= 12,
                  !shouldExclude(item.title), !shouldExclude(item.body),
                  !Self.isTrivialChatter(item.body) else { continue }
            // 与已有记忆高度重复则跳过。FTS5 里的 title 是分词 token 序列，
            // 不能直接与原始标题比较；按写入路径或回读原文解析出的真实标题判重。
            let expectedPath = (store.directory as NSString)
                .appendingPathComponent("\(MemWikiStore.slugify(item.title)).md")
            if FileManager.default.fileExists(atPath: expectedPath) { continue }
            let similar = (try? store.search(query: item.title, limit: 3,
                                             includeArchived: true)) ?? []
            let duplicate = similar.contains { hit in
                guard let markdown = store.readOriginal(filePath: hit.filePath) else { return false }
                return WikiPageParser.parse(markdown: markdown, filePath: hit.filePath).title == item.title
            }
            if duplicate { continue }
            let meta = MemWikiMeta(type: item.type,
                                   knownAt: now, effectiveAt: now,
                                   ttlDays: item.ttlDays ?? item.type.defaultTTLDays,
                                   importance: item.importance ?? 0.5)
            do {
                try store.write(title: item.title, body: item.body,
                                tags: item.tags, type: item.type, meta: meta)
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
            let conflict = obj["conflict"] as? Bool ?? false
            let duplicate = obj["duplicate"] as? Bool ?? false
            guard conflict || duplicate else { continue }
            let reason = (obj["reason"] as? String ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            // 保守处理：在 frontmatter 之后、正文之前标注 CONFLICT/DUPLICATE，
            // 并补入相关记忆双链建立关联，绝不把文字插到首行 `---` 之前。
            let relatedLinks = related.prefix(3).map { hit -> String in
                let text = store.readOriginal(filePath: hit.filePath) ?? ""
                return "[[\(WikiPageParser.parse(markdown: text, filePath: hit.filePath).title)]]"
            }.joined(separator: " ")
            let label = conflict ? "CONFLICT" : "DUPLICATE"
            let note = "\(label): \(reason.isEmpty ? "需人工复核" : reason)"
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
