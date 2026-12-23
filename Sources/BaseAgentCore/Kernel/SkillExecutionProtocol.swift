import Foundation

/// 技能执行协议：技能 `SKILL.md` 加载后，由内核按其步骤结构生成执行计划，
/// 并在后续轮次跟进监督推进，而不是把技能当普通资料总结输出。
public enum SkillExecutionProtocol {
    /// 计划目标前缀，用于识别「本计划来自技能执行协议」。
    public static let goalPrefix = "[技能执行]"
    /// 提取步骤上限，避免超长技能把计划面板撑爆。
    private static let maxSteps = 30
    private static let maxStepTitleChars = 80

    /// 从技能正文提取有序步骤：支持 `1. xxx` / `1) xxx` / `1、xxx` 以及
    /// `## Step 1: xxx` / `### 第1步 xxx` / `## Day 1` 等编号标题。
    /// 遇到 Examples / When not to use 等元信息小节即停止，避免把示例当步骤。
    public static func extractSteps(from body: String) -> [String] {
        let lines = body.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        var inFrontmatter = false
        var seenFrontmatter = false
        var steps: [String] = []
        var seen = Set<String>()

        for rawLine in lines {
            let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if line == "---" {
                if !seenFrontmatter {
                    inFrontmatter.toggle()
                    if !inFrontmatter { seenFrontmatter = true }
                }
                continue
            }
            if inFrontmatter { continue }

            let lower = line.lowercased()
            if isStopSection(lower) { break }

            guard let title = stepTitle(from: line) else { continue }
            let cleaned = clean(title)
            guard !cleaned.isEmpty, seen.insert(cleaned).inserted else { continue }
            steps.append(cleaned)
            if steps.count >= maxSteps { break }
        }
        return steps
    }

    /// 由技能正文生成执行计划；步骤不足 2 条时返回 nil（不强行套计划）。
    public static func makePlan(skillName: String, body: String) -> Plan? {
        let steps = extractSteps(from: body)
        guard steps.count >= 2 else { return nil }
        let name = skillName.trimmingCharacters(in: .whitespacesAndNewlines)
        let goal = "\(goalPrefix) \(name.isEmpty ? "技能" : name)"
        let planSteps = steps.enumerated().map { index, title in
            PlanStep(id: "s\(index + 1)",
                     title: title,
                     status: index == 0 ? "doing" : "pending")
        }
        return Plan(goal: goal, steps: planSteps)
    }

    public static func isSkillExecutionPlan(_ plan: Plan) -> Bool {
        plan.goal.hasPrefix(goalPrefix)
    }

    /// 跟进监督提示：不替模型编造执行结果，只陈述计划状态并要求推进或显式跳过。
    public static func supervisionHint(plan: Plan, remaining: Int) -> String {
        let open = plan.steps.filter { !["done", "blocked", "skipped"].contains($0.status) }
        let next = open.first
        let name = String(plan.goal.dropFirst(goalPrefix.count))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return """
        [System] 技能执行监督（剩余提醒 \(remaining) 次）：已按技能「\(name)」生成执行计划，\
        当前还有 \(open.count) 步未完成。请按计划继续推进，完成一步就用 \
        update_plan(op="patch", step_id="\(next?.id ?? "s1")", status="done", note="实际结果") \
        更新进度；若某步骤确实不适用，请说明原因后将其标为 skipped。\
        不要只复述技能文档或给出「建议开始」而跳过执行。
        """
    }

    // MARK: - 解析辅助

    private static func isStopSection(_ lower: String) -> Bool {
        guard lower.hasPrefix("#") else { return false }
        let markers = [
            "examples", "example", "示例", "用法示例",
            "when not to use", "不适用场景", "注意事项", "pitfalls",
            "reference", "参考资料", "来源", "license", "附录",
        ]
        return markers.contains { lower.contains($0) }
    }

    private static func stepTitle(from line: String) -> String? {
        let patterns = [
            #"^\s*\d+[.)、]\s+(.+)$"#,
            #"^\s*#{1,6}\s*(?:step|day|phase|stage|步骤|第\s*\d+\s*步|阶段)\s*\d*\s*[:：.\-—]?\s*(.+)$"#,
        ]
        let range = NSRange(line.startIndex..., in: line)
        for pattern in patterns {
            guard let re = try? NSRegularExpression(pattern: pattern,
                                                    options: [.caseInsensitive]),
                  let match = re.firstMatch(in: line, options: [], range: range),
                  match.numberOfRanges > 1,
                  let r = Range(match.range(at: 1), in: line) else { continue }
            // `## Day 1` 这类只有编号、没有标题文字的行不应被当成步骤。
            let candidate = String(line[r]).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !candidate.isEmpty,
                  candidate.range(of: #"^\d+$"#, options: .regularExpression) == nil else {
                continue
            }
            return candidate
        }
        return nil
    }

    private static func clean(_ text: String) -> String {
        var out = text
            .replacingOccurrences(of: "**", with: "")
            .replacingOccurrences(of: "`", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        while out.hasSuffix("。") || out.hasSuffix(".") { out.removeLast() }
        out = out.trimmingCharacters(in: .whitespacesAndNewlines)
        return out.count > maxStepTitleChars
            ? String(out.prefix(maxStepTitleChars)) + "…"
            : out
    }
}
