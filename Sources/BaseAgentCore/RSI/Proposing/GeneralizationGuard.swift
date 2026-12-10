import Foundation

// MARK: - 泛化守卫（确定性门的前置防线）
// 9 轮实测里提案者的典型产物是「为某个探针打特例补丁」：
//   scripts/summary_persistence.py 里硬编码 summary.md；
//   plugin/summary_existence.md 写 RULE: if not exists('summary.md'): FAIL；
//   tool_guidance.md 写「确保任务环境存在 EXACT_NAME.txt」。
// 这类编辑一旦通过验收并合并，会被 HarnessMount 逐字挂进**真实用户会话**的
// 系统提示：既把探针答案泄漏给被测 agent（分数虚高、改进无效），
// 又用一次性文件名污染产品 harness（破坏其它正常功能）。
//
// 本守卫在昂贵评测之前做确定性拦截：编辑内容里出现任何探针 id、
// 探针产物名或 fixture 文件名 ⇒ 整份提案拒绝。
// 判定只看会被挂载的 content，不看 diff/manifest（那是审计文本）。

public enum GeneralizationGuard {

    /// 触发拦截的最小字面量长度（过短的名字如 "a" 误伤面太大，不纳入）。
    public static let minLiteralLength = 4

    /// 从本周期探针集提取禁止字面量：探针 id + 产物名 + fixture 文件名（含 basename）。
    public static func literals(probes: [FixedProbe]) -> Set<String> {
        var out: Set<String> = []
        for probe in probes {
            out.insert(probe.spec.probeId)
            for artifact in probe.spec.expectedArtifacts {
                out.insert(artifact)
                out.insert((artifact as NSString).lastPathComponent)
            }
            for path in probe.fixtureFiles.keys {
                out.insert(path)
                out.insert((path as NSString).lastPathComponent)
            }
        }
        return out.filter { $0.count >= minLiteralLength }
    }

    /// 返回拒绝原因；nil = 通过。
    public static func violation(of proposal: Proposal,
                                 forbidden: Set<String>) -> String? {
        guard !forbidden.isEmpty else { return nil }
        for edit in proposal.edits {
            guard let content = edit.content, !content.isEmpty else { continue }
            for literal in forbidden.sorted()
            where containsToken(literal, in: content) {
                return "编辑 \(edit.filePath) 含探针特例字面量「\(literal)」"
                    + "（禁止为单个探针打补丁：编辑须面向机制、与具体任务无关）"
            }
        }
        return nil
    }

    /// 整词匹配：命中处前后不得紧邻字母/数字，避免 "discount.txt" 误判 "count.txt"。
    static func containsToken(_ literal: String, in text: String) -> Bool {
        guard !literal.isEmpty else { return false }
        var search = text.startIndex..<text.endIndex
        while let range = text.range(of: literal, range: search) {
            let beforeOK = range.lowerBound == text.startIndex
                || !isWordCharacter(text[text.index(before: range.lowerBound)])
            let afterOK = range.upperBound == text.endIndex
                || !isWordCharacter(text[range.upperBound])
            if beforeOK && afterOK { return true }
            guard range.upperBound < text.endIndex else { return false }
            search = range.upperBound..<text.endIndex
        }
        return false
    }

    private static func isWordCharacter(_ ch: Character) -> Bool {
        ch.isLetter || ch.isNumber || ch == "_"
    }
}
