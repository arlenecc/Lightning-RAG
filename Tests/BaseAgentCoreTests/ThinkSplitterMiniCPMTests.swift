import XCTest
@testable import BaseAgentCore

/// 定位：MiniCPM5 真机输出里 <function> 为何残留在正文。
/// 喂真机实测的 raw 分块，检查 ThinkSplitter 对 </think> 的识别与 ToolTagSplitter 的剥离。
final class ThinkSplitterMiniCPMTests: XCTestCase {
    private func run(rawChunks: [String], startInThink: Bool) -> (content: String, reasoning: String) {
        var think = ThinkSplitter(startInThink: startInThink)
        var tag = ToolTagSplitter()
        var content = "", reasoning = ""
        for chunk in rawChunks {
            for piece in think.feed(chunk) {
                if piece.reasoning { reasoning += piece.text }
                else { content += tag.feed(piece.text).joined() }
            }
        }
        for piece in think.flush() {
            if piece.reasoning { reasoning += piece.text }
            else { content += tag.feed(piece.text).joined() }
        }
        content += tag.flush().joined()
        return (content, reasoning)
    }

    /// 真机 raw 形态：think 内容 + </think>\n\n + function。
    func testRealShapeStartInThinkTrue() {
        let chunks = [
            "\n用户想知道知识库内容。\n",
            "</think>\n\n",
            "<function name=\"rag_tools\"><param name=\"op\">status</param></function>",
        ]
        let out = run(rawChunks: chunks, startInThink: true)
        XCTAssertFalse(out.content.contains("<function"), "正文不得残留 function: \(out.content)")
        XCTAssertTrue(out.reasoning.contains("用户想知道"), "思考应进 reasoning")
    }

    /// 如果模板把 startInThink 判成 false（没有 <think> 前缀），行为如何？
    func testRealShapeStartInThinkFalse() {
        let chunks = [
            "<think>\n用户想知道知识库内容。\n",
            "</think>\n\n",
            "<function name=\"rag_tools\"><param name=\"op\">status</param></function>",
        ]
        let out = run(rawChunks: chunks, startInThink: false)
        XCTAssertFalse(out.content.contains("<function"), "正文不得残留 function: \(out.content)")
    }

    /// Ternary-Bonsai 方言：模型用 `<thinking>…</thinking>`，必须同样进思考区。
    func testThinkingDialectRoutedToReasoning() {
        let chunks = [
            "<thinking>\n用户想知道知识库内容。\n",
            "</thinking>\n\n",
            "知识库中有 422 个切片。",
        ]
        let out = run(rawChunks: chunks, startInThink: false)
        XCTAssertTrue(out.reasoning.contains("用户想知道"), "思考应进 reasoning: \(out.reasoning)")
        XCTAssertTrue(out.content.contains("知识库中有"), "正文应保留回答: \(out.content)")
        XCTAssertFalse(out.content.contains("<thinking>"), "正文不得残留标签: \(out.content)")
        XCTAssertFalse(out.content.contains("用户想知道"), "思考不得泄漏到正文: \(out.content)")
    }

    /// 起始标签被 tokenizer 切成多块时仍要识别，不能把 `<thin` 当正文吐出去。
    func testThinkingDialectSplitAcrossChunks() {
        let chunks = ["<thin", "king>内部推理</thin", "king>最终回答"]
        let out = run(rawChunks: chunks, startInThink: false)
        XCTAssertEqual(out.reasoning, "内部推理")
        XCTAssertEqual(out.content, "最终回答")
    }

    /// 模板探针两种方言都判 true；`enable_thinking=false` 的 `<think></think>`
    /// 模板必须判 false，否则思考后的正文会被整段吞掉。
    func testTemplateProbeDialects() {
        XCTAssertTrue(templateStartsInThink("<|im_start|>assistant\n<think>\n"))
        XCTAssertTrue(templateStartsInThink("<|im_start|>assistant\n<thinking>\n"))
        XCTAssertFalse(templateStartsInThink("<think>\n\n</think>\n\n"))
    }
}
