import XCTest
@testable import BaseAgentCore

final class FTSIndexTextTests: XCTestCase {
    func testBatchMatchesPerTextResult() {
        let texts = [
            "检索增强生成把向量检索与大语言模型结合起来。",
            "cloud native container orchestration",
            "",
            "   ",
            "第 3 章 部署 运维 监控",
        ]
        XCTAssertEqual(TextAnalyzer.ftsIndexTexts(texts),
                       texts.map(TextAnalyzer.ftsIndexText))
    }

    func testBatchPreservesOrderOnParallelPath() {
        let texts = (0..<64).map { "第\($0) 节 云计算 容器 网络 存储 安全" }
        XCTAssertEqual(TextAnalyzer.ftsIndexTexts(texts),
                       texts.map(TextAnalyzer.ftsIndexText),
                       "并行分词必须按原索引回填，顺序不能乱")
    }

    func testBatchHandlesEmptyInput() {
        XCTAssertEqual(TextAnalyzer.ftsIndexTexts([]), [])
    }

    /// jieba 资源可用时：QuerySegment 入库应展开长词短词，MixSegment 查询
    /// 保留整词；两者都命中同一索引（QuerySegment 结果包含 MixSegment 词）。
    func testJiebaIndexAndQueryModes() throws {
        try XCTSkipUnless(JiebaTokenizer.isAvailable, "jieba 词典未随测试 bundle 分发")
        let text = "小明硕士毕业于中国科学院计算所"
        let index = TextAnalyzer.ftsTokens(text)
        let query = TextAnalyzer.ftsQueryTokens(text)
        XCTAssertTrue(index.contains("中国"), "QuerySegment 应展开短词：\(index)")
        XCTAssertTrue(index.contains("中国科学院"), "QuerySegment 应保留整词：\(index)")
        XCTAssertTrue(query.contains("中国科学院") || query.contains("计算所"),
                      "MixSegment 应保留短语：\(query)")
    }

    func testFTSQueryUsesJiebaMixSegment() throws {
        try XCTSkipUnless(JiebaTokenizer.isAvailable, "jieba 词典未随测试 bundle 分发")
        let expr = TextAnalyzer.ftsQuery("中国科学院计算所", mode: .or)
        XCTAssertFalse(expr.isEmpty)
        XCTAssertTrue(expr.contains("中国科学院") || expr.contains("计算所"),
                      "查询表达式应含 MixSegment 切出的短语：\(expr)")
    }
}
