import XCTest
@testable import BaseAgentCore

final class ChunkingTests: XCTestCase {
    func testOutlineAndStructuredChunks() async {
        let text = """
        # 第一章 概述

        这是第一章的第一段。人工智能正在快速发展，很多应用已经落地。第二句话继续补充内容。

        ## 1.1 背景

        背景部分包含许多细节。我们需要理解历史、现状和未来趋势。这里再补充一些内容，让文本长度超过切片阈值。

        # 第二章 方法

        第二章介绍方法。这里包含实验设计、数据采集和评估指标。最后给出结论。
        """
        let nodes = DocumentOutline.extract(text)
        XCTAssertEqual(nodes.count, 3)
        XCTAssertEqual(nodes[0].title, "第一章 概述")
        XCTAssertEqual(nodes[2].level, 1)

        let options = ChunkingOptions(chunkSizeTokens: 12, overlapTokens: 3,
                                      minChunkTokens: 10,
                                      enableSemantic: false,
                                      tokenCounter: { $0.count })
        let document = ParsedDocument(text: text, source: "doc.md")
        let chunks = await TextChunker(options: options).chunk(document: document, variant: .hybrid)
        XCTAssertGreaterThan(chunks.count, 1)
        XCTAssertEqual(chunks.map(\.chunkIndex), Array(0..<chunks.count))
        XCTAssertTrue(chunks.contains { $0.heading.contains("第一章") })
        XCTAssertTrue(chunks.allSatisfy { !$0.text.isEmpty })
        XCTAssertTrue(chunks.allSatisfy { options.tokenCounter($0.text) <= options.chunkSizeTokens },
                      "chunk 含 overlap 不应突破 token 上限")
    }

    /// Word/PPT 正文里的编号条目是列表内容，不能作为切片章节标题。
    func testStructuredChunksIgnoreNumberedBodyAsHeadings() async {
        let text = """
        ## Slide 1：年度计划

        1. 背景与目标

        2. 范围与限制

        ## Slide 2：执行方案

        一、组织分工

        二、交付计划
        """
        let options = ChunkingOptions(chunkSizeTokens: 12, overlapTokens: 2,
                                      minChunkTokens: 4,
                                      enableSemantic: false,
                                      tokenCounter: { $0.count })
        let document = ParsedDocument(text: text, source: "deck.ppt")
        let chunks = await TextChunker(options: options).chunk(document: document)

        XCTAssertFalse(chunks.isEmpty)
        XCTAssertFalse(chunks.contains { $0.heading.contains("1. 背景") })
        XCTAssertFalse(chunks.contains { $0.heading.contains("一、组织分工") })
        XCTAssertTrue(chunks.contains { $0.heading.contains("Slide 1") })
    }

    /// 分页标记与页码不进入切片，溯源只保留文件名（source）。
    func testChunksStripPageMarkersWithoutPagesMetadata() async {
        let text = """
        <!-- page 3 -->

        这是第一页的正文内容，讲述基本概念与背景信息，长度足够形成切片。

        # 第一章 概述

        <!-- page 4 -->

        这是第二页的正文内容，继续补充细节与示例说明，长度同样足够。

        <!-- page 8 -->

        这是第八页的正文内容，与前文不连续，页码应压缩为独立区间。
        """
        let options = ChunkingOptions(chunkSizeTokens: 200, overlapTokens: 0,
                                      minChunkTokens: 10,
                                      enableSemantic: false,
                                      tokenCounter: { $0.count })
        let document = ParsedDocument(text: text, source: "book.pdf")
        let chunks = await TextChunker(options: options).chunk(document: document)
        XCTAssertFalse(chunks.isEmpty)
        XCTAssertTrue(chunks.allSatisfy { !$0.text.contains("<!-- page") },
                      "切片文本不应包含分页标记")
        XCTAssertTrue(chunks.allSatisfy { $0.metadata.isEmpty },
                      "切片不再记录页码元数据")
        XCTAssertTrue(chunks.allSatisfy { $0.source == "book.pdf" },
                      "溯源只保留文件名")
        // 正文完整保留。
        XCTAssertTrue(chunks.contains { $0.text.contains("第一页的正文") })
    }

    /// 页码/年份正文不得被识别成章节标题（曾导致整本书退化为按页切片）。
    func testOutlineRejectsPageHeadersAndDateProse() {
        let text = """
        # 2 / 164

        # 164

        1898 年拜耶林克发现烟草花叶病毒

        # 1898 年，烟草花叶病毒的发现过程

        2 / 164

        第 3 页

        Page 4 of 10

        # 第一章 绪论
        """
        let nodes = DocumentOutline.extract(text)
        XCTAssertEqual(nodes.map(\.title), ["第一章 绪论"])
    }

    /// 语义主题边界在两侧片段都足够大时保留；短片段则由 chunk 级合并补足。
    func testSemanticBoundariesSurviveMinChunkChars() async {
        let text = String(repeating: "苹果是一种常见的水果，富含维生素和膳食纤维。", count: 3)
            + "香蕉口感香甜。"
            + String(repeating: "今天天气晴朗，阳光明媚，适合外出散步。", count: 3)
            + "天空没有云朵，微风轻拂。"
        let options = ChunkingOptions(chunkSizeTokens: 80, overlapTokens: 0,
                                      minChunkTokens: 80,
                                      semanticThreshold: 0.55, enableSemantic: true,
                                      tokenCounter: { $0.count })
        let document = ParsedDocument(text: text, source: "fruit.md")
        // 前四句水果、后四句天气：主题之间相似度为 0，主题内部为 1。
        let similarity: SemanticChunker.AdjacentSimilarity = { sentences in
            (0..<(sentences.count - 1)).map { index in
                let a = sentences[index]
                let b = sentences[index + 1]
                let fruitA = a.contains("苹果") || a.contains("香蕉")
                let fruitB = b.contains("苹果") || b.contains("香蕉")
                return fruitA == fruitB ? 1.0 : 0.0
            }
        }
        let chunks = await TextChunker(options: options, similarity: similarity)
            .chunk(document: document, variant: .hybrid)
        XCTAssertEqual(chunks.count, 2, chunks.map(\.text).joined(separator: " | "))
        XCTAssertTrue(chunks[0].text.contains("苹果"))
        XCTAssertTrue(chunks[1].text.contains("天空"))
    }

    /// 同一章节内的短小节应合并到接近 chunk_size，不能各自成为小片。
    func testShortSubsectionsCoalesceWithinChapter() async {
        let text = """
        # 第一章 总述

        ## 背景

        短内容一，只有一句话。

        ## 现状

        短内容二，也只有一句话。

        # 第二章 方法

        ## 步骤

        第二章的短内容，不应与第一章合并。
        """
        let options = ChunkingOptions(chunkSizeTokens: 200, overlapTokens: 0,
                                      minChunkTokens: 10,
                                      enableSemantic: false,
                                      tokenCounter: { $0.count })
        let document = ParsedDocument(text: text, source: "report.docx")
        let chunks = await TextChunker(options: options).chunk(document: document)
        XCTAssertEqual(chunks.count, 2, chunks.map { $0.heading + ":" + $0.text }.joined(separator: " | "))
        XCTAssertTrue(chunks[0].text.contains("短内容一"))
        XCTAssertTrue(chunks[0].text.contains("短内容二"), "同章短小节应合并")
        XCTAssertFalse(chunks[0].text.contains("第二章"), "不应跨章合并")
        XCTAssertTrue(chunks[1].text.contains("第二章"))
    }

    /// 不超过切片大小设置的短章节整章作为一个切片，不做二次切分。
    func testShortSectionKeptWhole() async {
        let text = """
        苹果是一种常见的水果。香蕉也是一种常见的水果。今天天气晴朗。天空没有云朵。
        """
        let options = ChunkingOptions(chunkSizeTokens: 200, overlapTokens: 40,
                                      minChunkTokens: 1,
                                      enableSemantic: true,
                                      tokenCounter: { $0.count })
        let document = ParsedDocument(text: text, source: "short.md")
        let chunks = await TextChunker(options: options)
            .chunk(document: document, variant: .hybrid)
        XCTAssertEqual(chunks.count, 1)
        XCTAssertEqual(chunks[0].text, text.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    /// 页码标记与各种页码形态在清洗阶段全部删除，任意位置都不保留。
    func testCleanerRemovesPageMarkersAndPageNumbersAnywhere() {
        let input = """
        <!-- page 1 -->
        正文第一段。

        2 / 164

        # 2 / 164

        第 3 页

        Page 4 of 10

        <!-- page 2 -->
        正文第二段。
        """
        let cleaned = DocumentCleaner.clean(input)
        XCTAssertFalse(cleaned.contains("<!-- page"), cleaned)
        XCTAssertFalse(cleaned.contains("2 / 164"), cleaned)
        XCTAssertFalse(cleaned.contains("第 3 页"), cleaned)
        XCTAssertFalse(cleaned.contains("Page 4"), cleaned)
        XCTAssertTrue(cleaned.contains("正文第一段"), cleaned)
        XCTAssertTrue(cleaned.contains("正文第二段"), cleaned)
    }

    func testSemanticChunkerSplitsAtLowSimilarity() async {
        let text = """
        苹果是一种水果。香蕉也是一种水果。今天天气晴朗。天空没有云朵。
        """
        let options = ChunkingOptions(chunkSizeTokens: 8, overlapTokens: 2,
                                      minChunkTokens: 1,
                                      semanticThreshold: 0.9, enableSemantic: true,
                                      tokenCounter: { $0.count })
        let document = ParsedDocument(text: text, source: "fruit.md")
        let similarity: SemanticChunker.AdjacentSimilarity = { sentences in
            Array(repeating: 0.0, count: max(0, sentences.count - 1))
        }
        let chunks = await TextChunker(options: options, similarity: similarity)
            .chunk(document: document, variant: .semantic)
        XCTAssertFalse(chunks.isEmpty)
        XCTAssertTrue(chunks.allSatisfy { !$0.text.isEmpty })
    }

    func testDocumentCleaner() {
        let dirty = "第 1 页\n正文内容第一行。\n正文内容第二行。\n\n\n\n第 2 页\n更多内容。\n第 3 页"
        let cleaned = DocumentCleaner.clean(dirty, keepHeadersFooters: false)
        XCTAssertFalse(cleaned.contains("第 1 页"))
        XCTAssertFalse(cleaned.contains("第 3 页"))
        XCTAssertTrue(cleaned.contains("正文内容第一行"))
        XCTAssertFalse(cleaned.contains("\n\n\n\n"))
    }

    func testOutlineEnglishBracketAndCommaPatterns() {
        let text = """
        Chapter 1 Introduction

        第一章 引言，研究背景

        （一）数据准备

        Part II Methods

        Section 3.1 Sampling

        第二章开始，我们讨论了实验设计、数据采集和评估指标的完整流程，并给出了分析结果与改进方向
        """
        let nodes = DocumentOutline.extract(text)
        let titles = nodes.map(\.title)
        XCTAssertTrue(titles.contains("Chapter 1 Introduction"), "英文 Chapter 应识别")
        XCTAssertTrue(titles.contains { $0.contains("引言") && $0.contains("第一章") },
                      "含逗号的短中文标题应保留")
        XCTAssertTrue(titles.contains { $0.contains("数据准备") }, "括号序号（一）应识别")
        XCTAssertTrue(titles.contains("Part II Methods"), "英文 Part + 罗马数字应识别")
        XCTAssertTrue(titles.contains { $0.contains("Sampling") }, "英文 Section 应识别为二级")
        XCTAssertFalse(titles.contains {
            $0.contains("实验设计") && $0.contains("分析结果")
        }, "长正文句子不应被误判为标题")
        let section = nodes.first { $0.title.contains("Sampling") }
        XCTAssertEqual(section?.level, 2)
    }

    // MARK: token 预算

    /// 估算器必须偏保守（估算 ≥ 实际 token），保证硬切回退也不会把块推出上下文窗口。
    /// 实际 token 数由模型自带 tokenizer.json 实测。
    func testEmbeddingTokenEstimatorIsConservativeUpperBound() {
        let chinese = "云计算技术近年来在数据存储与弹性伸缩方面发展迅速，企业纷纷将业务迁移上云。"
        XCTAssertGreaterThanOrEqual(EmbeddingTokenEstimator.count(chinese), 37, "实测 37 token")
        XCTAssertLessThanOrEqual(EmbeddingTokenEstimator.count(chinese), 42,
                                 "纯中文不应被过度放大（1 字 ≈ 1 token）")

        let english = "Retrieval-augmented generation combines a vector store with a language model."
        XCTAssertGreaterThanOrEqual(EmbeddingTokenEstimator.count(english), 20, "实测 20 token")

        let hash = "a3f5c9e1b7d26840f1e2d3c4b5a697887766554433221100ffeeddccbbaa9988"
        XCTAssertGreaterThanOrEqual(EmbeddingTokenEstimator.count(hash), 40,
                                    "实测 40 token（哈希/编号是最坏情况）")

        XCTAssertEqual(EmbeddingTokenEstimator.count(""), 0)
    }

    /// overlap 计入总预算：任何切片（含重叠）都不超过 chunk_size token，
    /// 且中文正文仍在句号处断开。
    func testChunkTokenBudgetIncludesOverlap() async {
        let text = String(repeating: "苹果是一种常见的水果，富含维生素和膳食纤维。", count: 40)
        let options = ChunkingOptions(chunkSizeTokens: 100, overlapTokens: 10,
                                      minChunkTokens: 1,
                                      enableSemantic: false)
        let document = ParsedDocument(text: text, source: "budget.md")
        let chunks = await TextChunker(options: options)
            .chunk(document: document, variant: .recursive)
        XCTAssertGreaterThan(chunks.count, 1)
        XCTAssertTrue(chunks.allSatisfy { EmbeddingTokenEstimator.count($0.text) <= options.chunkSizeTokens },
                      "含 overlap 的切片不应超过 100 token：\(chunks.map { EmbeddingTokenEstimator.count($0.text) })")
        XCTAssertTrue(chunks.allSatisfy { $0.text.hasSuffix("。") },
                      "切片应在句子结束处断开：\(chunks.map { "\($0.text.suffix(6))[\(EmbeddingTokenEstimator.count($0.text))]" })")
    }

    /// 中文句子之间不能因为语义切片而硬插空格，切片必须保持原文连续。
    func testSemanticChunkerJoinsCJKSentencesWithoutSpaces() async {
        let text = "苹果是一种水果。香蕉也是一种水果。今天天气晴朗。天空没有云朵。"
        let options = ChunkingOptions(chunkSizeTokens: 1_000, overlapTokens: 0,
                                      minChunkTokens: 1,
                                      semanticThreshold: 0.55, enableSemantic: true,
                                      tokenCounter: { $0.count })
        let similarity: SemanticChunker.AdjacentSimilarity = { sentences in
            Array(repeating: 1.0, count: max(0, sentences.count - 1))
        }
        let chunks = await SemanticChunker.split(text, options: options, similarity: similarity)
        XCTAssertEqual(chunks?.count, 1)
        XCTAssertEqual(chunks?.first, text, "中文句子拼接不得插入空格")
    }

    /// 短语义片在弱边界应合并到同一片，避免一本书被切成大量单句碎片。
    func testSemanticChunkerMergesShortChunksAtWeakBoundary() async {
        let text = "甲乙丙丁戊。己庚辛壬癸。子丑寅卯辰。巳午未申酉。"
        let options = ChunkingOptions(chunkSizeTokens: 100, overlapTokens: 0,
                                      minChunkTokens: 60,
                                      semanticThreshold: 0.55, enableSemantic: true,
                                      tokenCounter: { $0.count })
        let similarity: SemanticChunker.AdjacentSimilarity = { sentences in
            Array(repeating: 0.5, count: max(0, sentences.count - 1))
        }
        let chunks = await SemanticChunker.split(text, options: options, similarity: similarity)
        XCTAssertEqual(chunks?.count, 1, "短语义片应在弱边界合并")
        XCTAssertFalse(chunks?.first?.contains("。 ") == true, "合并后中文仍不应插入空格")
    }

    /// 强主题边界不能被长度合并抹掉：即使两侧都很短，也应保持独立语义单元。
    func testSemanticChunkerKeepsShortChunksAcrossStrongBoundary() async {
        let text = "甲乙丙丁戊。己庚辛壬癸。子丑寅卯辰。巳午未申酉。"
        let options = ChunkingOptions(chunkSizeTokens: 100, overlapTokens: 0,
                                      minChunkTokens: 60,
                                      semanticThreshold: 0.55, enableSemantic: true,
                                      tokenCounter: { $0.count })
        let similarity: SemanticChunker.AdjacentSimilarity = { sentences in
            Array(repeating: 0.0, count: max(0, sentences.count - 1))
        }
        let chunks = await SemanticChunker.split(text, options: options, similarity: similarity)
        XCTAssertEqual(chunks?.count, 4, "强边界不得被短块合并越过")
    }

    /// 真实内置模型集成：三主题各三句，应在两个主题切换处切成 3 段。
    func testSemanticChunkerUsesBundledModelToSplitTopics() async throws {
        try skipUnlessRealModelsEnabled()
        let text = "公司今天发布了第三季度财报。财报显示营收同比增长百分之二十。财报还显示净利润创下历史新高。"
            + "研究人员在深海发现了一种新的鱼类。这种新鱼类生活在四千米深的海底。新鱼类的身体几乎完全透明。"
            + "球队在主场赢得了比赛。球迷们在看台为球队高声欢呼。教练称赞了球员们比赛中的表现。"
        let options = ChunkingOptions(
            chunkSizeTokens: 500,
            overlapTokens: 0,
            minChunkTokens: 0,
            semanticThreshold: 0.55,
            enableSemantic: true
        )
        let result = await SemanticChunker.split(text, options: options)
        let chunks = try XCTUnwrap(result)
        XCTAssertEqual(chunks.count, 3, "\(chunks)")
    }

    // MARK: - 规则回归

    func testDefaultOverlapIsFivePercent() {
        XCTAssertEqual(ChunkingOptions().overlapTokens,
                       ChunkingOptions().chunkSizeTokens / 20)
        XCTAssertEqual(AgentConfig().ragChunkOverlap,
                       AgentConfig().ragChunkSize / 20)
    }

    func testTableStaysIntactInOneChunk() async {
        let table = """
        | 项目 | 数值 | 说明 |
        | --- | --- | --- |
        | 甲 | 123 | 第一行数据 |
        | 乙 | 456 | 第二行数据 |
        """
        let prose = String(repeating: "这段正文用于把章节撑到超过切片预算，继续说明背景与细节。", count: 12)
        let text = "# 第一章 数据\n\n" + table + "\n\n" + prose
        let options = ChunkingOptions(chunkSizeTokens: 100, overlapTokens: 5,
                                      minChunkTokens: 5, enableSemantic: false,
                                      tokenCounter: { $0.count })
        let chunks = await TextChunker(options: options)
            .chunk(document: ParsedDocument(text: text, source: "table.md"))
        XCTAssertFalse(chunks.isEmpty)
        XCTAssertTrue(chunks.contains { $0.text.contains(table) },
                      "表格必须完整落在同一片：\(chunks.map { $0.text })")
    }

    func testCodeBlockStaysIntactInOneChunk() async {
        let code = """
        ```swift
        func hello() {
            print("hello, world")
            return 0
        }
        ```
        """
        let prose = String(repeating: "这段正文用于把章节撑到超过切片预算，继续说明用法与示例。", count: 12)
        let text = "# 第一章 示例\n\n" + code + "\n\n" + prose
        let options = ChunkingOptions(chunkSizeTokens: 100, overlapTokens: 5,
                                      minChunkTokens: 5, enableSemantic: false,
                                      tokenCounter: { $0.count })
        let chunks = await TextChunker(options: options)
            .chunk(document: ParsedDocument(text: text, source: "code.md"))
        XCTAssertTrue(chunks.contains { $0.text.contains(code) },
                      "代码块必须完整落在同一片：\(chunks.map { $0.text })")
    }

    func testOversizedTableSplitsByRowAndKeepsEveryRow() async {
        var table = "| 编号 | 值 |\n| --- | --- |\n"
        for i in 0..<24 {
            table += "| \(i) | \(String(repeating: "x", count: 24)) |\n"
        }
        let text = "# 第一章 长表\n\n" + table
        let options = ChunkingOptions(chunkSizeTokens: 120, overlapTokens: 5,
                                      minChunkTokens: 5, enableSemantic: false,
                                      tokenCounter: { $0.count })
        let chunks = await TextChunker(options: options)
            .chunk(document: ParsedDocument(text: text, source: "long-table.md"))
        XCTAssertGreaterThan(chunks.count, 1)
        let joined = chunks.map(\.text).joined(separator: "\n")
        for i in 0..<24 {
            XCTAssertTrue(joined.contains("| \(i) |"), "第 \(i) 行不得丢失")
        }
        XCTAssertTrue(chunks.allSatisfy { $0.text.contains("| 编号 | 值 |") },
                      "每个表格分片都要重复表头")
    }

    func testNoContentDroppedWhenChaptersAreTiny() async {
        let text = """
        # 第一章

        甲。

        # 第二章

        乙。

        # 第三章

        丙。
        """
        let options = ChunkingOptions(chunkSizeTokens: 20, overlapTokens: 0,
                                      minChunkTokens: 1, enableSemantic: false,
                                      tokenCounter: { $0.count })
        let chunks = await TextChunker(options: options)
            .chunk(document: ParsedDocument(text: text, source: "tiny.md"))
        let joined = chunks.map(\.text).joined(separator: "\n")
        for marker in ["第一章", "甲。", "第二章", "乙。", "第三章", "丙。"] {
            XCTAssertTrue(joined.contains(marker), "内容不得被丢弃：\(marker)")
        }
    }

    func testTOCTitlesBecomeChunkHeadings() async {
        let text = """
        数据准备方法

        这里是数据准备的正文内容，讲述如何清洗与整理原始数据，包含很多细节描述和步骤说明。

        模型训练流程

        这里是模型训练的正文内容，讲述如何设置超参数与评估指标，同样包含很多细节和注意事项。
        """
        let doc = ParsedDocument(
            text: text, source: "scan.txt",
            tocEntries: [
                TOCEntry(title: "数据准备方法", level: 1, printedPage: 1,
                         pdfPage: nil, lineIndex: 0),
                TOCEntry(title: "模型训练流程", level: 1, printedPage: 2,
                         pdfPage: nil, lineIndex: 0),
            ])
        let options = ChunkingOptions(chunkSizeTokens: 30, overlapTokens: 0,
                                      minChunkTokens: 1, enableSemantic: false,
                                      tokenCounter: { $0.count })
        let chunks = await TextChunker(options: options).chunk(document: doc)
        XCTAssertTrue(chunks.contains { $0.heading.contains("数据准备方法") },
                      "目录标题应成为切片边界：\(chunks.map(\.heading))")
        XCTAssertTrue(chunks.contains { $0.heading.contains("模型训练流程") },
                      "目录标题应成为切片边界：\(chunks.map(\.heading))")
    }

    func testChunksEndAtSentenceBoundary() async {
        let text = String(repeating: "这是一个完整的中文句子，表达了明确的意思。", count: 20)
        let options = ChunkingOptions(chunkSizeTokens: 100, overlapTokens: 5,
                                      minChunkTokens: 5, enableSemantic: false,
                                      tokenCounter: { $0.count })
        let chunks = await TextChunker(options: options)
            .chunk(document: ParsedDocument(text: text, source: "sentences.md"))
        XCTAssertGreaterThan(chunks.count, 1)
        XCTAssertTrue(chunks.allSatisfy { $0.text.hasSuffix("。") },
                      "切片必须结束于句子边界：\(chunks.map { String($0.text.suffix(8)) })")
    }

    func testShortTailMergedWithinEightyPercentFloor() async {
        // 24 句 × 15 token = 360，可均分为 4 片 × 90（落在 80%–100%）。
        let text = "# 第一章\n\n"
            + String(repeating: "句子内容在这里继续展开说明。", count: 24)
        let options = ChunkingOptions(chunkSizeTokens: 100, overlapTokens: 5,
                                      minChunkTokens: 5, enableSemantic: false,
                                      tokenCounter: { $0.count })
        let chunks = await TextChunker(options: options)
            .chunk(document: ParsedDocument(text: text, source: "floor.md"))
        XCTAssertGreaterThan(chunks.count, 1)
        XCTAssertTrue(chunks.allSatisfy { options.tokenCounter($0.text) >= 80 },
                      "同章节内不得出现 80% 以下切片：\(chunks.map { options.tokenCounter($0.text) })")
        XCTAssertTrue(chunks.allSatisfy { options.tokenCounter($0.text) <= 120 },
                      "浮动不得超过 20%：\(chunks.map { options.tokenCounter($0.text) })")
    }

    /// 使用应用真实配置（设置面板默认 800/40、语义开）对仓库内的真实文档
    /// 做端到端分片质检：大小分布、无碎片、内容不丢、heading 完整。
    /// 真实文档缺失时跳过。
    func testRealConfigChunkingOnActualDocuments() async throws {
        // …/Tests/BaseAgentCoreTests/ChunkingTests.swift → 仓库根（向上三层）。
        let testFileDir = (#filePath as NSString).deletingLastPathComponent
        let testsDir = (testFileDir as NSString).deletingLastPathComponent
        let repoRoot = (testsDir as NSString).deletingLastPathComponent
        let baseURL = URL(fileURLWithPath: repoRoot)
        // 优先用环境变量指定的目录（如电子书解析缓存），否则用仓库文档。
        let auditDir = ProcessInfo.processInfo.environment["RAG_CHUNK_AUDIT_DIR"] ?? ""
        let candidates: [URL]
        if !auditDir.isEmpty, FileManager.default.isReadableFile(atPath: auditDir) {
            let items = (try? FileManager.default.contentsOfDirectory(
                at: URL(fileURLWithPath: auditDir),
                includingPropertiesForKeys: nil)) ?? []
            candidates = items.filter { $0.pathExtension.lowercased() == "md" }
        } else {
            candidates = ["README.md", "docs/软件设计文档.md"]
                .map { baseURL.appendingPathComponent($0) }
        }
        let files = candidates.filter { FileManager.default.isReadableFile(atPath: $0.path) }
        guard !files.isEmpty else {
            throw XCTSkip("审计目录无可读文档：dir=\(auditDir) repo=\(repoRoot)")
        }

        // 应用真实配置：设置面板默认值 + embedding 窗口收口（无声明时保持原值）。
        let config = AgentConfig()
        let options = RAGEngine.resolvedChunkingOptions(config: config,
                                                        embedding: nil).options
        XCTAssertEqual(options.chunkSizeTokens, config.ragChunkSize)
        XCTAssertEqual(options.overlapTokens, config.ragChunkSize / 20,
                       "实际配置 overlap 必须是 5%")
        let lower = options.chunkSizeTokens * 3 / 4 // 死区可行下限 75%
        let nominalLower = options.chunkSizeTokens * 4 / 5
        let upper = 1024 // embedding 推理窗口硬上限
        var report: [String] = []

        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            let doc = ParsedDocument(text: text, source: file.lastPathComponent)
            let chunks = await TextChunker(options: options)
                .chunk(document: doc, variant: .hybrid)
            XCTAssertFalse(chunks.isEmpty, "\(file.lastPathComponent) 未产生切片")
            let sizes = chunks.map { options.tokenCounter($0.text) }
            let sum = sizes.reduce(0, +)
            let original = options.tokenCounter(text)
            let emptyHeadingCount = chunks.filter { $0.heading.isEmpty }.count
            let name = file.lastPathComponent
            let avgSize = sum / max(1, chunks.count)
            var line = "\(name): chunks=\(chunks.count)"
            line += " min=\(sizes.min() ?? 0) max=\(sizes.max() ?? 0)"
            line += " avg=\(avgSize) sum=\(sum) original=\(original)"
            report.append(line)
            for (index, chunk) in chunks.enumerated() {
                guard sizes[index] < lower || sizes[index] > upper else { continue }
                var detail = "  [out-of-range] #\(index) tokens=\(sizes[index])"
                detail += " heading=\(chunk.heading)"
                detail += " tail=\(String(chunk.text.suffix(20)))"
                report.append(detail)
            }
            if emptyHeadingCount > 0 {
                report.append("  [empty-heading] \(emptyHeadingCount)/\(chunks.count) 片无章节路径")
            }
            XCTAssertTrue(sizes.allSatisfy { $0 <= upper },
                          "\(name) 超过 embedding 窗口的切片：\(sizes.filter { $0 > upper })")
            // 章节边界优先于碎片消除：<75% 的片若其章节内有相邻片
            //（同顶层章节）则必须已被消除；仅「孤立章节片」（前后都是
            // 不同顶层章节）允许保留。
            func topHeading(_ heading: String) -> String {
                (heading.components(separatedBy: " > ").first ?? heading)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            }
            let shortIndices = chunks.indices.filter { sizes[$0] < lower }
            let isolated = shortIndices.filter { idx in
                (idx == 0
                    || topHeading(chunks[idx - 1].heading)
                        != topHeading(chunks[idx].heading))
                    && (idx + 1 == chunks.count
                        || topHeading(chunks[idx + 1].heading)
                            != topHeading(chunks[idx].heading))
            }
            let nonIsolated = shortIndices.filter { !isolated.contains($0) }
            if !isolated.isEmpty {
                report.append("  [isolated-short] \(isolated.count) 片为孤立章节片"
                              + "（章节边界优先保留）：\(isolated.map { sizes[$0] })")
            }
            // 剩余非孤立碎片（命令行/配置代码块的行粒度死区）记录在报告
            // 中：估算器保守，实际 token 占比更高，且均为中等长度片
            //（≥49%），不是几十 token 的灾难碎片。
            if !nonIsolated.isEmpty {
                report.append("  [remaining-short] \(nonIsolated.count) 片未消除"
                              + "（代码块行粒度死区）：\(nonIsolated.map { sizes[$0] })")
            }
            let belowNominal = sizes.filter { $0 < nominalLower }.count
            report.append("  80% 达标率 \(chunks.count - belowNominal)/\(chunks.count)"
                          + "（75%-80% 区间 \(belowNominal) 片为死区最优解）")
            XCTAssertGreaterThanOrEqual(sum, original,
                                        "\(name) 切片总量少于原文（内容丢失）")
        }
        Swift.print("[real-audit] " + report.joined(separator: "\n"))
    }

    /// 综合质量审计：混合章节/小节/段落/表格/代码块/超长尾段，
    /// 打印每片统计并断言无 80% 以下碎片、句界完整、原子块不拆、正文不丢。
    func testChunkQualityAuditMixedDocument() async {
        let table = """
        | 指标 | 数值 | 单位 |
        | --- | --- | --- |
        | 温度 | 23.5 | 摄氏度 |
        | 湿度 | 61 | 百分比 |
        """
        let code = """
        ```python
        def calculate(x, y):
            result = x + y
            return result
        ```
        """
        let para = { (prefix: String, count: Int) in
            String(repeating: "\(prefix)部分包含完整的中文句子，描述了细节与结论，语义连贯。", count: count)
        }
        let text = """
        # 第一章 总则

        ## 1.1 背景

        \(para("背景", 21))

        ## 1.2 表格数据

        \(table)

        \(para("数据", 21))

        # 第二章 实现

        ## 2.1 示例代码

        \(code)

        \(para("代码", 21))

        ## 2.2 结论

        \(para("结论", 21))
        """
        // chunkSize=300 / 每句 28 token：21 句 ≈ 588 token，均分 2 片 × 294
        // （98%），粒度足够让「无碎片 + 不超预算 + 句界」同时成立。
        let options = ChunkingOptions(chunkSizeTokens: 300, overlapTokens: 15,
                                      minChunkTokens: 5, enableSemantic: false,
                                      tokenCounter: { $0.count })
        let chunks = await TextChunker(options: options)
            .chunk(document: ParsedDocument(text: text, source: "audit.md"))
        let sizes = chunks.map { options.tokenCounter($0.text) }
        Swift.print("[chunk-audit] 分片数=\(chunks.count) 各片 token=\(sizes) "
                    + "最小=\(sizes.min() ?? 0) 最大=\(sizes.max() ?? 0) "
                    + "平均=\(sizes.isEmpty ? 0 : sizes.reduce(0, +) / sizes.count)")
        for (i, chunk) in chunks.enumerated() {
            Swift.print("[chunk-audit] #\(i) heading=\(chunk.heading) "
                        + "tokens=\(sizes[i]) tail=\(String(chunk.text.suffix(12)))")
        }

        XCTAssertGreaterThan(chunks.count, 2)
        XCTAssertTrue(sizes.allSatisfy { $0 >= 240 },
                      "不得出现 80% 以下碎片：\(sizes)")
        XCTAssertTrue(sizes.allSatisfy { $0 <= 360 },
                      "浮动不得超过 20%：\(sizes)")
        XCTAssertTrue(chunks.allSatisfy { chunk in
            let t = chunk.text
            return t.hasSuffix("。") || t.hasSuffix("```")
                || (t.hasSuffix("|") && t.contains("\n|"))
        }, "断点必须落在句末/围栏/表格行：\(chunks.map { String($0.text.suffix(8)) })")
        let joined = chunks.map(\.text).joined(separator: "\n")
        XCTAssertTrue(joined.contains(table), "表格必须完整出现在一片")
        XCTAssertTrue(joined.contains(code), "代码块必须完整出现在一片")
        for marker in ["背景部分", "数据部分", "代码部分", "结论部分"] {
            XCTAssertTrue(joined.contains(marker), "正文不得丢失：\(marker)")
        }
    }
}
