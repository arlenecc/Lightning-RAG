import XCTest
@testable import BaseAgentCore

final class OutlineResolverTests: XCTestCase {

    func testParserOutlineWinsWhenAnchoredToMarkdown() throws {
        let markdown = """
        # 第一章 引言

        第一段正文。

        ## 1.1 背景

        背景正文。

        # 第二章 方法

        方法正文。
        """
        let parsed = """
        第一章 引言
          1.1 背景
        第二章 方法
        """
        let resolved = OutlineResolver.resolve(markdown: markdown,
                                               parsedOutline: parsed,
                                               docName: "book.md")
        XCTAssertEqual(resolved.source, "parser")
        XCTAssertEqual(resolved.nodes.map(\.title),
                       ["第一章 引言", "1.1 背景", "第二章 方法"])
        XCTAssertEqual(resolved.sections.count, 3)
    }

    func testParserOutlineFallsBackToRegexWhenUnanchored() throws {
        let markdown = """
        # 第一章 引言

        正文。

        ## 1.1 背景

        更多正文。
        """
        let parsed = """
        完全不存在的目录
          另一个不存在的条目
        """
        let resolved = OutlineResolver.resolve(markdown: markdown,
                                               parsedOutline: parsed,
                                               docName: "book.md")
        XCTAssertEqual(resolved.source, "regex")
        XCTAssertEqual(resolved.nodes.map(\.title), ["第一章 引言", "1.1 背景"])
    }

    /// Word/PPT 正文里的「1. xxx」「一、xxx」「(1) xxx」是列表或条款编号，
    /// 不能生成章节；结构化格式只信任显式 Markdown 标题与语义章节标记。
    func testStructuredOfficeIgnoresNumberedBodyLinesAsHeadings() throws {
        let wordMarkdown = """
        # 第一章 总则

        1. 背景与目标

        2. 范围与限制

        # 第二章 实施

        一、组织分工

        （一）执行步骤
        """
        let word = OutlineResolver.resolve(markdown: wordMarkdown,
                                           parsedOutline: "",
                                           docName: "plan.doc")
        XCTAssertEqual(word.nodes.map(\.title), ["第一章 总则", "第二章 实施"])

        let pptMarkdown = """
        ## Slide 1：年度计划

        1. 背景

        2. 目标

        ## Slide 2：执行方案

        1. 架构

        2. 交付
        """
        let ppt = OutlineResolver.resolve(markdown: pptMarkdown,
                                          parsedOutline: "",
                                          docName: "deck.ppt")
        XCTAssertEqual(ppt.nodes.map(\.title),
                       ["Slide 1：年度计划", "Slide 2：执行方案"])
    }

    func testConservativeRepairFillsDanglingAndDummyTitles() throws {
        let danglingMarkdown = """
        # 第一章

        研究方法概述

        正文内容。
        """
        let dangling = OutlineResolver.resolve(markdown: danglingMarkdown,
                                               parsedOutline: "第一章",
                                               docName: "book.md")
        XCTAssertEqual(dangling.nodes.first?.title, "第一章 研究方法概述")
        XCTAssertTrue(dangling.hadRepairs)

        let dummyMarkdown = """
        # 2 / 164

        真正的标题是这一行

        正文内容。
        """
        let dummy = OutlineResolver.resolve(markdown: dummyMarkdown,
                                            parsedOutline: "2 / 164",
                                            docName: "book.md")
        XCTAssertEqual(dummy.nodes.first?.title, "真正的标题是这一行")
        XCTAssertTrue(dummy.hadRepairs)
    }

    func testSectionsHaveStableIndexHeadingPathAndContentHash() throws {
        let markdown = """
        # 第一章 引言

        第一段。

        ## 1.1 背景

        第二段。

        # 第二章 方法

        第三段。
        """
        let first = OutlineResolver.resolve(markdown: markdown,
                                            parsedOutline: "",
                                            docName: "book.md")
        XCTAssertEqual(first.sections.map(\.index), [0, 1, 2])
        XCTAssertEqual(first.sections.map(\.heading),
                       ["第一章 引言", "第一章 引言 > 1.1 背景", "第二章 方法"])
        XCTAssertEqual(first.sections[0].body, "第一段。")
        XCTAssertEqual(first.sections[1].body, "第二段。")

        let second = OutlineResolver.resolve(markdown: markdown,
                                             parsedOutline: "",
                                             docName: "book.md")
        XCTAssertEqual(first.sections.map(\.contentHash), second.sections.map(\.contentHash))

        let changed = OutlineResolver.resolve(
            markdown: markdown.replacingOccurrences(of: "第二段。", with: "完全不同的段落。"),
            parsedOutline: "", docName: "book.md")
        XCTAssertNotEqual(first.sections[1].contentHash, changed.sections[1].contentHash)
        XCTAssertEqual(first.sections[0].contentHash, changed.sections[0].contentHash)
    }

    func testQualityScoreRewardsDepthAndRejectsNoise() throws {
        let shallow = [OutlineNode(level: 1, title: "第一章", start: 0, end: 100)]
        let deep = [
            OutlineNode(level: 1, title: "第一章", start: 0, end: 50),
            OutlineNode(level: 2, title: "1.1 小节", start: 50, end: 75),
            OutlineNode(level: 2, title: "1.2 小节", start: 75, end: 100),
        ]
        let shallowScore = OutlineResolver.qualityScore(
            nodes: shallow, totalEntries: 1, anchoredEntries: 1,
            noiseEntries: 0, textLength: 100)
        let deepScore = OutlineResolver.qualityScore(
            nodes: deep, totalEntries: 3, anchoredEntries: 3,
            noiseEntries: 0, textLength: 100)
        XCTAssertGreaterThan(deepScore, shallowScore)

        let noisyScore = OutlineResolver.qualityScore(
            nodes: deep, totalEntries: 3, anchoredEntries: 1,
            noiseEntries: 2, textLength: 100)
        XCTAssertLessThan(noisyScore, deepScore)
        XCTAssertEqual(OutlineResolver.qualityScore(
            nodes: deep, totalEntries: 3, anchoredEntries: 0,
            noiseEntries: 0, textLength: 100), 0)
    }

    /// 目录条目「1、加尔各答…」锚到部标题+章节名同行（「发展 1、加尔各答…」）：
    /// 去标点锚定键包含匹配生效，章节正文从真实标题行开始，不再均匀插值出
    /// 把序言内容并进第 1 章的虚构边界（实测章节摘要串页的根因）。
    func testTOCAnchorsFusedPartHeaderAndChapterTitle() throws {
        let markdown = """
        # 街道地址的故事

        序言之前的介绍内容，讲述桑尼·卡森街道命名的争议故事。

        发展 1、加尔各答：街道地址如何改变贫民窟？

        苏巴哈斯是「为无地址的地方提供地址」组织的项目经理，向印度贫民窟提供街道地址。

        2、海地：街道地址能阻止流行病吗？

        海地 chapter 的正文内容，讨论流行病防治。
        """
        let toc = """
        发展
        1、加尔各答：街道地址如何改变贫民窟？
        2、海地：街道地址能阻止流行病吗？
        """
        let resolved = OutlineResolver.resolve(markdown: markdown,
                                               parsedOutline: toc,
                                               docName: "book.pdf",
                                               tocEntries: OutlineResolver.tocEntries(
                                                   fromChaptersJSON: encode([
                                                       ["level": 1, "title": "发展"],
                                                       ["level": 2, "title": "1、加尔各答：街道地址如何改变贫民窟？"],
                                                       ["level": 2, "title": "2、海地：街道地址能阻止流行病吗？"],
                                                   ])))
        let kolkata = resolved.sections.first { $0.title.contains("加尔各答") }
        XCTAssertNotNil(kolkata)
        XCTAssertTrue(kolkata?.body.contains("苏巴哈斯") ?? false, "章节正文从真实标题行开始")
        XCTAssertFalse(kolkata?.body.contains("桑尼·卡森") ?? true, "序言内容不再并进第 1 章")
    }

    /// 页眉式截断标题（「# 8 伊朗：为什么街道名称」≠ 目录全文）：目录 ⊇ 行的
    /// 前缀包含匹配让截断标题也能锚定，避免该章被均匀插值。
    func testTOCAnchorsTruncatedPageHeaderTitles() throws {
        let markdown = """
        # 8 伊朗：为什么街道名称

        伊朗 chapter 正文，讨论街道名称随革命运动改变。
        """
        let toc = "8、伊朗：为什么街道名称 会随着革命运动而改变？"
        let resolved = OutlineResolver.resolve(markdown: markdown,
                                               parsedOutline: toc,
                                               docName: "book.pdf",
                                               tocEntries: OutlineResolver.tocEntries(
                                                   fromChaptersJSON: encode([
                                                       ["level": 2, "title": "8、伊朗：为什么街道名称 会随着革命运动而改变？"],
                                                   ])))
        XCTAssertEqual(resolved.sections.first?.body, "伊朗 chapter 正文，讨论街道名称随革命运动改变。")
    }

    /// 目录页 OCR 漏印章号章节（9 → 11 缺 10）：insertMissingNumberedChapters
    /// 在前一节点正文区间内找到「10」开头的标题行，插入节点并收紧边界。
    /// （实测《地址的故事》目录页漏掉「10、佛罗里达州的好莱坞」。）
    func testInsertsMissingNumberedChapterFromBody() throws {
        let markdown = """
        序言与第 1-8 章的正文内容。
        # 9 柏林：关于反思过去
        柏林 chapter 正文内容。
        # 10 佛罗里达州的好莱坞：为什么美国人不能停止关于南部联盟街道名称的
        好莱坞 chapter 正文内容，讨论南部联盟街道名称争议。
        # 11 圣路易斯：马丁·路德·金的街道
        圣路易斯 chapter 正文内容。
        """
        let nodes = [
            OutlineNode(level: 2, title: "9、柏林：关于反思过去，纳粹的街道名称告诉了我们什么信息？",
                        start: 14, end: 44, page: 209),
            OutlineNode(level: 2, title: "11、圣路易斯：马丁·路德·金的街道 揭示了美国哪些种族信息？",
                        start: 118, end: 160, page: 247),
        ]
        let (completed, inserted) = OutlineResolver.insertMissingNumberedChapters(
            nodes, markdown: markdown)
        XCTAssertTrue(inserted, "缺章被补回")
        XCTAssertEqual(completed.count, 3)
        XCTAssertEqual(completed[1].title, "10 佛罗里达州的好莱坞：为什么美国人不能停止关于南部联盟街道名称的")
        XCTAssertEqual(completed[1].level, 2)
        XCTAssertEqual(completed[0].end, completed[1].start, "柏林章的右边界收紧到好莱坞起点")
        XCTAssertEqual(completed[1].end, completed[2].start, "好莱坞章右边界到圣路易斯起点")
        // 编号连续的目录不再触发插入；「10 年后…」正文句不算章节起点。
        let contiguous = [
            OutlineNode(level: 2, title: "1、加尔各答", start: 0, end: 30, page: 32),
            OutlineNode(level: 2, title: "2、海地", start: 30, end: 60, page: 57),
        ]
        let (unchanged, noneInserted) = OutlineResolver.insertMissingNumberedChapters(
            contiguous, markdown: "1、加尔各答\n正文。\n10 年后的统计数字出现了。\n2、海地\n")
        XCTAssertFalse(noneInserted)
        XCTAssertEqual(unchanged.count, 2)
    }

    /// resolve 端到端：目录缺章时正则候选胜出的合成文档也能保住完整章节集。
    func testResolveKeepsBodyHeadingWhenTOCMissingChapter() throws {
        let markdown = """
        # 9 柏林：关于反思过去

        柏林 chapter 正文内容。

        # 10 佛罗里达州的好莱坞：为什么美国人不能停止关于南部联盟街道名称的

        好莱坞 chapter 正文内容，讨论南部联盟街道名称争议。

        # 11 圣路易斯：马丁·路德·金的街道

        圣路易斯 chapter 正文内容。
        """
        let toc = "9、柏林：关于反思过去，纳粹的街道名称告诉了我们什么信息？\n11、圣路易斯：马丁·路德·金的街道 揭示了美国哪些种族信息？"
        let resolved = OutlineResolver.resolve(markdown: markdown,
                                               parsedOutline: toc,
                                               docName: "book.pdf",
                                               tocEntries: OutlineResolver.tocEntries(
                                                   fromChaptersJSON: encode([
                                                       ["level": 2, "title": "9、柏林：关于反思过去，纳粹的街道名称告诉了我们什么信息？"],
                                                       ["level": 2, "title": "11、圣路易斯：马丁·路德·金的街道 揭示了美国哪些种族信息？"],
                                                   ])))
        let hollywood = resolved.sections.first { $0.title.contains("好莱坞") }
        XCTAssertNotNil(hollywood, "缺失的第 10 章存在（插入或正则）")
        XCTAssertTrue(hollywood?.body.contains("南部联盟街道名称争议") ?? false)
        // 柏林章的正文边界收紧，不再吞并好莱坞章内容。
        let berlin = resolved.sections.first { $0.title.contains("柏林") }
        XCTAssertFalse(berlin?.body.contains("好莱坞 chapter 正文内容") ?? true)
    }
}

/// 把条目数组编码成 chapters JSON（测试辅助）。
private func encode(_ items: [[String: Any]]) -> String {
    let data = try! JSONSerialization.data(withJSONObject: items, options: [])
    return String(data: data, encoding: .utf8)!
}
