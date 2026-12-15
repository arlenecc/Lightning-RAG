import XCTest
import PDFKit
@testable import BaseAgentCore

/// 章节目录结构回归：目录页解析、OCR 清洗保护、择优/去噪/去重、只重建目录。
final class TableOfContentsTests: XCTestCase {

    // MARK: - P0 目录页解析

    func testTOCLineIgnoresDotLeaderLength() {
        // 实测「未来能源」目录页 105 条里 93 条整行 >90 字符，
        // 旧实现按整行长度 ≤90 判定时全部漏掉。
        let long = "前言 " + String(repeating: ".", count: 110) + " 10"
        let hit = TableOfContents.parseLine(long)
        XCTAssertEqual(hit?.title, "前言")
        XCTAssertEqual(hit?.page, 10)
        XCTAssertNil(TableOfContents.parseLine("前言 这是一段没有页码的正文。"))
    }

    func testTOCParsesBlockAcrossPagesWithLevelAndPage() {
        let raw = """
        <!-- page 3 -->
        目录
        第一章 引言 .......... 1
          1.1 背景 .......... 3
          1.2 目标 .......... 7
        第二章 方法 .......... 15
        <!-- page 4 -->
        第一章 引言
        这是第一章的正文，内容足够长以便和目录区分开来，也用于确认目录页被剔除。
        """
        let result = TableOfContents.parse(raw)
        XCTAssertEqual(result.entries.count, 4)
        XCTAssertEqual(result.entries.map(\.level), [1, 2, 2, 1])
        XCTAssertEqual(result.entries.map(\.printedPage), [1, 3, 7, 15])
        XCTAssertEqual(result.entries.map(\.pdfPage), [3, 3, 3, 3])
        XCTAssertTrue(result.tocLineIndices.count >= 4)
        XCTAssertEqual(TableOfContents.outlineText(result.entries).split(separator: "\n").count, 4)
    }

    /// 层级判定：「第X节」是 L2，章/卷/部/篇仍是 L1；「节奏」这类含「节」字
    /// 的普通词不得因 contains("节") 被误判成节标题。
    func testChineseStructuralLevelUsesMarkerNotContains() {
        XCTAssertEqual(TableOfContents.level(for: "第三章 方法", indent: 0), 1)
        XCTAssertEqual(TableOfContents.level(for: "第一卷 兴起", indent: 0), 1)
        XCTAssertEqual(TableOfContents.level(for: "第二节 目标", indent: 0), 2)
        XCTAssertEqual(TableOfContents.level(for: "第三章 节奏与韵律", indent: 0), 1,
                       "含「节」字但不是「第X节」标记，应判章 L1")
    }

    func testHardWrapJoinKeepsTOCLinesSeparate() {
        let text = """
        第一章 引言 .......... 1
        第二章 方法 .......... 15
        第三章 结论 .......... 42
        """
        let joined = DocumentCleaner.joinHardWrappedLines(text)
        XCTAssertEqual(joined.split(separator: "\n").count, 3,
                       "目录行不得被合并成一行：\(joined)")
    }

    func testTOCEntriesWinOverNoisyHeadingsAndCarryPages() {
        let markdown = """
        ## 米庭

        正文一段。

        ## clan-andwoodie-guthrie/.

        正文二段。

        ## 第一章 引言

        引言正文。
        """
        let entries = [
            TOCEntry(title: "第一章 引言", level: 1, printedPage: 1,
                     pdfPage: 3, lineIndex: 0),
            TOCEntry(title: "1.1 背景", level: 2, printedPage: 3,
                     pdfPage: 3, lineIndex: 1),
            TOCEntry(title: "第二章 方法", level: 1, printedPage: 15,
                     pdfPage: 3, lineIndex: 2),
        ]
        let resolved = OutlineResolver.resolve(markdown: markdown,
                                               parsedOutline: "",
                                               docName: "book.pdf",
                                               includeSections: false,
                                               tocEntries: entries)
        XCTAssertEqual(resolved.source, "toc")
        XCTAssertEqual(resolved.nodes.map(\.title),
                       ["第一章 引言", "1.1 背景", "第二章 方法"])
        XCTAssertEqual(resolved.nodes.map(\.page), [1, 3, 15])
        XCTAssertTrue(resolved.chaptersJSON.contains("\"page\""))
    }

    // MARK: - P1 降噪与评分

    func testNoiseTitlesFromRealScanAreRejected() {
        let noise = [
            "p. 23.", "［13］Ibid.", "(1967): 611–22.", "clan-andwoodie-guthrie/.",
            "—译者注", "——译者注", "All rights reserved.", "1 (1950): 31-55.",
            "第一章 哈布斯堡王朝与自然收藏品 ............................",
            "第一章 大自然的不法分子：", "1898 年，拜耶林克发现了病毒。",
        ]
        for title in noise {
            XCTAssertTrue(DocumentOutline.isNoiseTitle(title), "应判为噪声：\(title)")
        }
        // EPUB NCX 的封面/版权/目录页条目同样不能被 OCR 噪声规则误删。
        let legit = ["第一章 引言", "1.1 背景", "媒体&名人推荐",
                     "序言：为什么街道地址很重要？", "Slide 1：年度计划",
                     "Copyright", "Title Page", "Contents"]
        for title in legit {
            XCTAssertFalse(DocumentOutline.isNoiseTitle(title), "不应判为噪声：\(title)")
        }
    }

    func testQualityScorePrefersCleanOutlineOverNoisyLongOne() {
        let clean = (0..<5).map {
            OutlineNode(level: 1, title: "第\($0)章", start: $0 * 20, end: $0 * 20 + 20)
        }
        let noisy = (0..<60).map {
            OutlineNode(level: 1, title: "条目\($0)", start: $0, end: $0 + 1)
        }
        let cleanScore = OutlineResolver.qualityScore(
            nodes: clean, totalEntries: 5, anchoredEntries: 5,
            noiseEntries: 0, textLength: 100)
        let noisyScore = OutlineResolver.qualityScore(
            nodes: noisy, totalEntries: 60, anchoredEntries: 30,
            noiseEntries: 50, textLength: 100)
        XCTAssertGreaterThan(cleanScore, noisyScore)
    }

    func testResolveDropsNoiseAndDuplicateTitles() {
        let markdown = """
        # 第一章 引言

        引言正文。

        # 第一章 引言

        重复标题的正文。

        # p. 23.

        参考文献片段。

        # 2 (1999)： 109-115.

        另一段参考文献。
        """
        let resolved = OutlineResolver.resolve(markdown: markdown,
                                               parsedOutline: "",
                                               docName: "book.pdf")
        XCTAssertEqual(resolved.nodes.map(\.title), ["第一章 引言"])
        XCTAssertFalse(resolved.chaptersJSON.contains("p. 23."))
    }

    /// EPUB 的 NCX/nav 是结构化目录；P0/P1 的 PDF 专用链路不能破坏它的层级。
    func testEPUBNCXOutlineKeepsNestedLevels() {
        let markdown = """
        # Cover Page

        封面文字。

        # Preface

        序言正文。

        ## Chapter 1

        第一章正文。

        ## Chapter 2

        第二章正文。
        """
        let ncx = """
        Cover Page
        Preface
          Chapter 1
          Chapter 2
        """
        let resolved = OutlineResolver.resolve(markdown: markdown,
                                               parsedOutline: ncx,
                                               docName: "book.epub",
                                               preferParser: true)
        XCTAssertEqual(resolved.source, "parser")
        XCTAssertEqual(resolved.nodes.map(\.title),
                       ["Cover Page", "Preface", "Chapter 1", "Chapter 2"])
        XCTAssertEqual(resolved.nodes.map(\.level), [1, 1, 2, 2])
    }

    func testEPUBNavigationKeepsHierarchyWhenBodyHeadingsOutnumber() {
        func entry(_ title: String, _ level: Int) -> EPUBParser.NavigationEntry {
            EPUBParser.NavigationEntry(title: title, path: "text.xhtml", level: level)
        }
        let nested = [entry("Cover", 1), entry("Part I", 1),
                      entry("Chapter 1", 2), entry("Chapter 2", 2)]
        XCTAssertTrue(EPUBParser.prefersNavigationOutline(
            headingsCount: 5, navigation: nested),
            "NCX 有真实层级时不应被数量更多的正文标题压平")
        XCTAssertTrue(EPUBParser.prefersNavigationOutline(
            headingsCount: 64, navigation: nested),
            "实测 21 条 NCX vs 64 条正文 headings：NCX 仍是权威目录")
        let flat = nested.map { entry($0.title, 1) }
        XCTAssertFalse(EPUBParser.prefersNavigationOutline(
            headingsCount: 5, navigation: flat),
            "无层级优势且正文标题更多时仍按原策略用正文 headings")
    }

    // MARK: - P0 各格式目录链路

    func testMobiNCXLevelIsConvertedFromLibmobiZeroBased() {
        XCTAssertEqual(MobiIndexParser.normalizedLevel(nil), 1, "缺 tag 按顶层")
        XCTAssertEqual(MobiIndexParser.normalizedLevel(0), 1)
        XCTAssertEqual(MobiIndexParser.normalizedLevel(1), 2)
        XCTAssertEqual(MobiIndexParser.normalizedLevel(2), 3)
        XCTAssertEqual(MobiIndexParser.normalizedLevel(9), 6, "层级上限夹紧")
    }

    func testMobiNCXOutlineUsesIndentationAndKeepsLevels() {
        let toc = [
            MobiTOCItem(title: "第一章 引言", level: 1, position: 0),
            MobiTOCItem(title: "1.1 背景", level: 2, position: 1200),
            MobiTOCItem(title: "第二章 方法", level: 1, position: 4300),
        ]
        let resolved = MobiParser.resolveOutline(text: "正文", toc: toc)
        XCTAssertFalse(resolved.outline.contains("#"),
                       "目录必须是 2 空格缩进文本，不能是 Markdown # 前缀")
        XCTAssertEqual(resolved.entries.map(\.level), [1, 2, 1])
        let levels = resolved.outline.components(separatedBy: "\n").map {
            $0.prefix { $0 == " " }.count / 2 + 1
        }
        XCTAssertEqual(levels, [1, 2, 1])
    }

    func testMobiWithoutNCXDoesNotUseBodyLinesOrPageMarkersAsOutline() {
        let text = """
        <!-- page 1 -->
        书名
        版权页
        这是正文第一句，长度足够长以便区别于短行标题结构之中。
        """
        let resolved = MobiParser.resolveOutline(text: text, toc: [])
        XCTAssertTrue(resolved.outline.isEmpty)
        XCTAssertTrue(resolved.entries.isEmpty)
    }

    func testStructuredExtensionsUseExplicitHeadings() {
        for ext in ["docx", "xlsx", "html", "epub", "md", "rst", "tex",
                    "csv", "json", "mobi"] {
            XCTAssertTrue(DocumentOutline.usesExplicitHeadings("book.\(ext)"), ext)
        }
        for ext in ["pdf", "txt", "log", "png"] {
            XCTAssertFalse(DocumentOutline.usesExplicitHeadings("book.\(ext)"), ext)
        }
    }

    /// `.ovis` / `.hybrid` PDF 也必须走目录页解析（此前只有 Vision 走）。
    /// 用真实文字层 PDF（无需 VLM）验证；门控于 RAG_TOC_FIXTURE_DIR。
    func testOvisPDFParsesPrintedTOC() async throws {
        guard let root = ProcessInfo.processInfo.environment["RAG_TOC_FIXTURE_DIR"],
              !root.isEmpty else {
            throw XCTSkip("未设置 RAG_TOC_FIXTURE_DIR，跳过 Ovis 真实 PDF 验证")
        }
        let files = try FileManager.default.contentsOfDirectory(atPath: root)
            .filter { $0.contains("未来能源") && $0.lowercased().hasSuffix(".pdf") }
        guard let file = files.first else {
            throw XCTSkip("夹具目录里没有「未来能源」PDF")
        }
        let url = URL(fileURLWithPath: root).appendingPathComponent(file)
        let options = ParserOptions(pdfEngine: .ovis, maxPages: 10)
        let parsed = try await OvisPDFParser(vlm: nil).parse(
            url: url, options: options, progress: nil)
        XCTAssertGreaterThanOrEqual(parsed.tocEntries.count, 50,
                                    "Ovis 路径应解析出印刷目录页")
        let resolved = OutlineResolver.resolve(
            markdown: parsed.text, parsedOutline: parsed.outline,
            docName: file, includeSections: false,
            tocEntries: parsed.tocEntries)
        XCTAssertEqual(resolved.source, "toc")
        XCTAssertGreaterThanOrEqual(resolved.nodes.count, 50)
        XCTAssertTrue(resolved.nodes.contains { $0.page != nil },
                      "目录页印刷页码应写进 chapters")
    }

    // MARK: - P2 目录候选门槛

    func testTOCYieldsToAnchoredParserOutlineWhenItCannotAnchor() {
        let markdown = """
        # 第一章 引言

        引言正文。

        # 第二章 方法

        方法正文。

        # 第三章 结论

        结论正文。
        """
        let unanchored = [
            TOCEntry(title: "完全不存在的甲", level: 1, printedPage: 1,
                     pdfPage: 1, lineIndex: 0),
            TOCEntry(title: "完全不存在的乙", level: 1, printedPage: 2,
                     pdfPage: 1, lineIndex: 1),
            TOCEntry(title: "完全不存在的丙", level: 1, printedPage: 3,
                     pdfPage: 1, lineIndex: 2),
        ]
        let resolved = OutlineResolver.resolve(
            markdown: markdown,
            parsedOutline: "第一章 引言\n第二章 方法\n第三章 结论",
            docName: "book.md", preferParser: true,
            includeSections: false, tocEntries: unanchored)
        XCTAssertNotEqual(resolved.source, "toc",
                          "目录一条都锚不上、解析器目录能锚上时不应使用插值伪边界")
        XCTAssertEqual(resolved.nodes.map(\.title),
                       ["第一章 引言", "第二章 方法", "第三章 结论"])
    }

    /// 诊断：真实 MOBI 的 INDX/NCX 标签分布，确认层级信息存在哪里。
    func testDiagnoseMobiNCXTags() throws {
        guard let root = ProcessInfo.processInfo.environment["MOBI_LIBRARY_DIR"],
              !root.isEmpty else {
            throw XCTSkip("未设置 MOBI_LIBRARY_DIR")
        }
        var paths: [String] = []
        let enumerator = FileManager.default.enumerator(atPath: root)
        while let element = enumerator?.nextObject() as? String {
            guard ["mobi", "azw3"].contains((element as NSString).pathExtension.lowercased()) else { continue }
            let full = (root as NSString).appendingPathComponent(element)
            guard let size = try? FileManager.default.attributesOfItem(atPath: full)[.size] as? NSNumber,
                  size.intValue < 20 * 1024 * 1024 else { continue }
            paths.append(full)
            if paths.count >= 300 { break }
        }
        var multiLevel: [String] = []
        var kf8Count = 0
        var ncxCount = 0
        var parentTagCount = 0
        for path in paths {
            let name = (path as NSString).lastPathComponent
            do {
                let data = try Data(contentsOf: URL(fileURLWithPath: path))
                let pdb = try MobiPDB(data: data)
                guard let zero = pdb.record(at: 0) else { continue }
                let palm = try MobiPalmHeader(zero)
                let header = (try? MobiHeader(recordZero: zero))
                    ?? MobiHeader.fallback(palm: palm, recordCount: pdb.recordCount)
                let kf8Offset = header.isKF8 ? Int(header.kf8Boundary ?? 0) : 0
                let index = try MobiIndexParser.parseIndex(
                    pdb: pdb, recordIndex: Int(header.ncxIndex),
                    kf8Offset: kf8Offset)
                var tagCounts: [UInt32: Int] = [:]
                var levelValues: [UInt32: Int] = [:]
                for entry in index.entries {
                    for tag in entry.tags.keys { tagCounts[tag, default: 0] += 1 }
                    if let level = entry.tags[4]?.first {
                        levelValues[level, default: 0] += 1
                    }
                }
                ncxCount += 1
                if kf8Offset > 0 { kf8Count += 1 }
                if tagCounts[21] != nil || tagCounts[22] != nil || tagCounts[23] != nil {
                    parentTagCount += 1
                }
                let hasDepth = levelValues.keys.contains { $0 > 0 }
                if hasDepth && multiLevel.count < 8 {
                    multiLevel.append("\(name.prefix(34)) levels=\(levelValues.sorted { $0.key < $1.key }) kf8=\(kf8Offset)")
                }
                if paths.count <= 5 {
                    print("[mobi-tags] \(name.prefix(34)) entries=\(index.entries.count) "
                          + "tags=\(tagCounts.sorted { $0.key < $1.key }) "
                          + "level4=\(levelValues.sorted { $0.key < $1.key }) "
                          + "kf8=\(kf8Offset)")
                }
            } catch {
                if paths.count <= 5 {
                    print("[mobi-tags] \(name.prefix(34)) ERROR \(error.localizedDescription.prefix(60))")
                }
            }
        }
        print("[mobi-tags] scanned=\(paths.count) ncx=\(ncxCount) kf8=\(kf8Count) "
              + "parentTags=\(parentTagCount) multiLevel=\(multiLevel.count)")
        for line in multiLevel { print("[mobi-tags] MULTI \(line)") }
    }

    /// 带真实多级 NCX 的书（tag4 = 0/1/2）：验证 0-based→1-based 归一后端到端正确。
    func testRealMobiMultiLevelNCX() async throws {
        guard let root = ProcessInfo.processInfo.environment["MOBI_LIBRARY_DIR"],
              !root.isEmpty else {
            throw XCTSkip("未设置 MOBI_LIBRARY_DIR")
        }
        // 一本 MOBI、一本 AZW3，两者都必须正确还原多级 NCX。
        let targets = ["Zhong Guo Jian Zhu Chang Shi", "Ming Zhao Na Xie Shi Er"]
        var found: [String] = []
        let enumerator = FileManager.default.enumerator(atPath: root)
        while let element = enumerator?.nextObject() as? String {
            guard ["mobi", "azw3"].contains(
                (element as NSString).pathExtension.lowercased()) else { continue }
            if targets.contains(where: { element.contains($0) }) {
                found.append((root as NSString).appendingPathComponent(element))
            }
        }
        guard !found.isEmpty else { throw XCTSkip("书库里没有多级 NCX 样本") }
        XCTAssertGreaterThanOrEqual(found.count, 2, "应同时覆盖 MOBI 与 AZW3 样本")
        for path in found {
            let name = (path as NSString).lastPathComponent
            let parsed = try await MobiParser(config: nil).parse(
                url: URL(fileURLWithPath: path),
                options: ParserOptions(maxPages: 0), progress: nil)
            XCTAssertGreaterThanOrEqual(Set(parsed.tocEntries.map(\.level)).count, 2,
                                        "\(name) 源 NCX 应为多级")
            let resolved = OutlineResolver.resolve(
                markdown: parsed.text, parsedOutline: parsed.outline,
                docName: name, includeSections: false,
                tocEntries: parsed.tocEntries)
            let levels = Array(Set(resolved.nodes.map(\.level))).sorted()
            let format = (path as NSString).pathExtension
            let ncxLevels = Array(Set(parsed.tocEntries.map(\.level))).sorted()
            let nodeCount = resolved.nodes.count
            print("[mobi-multilevel] \(name) format=\(format) "
                  + "ncxLevels=\(ncxLevels) resolvedLevels=\(levels) "
                  + "nodes=\(nodeCount) source=\(resolved.source)")
            XCTAssertEqual(resolved.source, "toc", "\(name)")
            XCTAssertTrue(levels.contains(1) && levels.contains(2),
                          "\(name) 0-based 的 0/1/2 应变成 1/2/3")
            XCTAssertTrue(resolved.nodes.allSatisfy {
                !DocumentOutline.isNoiseTitle($0.title) && !$0.title.hasPrefix("#")
            }, "\(name)")
        }
    }

    /// 真实 Calibre 藏书库端到端验证：MOBI / AZW3 / PRC 的 NCX 目录树。
    /// 设置 MOBI_LIBRARY_DIR 指向书库根目录，MOBI_LIBRARY_LIMIT 控制抽样数。
    func testRealMobiLibraryProducesAccurateTOC() async throws {
        guard let root = ProcessInfo.processInfo.environment["MOBI_LIBRARY_DIR"],
              !root.isEmpty else {
            throw XCTSkip("未设置 MOBI_LIBRARY_DIR，跳过真实 MOBI 书库验证")
        }
        let limit = Int(ProcessInfo.processInfo.environment["MOBI_LIBRARY_LIMIT"] ?? "") ?? 12
        var paths: [String] = []
        let enumerator = FileManager.default.enumerator(atPath: root)
        while let element = enumerator?.nextObject() as? String {
            let ext = (element as NSString).pathExtension.lowercased()
            guard ["mobi", "azw3", "prc"].contains(ext) else { continue }
            let full = (root as NSString).appendingPathComponent(element)
            guard let size = try? FileManager.default.attributesOfItem(atPath: full)[.size]
                    as? NSNumber, size.intValue < 20 * 1024 * 1024 else { continue }
            paths.append(full)
            if paths.count >= limit * 3 { break }
        }
        XCTAssertFalse(paths.isEmpty, "书库里没有可用的 MOBI/AZW3/PRC 样本")
        // PRC 只有零星几本，确保也被抽到。
        let prcEnumerator = FileManager.default.enumerator(atPath: root)
        while let element = prcEnumerator?.nextObject() as? String {
            guard (element as NSString).pathExtension.lowercased() == "prc" else { continue }
            let full = (root as NSString).appendingPathComponent(element)
            if !paths.contains(full) { paths.insert(full, at: 0) }
            break
        }

        let parser = MobiParser(config: nil)
        var checked = 0
        var withNCX = 0
        for path in paths where checked < limit {
            let name = (path as NSString).lastPathComponent
            do {
                let parsed = try await parser.parse(
                    url: URL(fileURLWithPath: path),
                    options: ParserOptions(maxPages: 0), progress: nil)
                guard !parsed.tocEntries.isEmpty else {
                    print("[mobi-audit] \(name.prefix(38)) NO-NCX "
                          + "text=\(parsed.text.count) "
                          + "head=\(parsed.text.prefix(260).debugDescription)")
                    continue
                }
                withNCX += 1
                checked += 1
                let resolved = OutlineResolver.resolve(
                    markdown: parsed.text, parsedOutline: parsed.outline,
                    docName: name, includeSections: false,
                    tocEntries: parsed.tocEntries)
                let levels = Array(Set(resolved.nodes.map(\.level))).sorted()
                let noisy = resolved.nodes.filter {
                    DocumentOutline.isNoiseTitle($0.title)
                }
                let hashTitles = resolved.nodes.filter {
                    $0.title.hasPrefix("#")
                }
                let pageMarkers = resolved.nodes.filter {
                    $0.title.contains("<!-- page")
                }
                print("[mobi-audit] \(name.prefix(38)) ncx=\(parsed.tocEntries.count) "
                      + "source=\(resolved.source) nodes=\(resolved.nodes.count) "
                      + "levels=\(levels) noise=\(noisy.count) "
                      + "quality=\(String(format: "%.2f", resolved.quality)) "
                      + "titles=\(resolved.nodes.prefix(3).map { $0.title.prefix(18) })")
                XCTAssertEqual(resolved.source, "toc", "\(name)")
                XCTAssertGreaterThanOrEqual(resolved.nodes.count, 3, "\(name)")
                XCTAssertTrue(noisy.isEmpty, "\(name) 目录残留噪声：\(noisy.map(\.title))")
                XCTAssertTrue(hashTitles.isEmpty, "\(name) 目录出现 # 前缀")
                XCTAssertTrue(pageMarkers.isEmpty, "\(name) 目录出现页标记")
                // 老式 KF7 MOBI 的 NCX 常把 tag4 全写 0（扁平目录），
                // 只有源目录本身带层级时才要求输出多级。
                if Set(parsed.tocEntries.map(\.level)).count >= 2 {
                    XCTAssertTrue(resolved.nodes.contains { $0.level >= 2 },
                                  "\(name) 多级 NCX 层级应保留")
                }
            } catch {
                // DRM / 损坏 / 需 VLM 的书跳过，但记录原因。
                print("[mobi-audit] \(name.prefix(38)) SKIP \(error.localizedDescription.prefix(80))")
            }
        }
        print("[mobi-audit] checked=\(checked) withNCX=\(withNCX) paths=\(paths.count)")
        XCTAssertGreaterThan(checked, 0, "至少要有可解析且带 NCX 的样本")
    }

    // MARK: - 旧库重建目录

    func testParseMergedRecoversTOCAfterOCRCleaning() {
        let cached = "目录前言 …… 10 能量！ …… 13 能量就是生命 …… 14 "
            + "我们的生活水平取决于能量 …… 16\n\n前言时代的变化真是大啊！"
        let entries = TableOfContents.parseMerged(cached)
        XCTAssertEqual(entries.count, 4)
        XCTAssertEqual(entries.map(\.title),
                       ["前言", "能量！", "能量就是生命", "我们的生活水平取决于能量"])
        XCTAssertEqual(entries.map(\.printedPage), [10, 13, 14, 16])
    }

    func testRebuildNonPDFFallsBackToChapters() {
        let chapters = """
        [{"level":1,"title":"第一章"},{"level":2,"title":"1.1 背景"}]
        """
        let entries = RAGEngine.entriesForRebuild(
            chaptersJSON: chapters,
            markdown: "# 第一章\n\n正文 …… 42 不是目录页。\n\n## 1.1 背景\n\n正文。",
            docName: "book.epub")
        XCTAssertEqual(entries.map(\.title), ["第一章", "1.1 背景"])
    }

    /// 真实缓存 Markdown：RAG_CACHED_MD_DIR 指向 rag_data/<库>/documents。
    func testRebuildRecoversFullTOCFromRealCachedMarkdown() throws {
        guard let dir = ProcessInfo.processInfo.environment["RAG_CACHED_MD_DIR"],
              !dir.isEmpty else {
            throw XCTSkip("未设置 RAG_CACHED_MD_DIR，跳过旧库真实缓存验证")
        }
        let allFiles = try FileManager.default.contentsOfDirectory(atPath: dir)
            .filter { $0.hasSuffix(".md") }.sorted()
        for cached in allFiles {
            guard let body = try? String(
                contentsOfFile: (dir as NSString).appendingPathComponent(cached),
                encoding: .utf8) else { continue }
            let recovered = TableOfContents.parseMerged(body)
            print("[rebuild-audit] \(cached.prefix(34)) recovered=\(recovered.count)")
        }
        let files = allFiles.filter { $0.contains("未来能源") }
        guard let file = files.first else {
            throw XCTSkip("缓存目录里没有「未来能源」的 Markdown")
        }
        let markdown = try String(
            contentsOfFile: (dir as NSString).appendingPathComponent(file),
            encoding: .utf8)
        // 旧库 chapters 只有 2 条，模拟「已转化完成但目录残缺」的情形。
        let entries = RAGEngine.entriesForRebuild(
            chaptersJSON: "[{\"level\":1,\"title\":\"献词\"}]",
            markdown: markdown, docName: "未来能源：我们能做些什么.pdf")
        XCTAssertGreaterThanOrEqual(entries.count, 50,
                                    "应从缓存 Markdown 还原完整印刷目录")
        let resolved = OutlineResolver.resolve(
            markdown: markdown, parsedOutline: "", docName: "未来能源：我们能做些什么.pdf",
            includeSections: false, tocEntries: entries)
        XCTAssertEqual(resolved.source, "toc")
        XCTAssertGreaterThanOrEqual(resolved.nodes.count, 50)
        XCTAssertTrue(resolved.nodes.contains { $0.page != nil })
        XCTAssertTrue(resolved.nodes.allSatisfy {
            !DocumentOutline.isNoiseTitle($0.title)
        })
    }

    // MARK: - P2 库表与只重建目录

    func testDocumentOutlineQualityRoundTrip() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("toc-store-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try VectorStore(dbPath: dir.appendingPathComponent("index.sqlite").path,
                                    dimension: 2, enableSQLiteVec: false)
        try store.upsertDocument(docName: "book.pdf", digest: "# 目录",
                                 chapters: "[]", mdPath: dir.appendingPathComponent("book.md").path,
                                 outlineSource: "toc", outlineQuality: 0.9)
        let record = try XCTUnwrap(store.getDocumentDigest(docName: "book.pdf"))
        XCTAssertEqual(record.outlineSource, "toc")
        XCTAssertEqual(record.outlineQuality, 0.9, accuracy: 0.001)
        try store.updateDocumentOutline(docID: record.docID, digest: "# 目录2",
                                        chapters: "[]", outlineSource: "regex",
                                        outlineQuality: 0.4)
        let updated = try XCTUnwrap(store.getDocumentDigest(docName: "book.pdf"))
        XCTAssertEqual(updated.outlineSource, "regex")
        XCTAssertEqual(updated.outlineQuality, 0.4, accuracy: 0.001)
    }

    func testTOCEntriesRoundTripFromChaptersJSON() {
        let json = """
        [{"level":1,"title":"第一章 引言","page":1},
         {"level":2,"title":"1.1 背景","page":3}]
        """
        let entries = OutlineResolver.tocEntries(fromChaptersJSON: json)
        XCTAssertEqual(entries.count, 2)
        XCTAssertEqual(entries.map(\.level), [1, 2])
        XCTAssertEqual(entries.map(\.printedPage), [1, 3])
    }

    /// 全格式目录审计：把 RAG_FORMAT_FIXTURE_DIR 指向含各格式样本的目录，
    /// 用真实解析器跑一遍并打印 source / 节点数 / 层级 / 噪声数。
    /// 未设置时跳过，不拖慢常规回归。
    func testFormatOutlineAudit() async throws {
        guard let root = ProcessInfo.processInfo.environment["RAG_FORMAT_FIXTURE_DIR"],
              !root.isEmpty else {
            throw XCTSkip("未设置 RAG_FORMAT_FIXTURE_DIR，跳过全格式目录审计")
        }
        var config = AgentConfig()
        config.workspace = NSTemporaryDirectory()
        let registry = DocumentParserRegistry.makeDefault(config: config)
        let options = ParserOptions(maxPages: 30)
        let files = try FileManager.default.contentsOfDirectory(atPath: root).sorted()
        for name in files {
            let url = URL(fileURLWithPath: root).appendingPathComponent(name)
            guard let parser = registry.freshParser(for: url, options: options) else {
                print("[format-audit] \(name) NO-PARSER")
                continue
            }
            do {
                let parsed = try await parser.parse(url: url, options: options,
                                                    progress: nil)
                let resolved = OutlineResolver.resolve(
                    markdown: parsed.text, parsedOutline: parsed.outline,
                    docName: name,
                    preferParser: OutlineResolver.prefersParserOutline(for: name),
                    includeSections: false, tocEntries: parsed.tocEntries)
                let noise = resolved.nodes.filter {
                    DocumentOutline.isNoiseTitle($0.title)
                }.count
                let levels = Array(Set(resolved.nodes.map(\.level))).sorted()
                let noisy = resolved.nodes.filter {
                    DocumentOutline.isNoiseTitle($0.title)
                }
                XCTAssertTrue(noisy.isEmpty, "\(name) 目录残留噪声：\(noisy.map(\.title))")
                switch name {
                case "SKILL.md":
                    XCTAssertEqual(resolved.source, "toc")
                    XCTAssertGreaterThanOrEqual(resolved.nodes.count, 10)
                    XCTAssertTrue(levels.contains(2) && levels.contains(3))
                case "book.epub":
                    XCTAssertEqual(resolved.source, "toc")
                    XCTAssertGreaterThanOrEqual(resolved.nodes.count, 20)
                    XCTAssertTrue(levels.contains(3), "NCX 层级应保留")
                case "headings.html", "headings.htm", "headings.xhtml":
                    XCTAssertGreaterThanOrEqual(resolved.nodes.count, 5)
                    XCTAssertTrue(levels.contains(1) && levels.contains(2)
                                  && levels.contains(3),
                                  "\(name) 的 h1/h2/h3 层级应保留")
                case "headings.docx":
                    XCTAssertGreaterThanOrEqual(resolved.nodes.count, 4)
                    XCTAssertTrue(levels.contains(1) && levels.contains(2)
                                  && levels.contains(3),
                                  "docx Heading 1/2/3 应保留")
                case "sheets.xlsx", "slides.pptx", "teachers.xlsx":
                    XCTAssertTrue(levels.contains(2),
                                  "\(name) 的 level 2 不应被压平成 1")
                case "deck.pptx":
                    XCTAssertTrue(levels.contains(2))
                    XCTAssertTrue(resolved.nodes.contains {
                        $0.title.contains("第一章 引言")
                    }, "带标题占位符的 slide 目录应包含真实标题")
                case "levels.rst", "index.rst":
                    XCTAssertGreaterThanOrEqual(resolved.nodes.count, 2)
                    XCTAssertTrue(levels.contains(1), "\(name) 顶层标题应识别")
                case "chapters.tex", "sections.tex":
                    XCTAssertGreaterThanOrEqual(resolved.nodes.count, 5)
                    XCTAssertTrue(levels.contains(3),
                                  "\(name) 的 subsection 应识别为第 3 级")
                case "claims.csv", "kgpe.json", "LICENSE.txt",
                     "notes.docx", "page.html", "guide.doc", "poster.tex":
                    XCTAssertEqual(resolved.nodes.count, 0,
                                   "\(name) 输入本身无标题结构，不应产出伪目录")
                default:
                    break
                }
                print("[format-audit] \(name) parser=\(parsed.outline.isEmpty ? "empty" : "yes") "
                      + "toc=\(parsed.tocEntries.count) source=\(resolved.source) "
                      + "nodes=\(resolved.nodes.count) levels=\(levels) noise=\(noise) "
                      + "quality=\(String(format: "%.2f", resolved.quality)) "
                      + "titles=\(resolved.nodes.prefix(6).map { $0.title.prefix(24) })")
            } catch {
                print("[format-audit] \(name) ERROR \(error.localizedDescription)")
            }
        }
    }

    /// 真实 PDF 黄金集：把 RAG_TOC_FIXTURE_DIR 指向含 PDF 的目录。
    /// 未设置时跳过，避免常规回归依赖本机文件。
    func testRealPDFTableOfContentsFixture() throws {
        guard let root = ProcessInfo.processInfo.environment["RAG_TOC_FIXTURE_DIR"],
              !root.isEmpty else {
            throw XCTSkip("未设置 RAG_TOC_FIXTURE_DIR，跳过真实 PDF 黄金集")
        }
        let files = try FileManager.default.contentsOfDirectory(atPath: root)
            .filter { $0.lowercased().hasSuffix(".pdf") }
        XCTAssertFalse(files.isEmpty)
        for file in files {
            let url = URL(fileURLWithPath: root).appendingPathComponent(file)
            guard let pdf = PDFDocument(url: url) else { continue }
            var raw = ""
            for index in 0..<min(20, pdf.pageCount) {
                raw += "<!-- page \(index + 1) -->\n"
                raw += (pdf.page(at: index)?.string ?? "") + "\n"
            }
            let result = TableOfContents.parse(raw)
            guard !result.entries.isEmpty else { continue }
            XCTAssertGreaterThanOrEqual(result.entries.count, 3, "\(file)")
            let resolved = OutlineResolver.resolve(
                markdown: raw, parsedOutline: "", docName: file,
                includeSections: false, tocEntries: result.entries)
            print("[toc-fixture] \(file) entries=\(result.entries.count) "
                  + "nodes=\(resolved.nodes.count) source=\(resolved.source) "
                  + "quality=\(String(format: "%.2f", resolved.quality))")
            XCTAssertEqual(resolved.source, "toc", "\(file)")
            XCTAssertEqual(resolved.nodes.count, result.entries.count, "\(file)")
            XCTAssertTrue(resolved.nodes.allSatisfy {
                !DocumentOutline.isNoiseTitle($0.title)
            }, "\(file) 目录里不应残留噪声条目")
        }
    }
}
