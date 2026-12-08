import XCTest
@testable import BaseAgentCore

// MARK: - P4 测试：经验反思者与经验库
// 覆盖：verdicts 后置校验（kind/提案归属/去重）、NO_ENTRY、不可解析抛错、
// 经验库 upsert/检索（bigram）/GC（未触发天数折算）/晋升进基座
// （写入 LongTermMEMORY.md + 谱系节点 + current 链接）。

final class ExperienceReflectorTests: XCTestCase {
    private var root: URL!
    private var components: HarnessComponents!
    private var lineage: Lineage!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-refl-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        components = HarnessComponents(root: root)
        lineage = Lineage(root: root)
        _ = try? components.ensureDefaultTree()
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    private func accepted(_ ids: [String]) -> [Proposal] {
        ids.map { id in
            Proposal(proposalId: id, scope: .INV, targetSignature: "sig-1",
                     edits: [HarnessEdit(component: .c3Memory,
                                         filePath: "LongTermMEMORY.md",
                                         op: .modify, diff: "改",
                                         content: "# 长期记忆\n新增规则\n")],
                     manifest: Manifest(failurePattern: "p"),
                     traceCitations: [])
        }
    }

    private func suite(_ probeId: String, passed: Bool) -> SuiteResult {
        let score: Double = passed ? 1 : 0
        let t = Trajectory(probeId: probeId, harnessVersion: "v0", rep: 1,
                           toolCalls: [], deliverables: [:],
                           terminalState: TerminalState(steps: 1, elapsedSec: 1,
                                                        exit: "completed"),
                           check: CheckResult(passed: passed, score: score))
        let report = EvalReport(harnessVersion: "v0",
                                splitScores: [Split.heldIn.rawValue: [probeId: score]],
                                aggregate: [Split.heldIn.rawValue: score], reps: 1)
        return SuiteResult(report: report, trajectories: [t])
    }

    private func reflector(llm: RSILLM) -> ExperienceReflector {
        ExperienceReflector(session: RoleSession(role: .reflector, llm: llm,
                                                 temperature: 0.3),
                            components: components)
    }

    // MARK: 反思

    func testReflectReturnsVerdictsAndExperience() async throws {
        let json = """
        {"edits":[{"component":"C3","proposal":"ep-1","change":"新增收尾校验规则",
                   "observed":"p1 从挂到过","verdict":"helped"}],
         "experience":{"cue":"当任务要求先读后写时","lesson":"收尾前重新打开校验产物（C3）",
                       "component":"LongTermMEMORY.md","evidence":["e1"],"confidence":"high"}}
        """
        let llm = FakeLLM(responses: [json])
        let (verdicts, entry) = try await reflector(llm: llm).reflect(
            baseVersion: "0", accepted: accepted(["ep-1"]),
            baseSuite: suite("p1", passed: false),
            candSuites: ["ep-1": suite("p1", passed: true)], cycle: 1)
        XCTAssertEqual(verdicts.count, 1)
        XCTAssertEqual(verdicts[0].proposalId, "ep-1")
        XCTAssertEqual(verdicts[0].verdict, .helped)
        XCTAssertNotNil(entry)
        XCTAssertEqual(entry?.confidence, .high)
        XCTAssertEqual(entry?.createdCycle, 1)
    }

    func testReflectNOENTRYYieldsNilExperience() async throws {
        let json = """
        {"edits":[{"component":"C3","proposal":"ep-1","change":"改",
                   "observed":"无分叉","verdict":"no_observed_effect"}],
         "experience":null}
        NO_ENTRY
        """
        let llm = FakeLLM(responses: [json])
        let (verdicts, entry) = try await reflector(llm: llm).reflect(
            baseVersion: "0", accepted: accepted(["ep-1"]),
            baseSuite: suite("p1", passed: false),
            candSuites: ["ep-1": suite("p1", passed: false)], cycle: 2)
        XCTAssertEqual(verdicts.count, 1)
        XCTAssertNil(entry)
    }

    func testReflectValidatesVerdictsDeterministically() async throws {
        // 非法 kind、未验收提案、同组件重复 → 丢弃；只留合法一条。
        let json = """
        {"edits":[
          {"component":"C3","proposal":"ep-1","change":"a","observed":"o","verdict":"helped"},
          {"component":"C3","proposal":"ep-1","change":"b","observed":"o","verdict":"hurt"},
          {"component":"C1","proposal":"ep-9","change":"c","observed":"o","verdict":"helped"},
          {"component":"C3","proposal":"ep-2","change":"d","observed":"o","verdict":"magic"}
        ],
         "experience":null}
        """
        let llm = FakeLLM(responses: [json])
        let (verdicts, _) = try await reflector(llm: llm).reflect(
            baseVersion: "0", accepted: accepted(["ep-1", "ep-2"]),
            baseSuite: suite("p1", passed: false),
            candSuites: ["ep-1": suite("p1", passed: true),
                         "ep-2": suite("p1", passed: true)], cycle: 3)
        XCTAssertEqual(verdicts.count, 1, "应只留 ep-1/C3 首条合法 verdict")
        XCTAssertEqual(verdicts[0].proposalId, "ep-1")
        XCTAssertEqual(verdicts[0].verdict, .helped)
    }

    func testReflectUnparseableThrows() async {
        let llm = FakeLLM(responses: ["完全不是 JSON"])
        do {
            _ = try await reflector(llm: llm).reflect(
                baseVersion: "0", accepted: accepted(["ep-1"]),
                baseSuite: suite("p1", passed: false),
                candSuites: ["ep-1": suite("p1", passed: true)], cycle: 4)
            XCTFail("应抛 ReflectionError.unparseable")
        } catch let error as ReflectionError {
            XCTAssertEqual(error, .unparseable)
        } catch {
            XCTFail("错误类型不符：\(error)")
        }
    }

    func testReflectEmptyAcceptedSkipsLLM() async throws {
        let llm = FakeLLM(responses: ["不应被调用"])
        let (verdicts, entry) = try await reflector(llm: llm).reflect(
            baseVersion: "0", accepted: [], baseSuite: suite("p1", passed: false),
            candSuites: [:], cycle: 5)
        XCTAssertTrue(verdicts.isEmpty)
        XCTAssertNil(entry)
        XCTAssertEqual(llm.callCount, 0)
    }
}

// MARK: - 经验库

final class ExperienceLibraryTests: XCTestCase {
    private var root: URL!
    private var components: HarnessComponents!
    private var lineage: Lineage!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-lib-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        components = HarnessComponents(root: root)
        lineage = Lineage(root: root)
        try? components.ensureDefaultTree()
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    private func entry(id: String, cue: String, component: String = "LongTermMEMORY.md",
                       cycle: Int = 1, lastTriggered: Int = 1,
                       netGain: Double = 0) -> ExperienceEntry {
        ExperienceEntry(entryId: id, cue: cue, lesson: "操作 \(id)",
                        component: component, evidence: ["e"],
                        confidence: .medium, createdCycle: cycle,
                        lastTriggeredCycle: lastTriggered, netGain: netGain)
    }

    private func library(gcDays: Int = 30, interval: Int = 60) -> ExperienceLibrary {
        var config = SPARConfig.default
        config.library.gcUnusedDays = gcDays
        config.idle.minCycleIntervalMinutes = interval
        return ExperienceLibrary(root: root, config: config,
                                 components: components, lineage: lineage)
    }

    func testUpsertReplacesByIdAndPersists() throws {
        let lib = library()
        try lib.upsert(entry(id: "e1", cue: "旧", netGain: 1))
        try lib.upsert(entry(id: "e1", cue: "新", netGain: 2))
        let all = try lib.all()
        XCTAssertEqual(all.count, 1)
        XCTAssertEqual(all[0].cue, "新")
        XCTAssertEqual(all[0].netGain, 2, accuracy: 1e-9)
        // 人读汇总落盘。
        let md = root.appendingPathComponent("library/EXPERIENCE.md")
        XCTAssertTrue(FileManager.default.fileExists(atPath: md.path))
    }

    func testQueryScoresByBigramOverlap() throws {
        let lib = library()
        try lib.upsert(entry(id: "e1", cue: "当工具会删除产物时"))
        try lib.upsert(entry(id: "e2", cue: "股票市场的波动分析"))
        let hits = try lib.query(cue: "工具删除产物", topK: 3)
        XCTAssertEqual(hits.map(\.entryId), ["e1"], "bigram 重叠应命中 e1")
        XCTAssertTrue(try lib.query(cue: "天气预报", topK: 3).isEmpty)
    }

    func testGCRemovesStaleNonPositiveEntries() throws {
        // minCycleIntervalMinutes=1：5 周期 ≈ 0.0035 天 > gcUnusedDays=0 ⇒ 应删。
        let lib = library(gcDays: 0, interval: 1)
        try lib.upsert(entry(id: "stale", cue: "c1", lastTriggered: 0, netGain: 0))
        try lib.upsert(entry(id: "gain", cue: "c2", lastTriggered: 0, netGain: 0.5))
        try lib.upsert(entry(id: "fresh", cue: "c3", lastTriggered: 5, netGain: 0))
        let removed = try lib.gc(currentCycle: 5)
        XCTAssertEqual(removed, ["stale"], "净收益>0 与近期触发的条目不得被 GC")
        XCTAssertEqual(Set(try lib.all().map(\.entryId)), ["gain", "fresh"])
    }

    func testGCLargeWindowKeepsEntries() throws {
        let lib = library(gcDays: 365, interval: 1)
        try lib.upsert(entry(id: "keep", cue: "c1", lastTriggered: 0, netGain: 0))
        XCTAssertTrue(try lib.gc(currentCycle: 100).isEmpty)
    }

    func testRecordTriggerAccumulatesNetGain() throws {
        let lib = library()
        try lib.upsert(entry(id: "e1", cue: "c", netGain: 0))
        try lib.recordTrigger(entryId: "e1", cycle: 3, gain: 0.4)
        try lib.recordTrigger(entryId: "e1", cycle: 4, gain: -0.1)
        let all = try lib.all()
        XCTAssertEqual(all[0].lastTriggeredCycle, 4)
        XCTAssertEqual(all[0].netGain, 0.3, accuracy: 1e-9)
    }

    func testPromoteToBaseWritesMemoryAndLineage() throws {
        let lib = library()
        let promoted = entry(id: "e9", cue: "先读后写任务", cycle: 1, netGain: 0.1)
        let before = try components.currentVersion()
        let ok = try lib.promoteToBase(promoted, threshold: 0.02, cycle: 2)
        XCTAssertTrue(ok)
        let after = try components.currentVersion()
        XCTAssertNotEqual(after, before, "晋升应产生新版本并更新 current 链接")
        let memory = try components.readFile("LongTermMEMORY.md", version: after)
        XCTAssertTrue(memory.contains("先读后写任务"), "经验应写入 LongTermMEMORY.md")
        let history = try lineage.history()
        XCTAssertTrue(history.contains { $0.decision == "promoted" && $0.version == after })
    }

    func testPromoteRejectsDOMComponentsAndLowGain() throws {
        let lib = library()
        XCTAssertFalse(try lib.promoteToBase(
            entry(id: "e1", cue: "c", component: "skills/review", netGain: 0.5),
            threshold: 0.02, cycle: 2), "DOM 组件（skills）不得晋升")
        XCTAssertFalse(try lib.promoteToBase(
            entry(id: "e2", cue: "c", netGain: 0.01), threshold: 0.02, cycle: 2),
            "净收益低于阈值不得晋升")
    }
}
