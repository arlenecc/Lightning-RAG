import XCTest
@testable import BaseAgentCore

// MARK: - P4 测试：空闲调度器与周期检查点
// 覆盖：空闲判定/最小周期间隔/用户交互抢占检测/状态持久化/
// 检查点的保存-加载-删除往返。

final class IdleSchedulerTests: XCTestCase {
    private var root: URL!
    private let t0 = Date(timeIntervalSince1970: 1_700_000_000)

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-sched-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    private func stateFile() -> URL {
        root.appendingPathComponent("ledger/scheduler_state.json")
    }

    private func scheduler(trigger: Int = 5, interval: Int = 60) -> IdleScheduler {
        IdleScheduler(triggerIdleMinutes: trigger, minCycleIntervalMinutes: interval,
                      stateFile: stateFile())
    }

    private func later(_ minutes: Int) -> Date {
        t0.addingTimeInterval(Double(minutes) * 60)
    }

    // MARK: 空闲判定

    func testNoInteractionMeansIdle() {
        let s = scheduler()
        XCTAssertTrue(s.isIdle(at: t0), "无交互记录视为自启动即空闲")
        XCTAssertNil(s.lastInteractionAt)
        XCTAssertTrue(s.canStartCycle(at: t0), "无历史周期应允许启动")
    }

    func testIdleAfterTriggerWindow() {
        let s = scheduler()
        s.noteUserInteraction(at: t0)
        XCTAssertFalse(s.isIdle(at: later(4)), "4 分钟未满触发窗不应空闲")
        XCTAssertTrue(s.isIdle(at: later(5)), "满 5 分钟应空闲")
        XCTAssertTrue(s.isIdle(at: later(300)))
    }

    func testCanStartCycleRespectsMinInterval() {
        let s = scheduler()
        s.markCycleEnded(at: t0)
        XCTAssertFalse(s.canStartCycle(at: later(30)), "距上周期结束 30 分钟 < 60 分钟")
        XCTAssertTrue(s.canStartCycle(at: later(61)))
    }

    func testInteractionBlocksCycleStart() {
        let s = scheduler()
        s.markCycleEnded(at: t0)
        s.noteUserInteraction(at: later(10))
        XCTAssertFalse(s.canStartCycle(at: later(30)), "交互后空闲计时归零")
    }

    // MARK: 抢占检测（编排器契约）

    func testPreemptionDetectableViaLastInteractionChange() {
        let s = scheduler()
        s.noteUserInteraction(at: t0)
        let atStart = s.lastInteractionAt
        XCTAssertEqual(atStart, t0)
        s.noteUserInteraction(at: later(3))
        XCTAssertNotEqual(s.lastInteractionAt, atStart,
                          "周期执行期间的交互必须改变时间戳（抢占信号）")
    }

    // MARK: 持久化

    func testStatePersistsAcrossInstances() {
        let s1 = scheduler()
        s1.noteUserInteraction(at: t0)
        s1.markCycleEnded(at: later(2))
        s1.persist(to: stateFile())

        let s2 = scheduler()
        XCTAssertEqual(s2.lastInteractionAt, t0)
        XCTAssertFalse(s2.canStartCycle(at: later(3)), "重载后应尊重持久化时间戳")
        XCTAssertTrue(s2.canStartCycle(at: later(62)))
    }
}

// MARK: - 检查点往返

final class CycleCheckpointStoreTests: XCTestCase {
    private var root: URL!

    override func setUp() {
        super.setUp()
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-ckpt-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        super.tearDown()
    }

    private func trajectory(_ id: String) -> Trajectory {
        Trajectory(probeId: id, harnessVersion: "h", rep: 1, toolCalls: [],
                   deliverables: [:],
                   terminalState: TerminalState(steps: 1, elapsedSec: 1, exit: "completed"),
                   check: CheckResult(passed: true, score: 1))
    }

    func testSaveLoadRemoveRoundtrip() throws {
        let checkpoint = CycleCheckpoint(cycle: 7,
                                         trajectories: [trajectory("p1"), trajectory("p2")],
                                         completedProbeIds: ["p1", "p2"],
                                         savedAt: "2026-12-07T00:00:00Z")
        try CycleCheckpointStore.save(checkpoint, root: root)
        let loaded = try XCTUnwrap(CycleCheckpointStore.load(cycle: 7, root: root))
        XCTAssertEqual(loaded.cycle, 7)
        XCTAssertEqual(loaded.completedProbeIds, ["p1", "p2"])
        XCTAssertEqual(loaded.trajectories.map(\.probeId), ["p1", "p2"])

        CycleCheckpointStore.remove(cycle: 7, root: root)
        XCTAssertNil(try CycleCheckpointStore.load(cycle: 7, root: root))
    }

    func testLoadMissingReturnsNil() {
        XCTAssertNil(try CycleCheckpointStore.load(cycle: 42, root: root))
    }
}
