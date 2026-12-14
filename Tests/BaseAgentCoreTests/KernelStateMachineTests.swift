import XCTest
@testable import BaseAgentCore

/// P1-c：自动机中断信号不再被吞掉。
final class KernelStateMachineTests: XCTestCase {

    func testNormalToolResultKeepsTheLoopAlive() {
        let outcome = KernelLoop.outcome(data: "ok", result: .ok("done"))
        XCTAssertFalse(outcome.shouldExit)
        XCTAssertEqual(outcome.nextPrompt, "\n")
        XCTAssertFalse(outcome.finished)
    }

    func testInterruptSignalIsPropagatedToTheLoop() {
        let result = ToolResult(success: true, output: "需要用户补充信息",
                               shouldExit: true)
        let outcome = KernelLoop.outcome(data: "需要用户补充信息", result: result)
        XCTAssertTrue(outcome.shouldExit,
                      "toOutcomes 曾恒传 false，中断分支永远不可达")
        XCTAssertNil(outcome.nextPrompt)
        XCTAssertTrue(outcome.finished)
    }

    /// tps 取服务上报值，不再用 completion/首字节间隔现算（那会在短回复里
    /// 因分母趋 0 报出几万）。远端后端不上报该字段时返回 0。
    func testTokenSpeedUsesServiceReportedValue() {
        XCTAssertEqual(KernelLoop.tokenSpeed(from: ["tokens_per_second": 8]), 8.0)
        XCTAssertEqual(KernelLoop.tokenSpeed(from: [
            "completion_tokens": 46, "tokens_per_second": 12]), 12.0)
        XCTAssertEqual(KernelLoop.tokenSpeed(from: ["completion_tokens": 46]), 0.0,
                       "后端未上报 tps 时不展示，绝不用 completion 现算")
        XCTAssertEqual(KernelLoop.tokenSpeed(from: ["tokens_per_second": -3]), 0.0)
    }
}
