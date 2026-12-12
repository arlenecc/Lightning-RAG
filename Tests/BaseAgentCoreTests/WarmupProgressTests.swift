import XCTest
@testable import BaseAgentCore

/// 预热进度回调：协议默认空实现不破坏其它后端；MLX/GGUF 实现可设置。
final class WarmupProgressTests: XCTestCase {
    /// 只声明 warmup、不实现 setter 的后端，必须仍能编译并工作（默认实现）。
    private final class LegacyWarmup: WarmupLLMService {
        var calls = 0
        func warmup(systemPrompt: String, tools: [JSONValue]) async throws { calls += 1 }
    }

    private final class ProgressWarmup: WarmupLLMService {
        var handler: (@Sendable (String) -> Void)?
        func setWarmupProgressHandler(_ handler: (@Sendable (String) -> Void)?) {
            self.handler = handler
        }
        func warmup(systemPrompt: String, tools: [JSONValue]) async throws {
            handler?("阶段1")
            handler?("阶段2")
        }
    }

    func testLegacyBackendUsesDefaultNoop() async throws {
        let legacy = LegacyWarmup()
        legacy.setWarmupProgressHandler { _ in XCTFail("默认实现不应回调") }
        try await legacy.warmup(systemPrompt: "s", tools: [])
        XCTAssertEqual(legacy.calls, 1)
    }

    func testProgressBackendReportsStages() async throws {
        let service = ProgressWarmup()
        let box = Box()
        service.setWarmupProgressHandler { box.append($0) }
        try await service.warmup(systemPrompt: "s", tools: [])
        XCTAssertEqual(box.lines, ["阶段1", "阶段2"])
        service.setWarmupProgressHandler(nil)
        XCTAssertNil(service.handler, "结束后应能清空回调，避免持有 UI")
    }

    /// 预热 Task 很快完成时，等待必须立即返回，不能拖满 seconds 超时窗口。
    /// 回归：曾用 withTaskGroup + 外部 timeoutTask，cancelAll 取消的是等待者
    /// 而非 timeoutTask 本身，导致每次预热都等满 120s 才返回。
    func testFastWarmupReturnsBeforeTimeout() async throws {
        let task: Task<Void, Error> = Task { @Sendable in }
        let started = Date()
        try await MLXLLMService.awaitWarmupTask(task, seconds: 3)
        let elapsed = Date().timeIntervalSince(started)
        XCTAssertLessThan(elapsed, 1.0,
                          "已完成的预热应立即返回，不该等满 3s（实测 \(elapsed)s）")
    }

    /// 预热 Task 抛错时也要立即返回并传播错误，不等超时窗口。
    func testFailedWarmupPropagatesImmediately() async throws {
        enum Boom: Error { case bang }
        let task: Task<Void, Error> = Task { @Sendable in throw Boom.bang }
        let started = Date()
        do {
            try await MLXLLMService.awaitWarmupTask(task, seconds: 3)
            XCTFail("应抛出预热错误")
        } catch is Boom {
            let elapsed = Date().timeIntervalSince(started)
            XCTAssertLessThan(elapsed, 1.0,
                              "失败的预热应立即返回错误（实测 \(elapsed)s）")
        }
    }
}

private final class Box: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String] = []
    var lines: [String] { lock.lock(); defer { lock.unlock() }; return storage }
    func append(_ s: String) { lock.lock(); storage.append(s); lock.unlock() }
}
