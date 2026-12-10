import Foundation

// MARK: - Wiki Dreaming 空闲后台驱动（参考 RSIAppCoordinator 的轮询模式）
// 「空闲且模型就绪且无在途任务」的窗口触发知识 Wiki 自动重建：
// ① 触发：每分钟轮询一次，由 isEligible 闭包把关（RAG 处于 wiki 模式、
//    Dreaming 开关开启、AppModel 全套空闲状态、模型可用、知识源指纹变化）；
// ② 抢占：用户交互（发送消息）或维护任务启动时，AppModel 在批次边界
//    取消在途 Dreaming 构建（wiki 构建按批落盘，已完成部分保留，
//    下次空闲按增量合并语义续建）；
// ③ 幂等：构建完成的指纹由 AppModel 记账，知识源没变就不再重跑。
// 协调器本身只管轮询节拍，不持有任何业务状态。

final class WikiDreamingCoordinator: @unchecked Sendable {
    /// 轮询节拍：60s（RSI 用 30s；wiki 构建以小时计，无需更密）。
    static let pollIntervalSeconds: TimeInterval = 60

    private let isEligible: () async -> Bool
    private let runBuild: () async -> Void
    private let log: (String) -> Void

    private var enabled = false
    private var pollTask: Task<Void, Never>?
    private let stateLock = NSLock()

    init(isEligible: @escaping () async -> Bool,
         runBuild: @escaping () async -> Void,
         log: @escaping (String) -> Void) {
        self.isEligible = isEligible
        self.runBuild = runBuild
        self.log = log
    }

    /// 按配置开关同步启停（幂等：已启用再启用不重复建轮询任务）。
    func sync(enabled: Bool) {
        stateLock.lock()
        if enabled == self.enabled {
            stateLock.unlock()
            return
        }
        self.enabled = enabled
        stateLock.unlock()
        if enabled {
            start()
        } else {
            stop()
        }
    }

    func stop() {
        stateLock.lock(); defer { stateLock.unlock() }
        enabled = false
        pollTask?.cancel()
        pollTask = nil
    }

    private func start() {
        stateLock.lock(); defer { stateLock.unlock() }
        guard pollTask == nil else { return }
        log("[wiki] Dreaming 模式已启用：空闲且知识源有更新时后台自动构建")
        pollTask = Task { [weak self] in
            await self?.pollingLoop()
        }
    }

    private func pollingLoop() async {
        while !Task.isCancelled {
            try? await Task.sleep(nanoseconds: UInt64(Self.pollIntervalSeconds * 1_000_000_000))
            guard await isEligible() else { continue }
            await runBuild()
        }
    }
}
