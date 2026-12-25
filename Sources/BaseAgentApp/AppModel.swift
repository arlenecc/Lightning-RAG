import Foundation
import AppKit
import BaseAgentCore

// MARK: - UI 模型

struct ChatItem: Identifiable, Equatable {
    enum Role: String { case user, assistant, system }
    let id = UUID()
    var role: Role
    var content: String
    /// 用户消息携带的图像附件（JPEG/PNG 字节），仅用于 UI 缩略图展示。
    var images: [Data]?
    /// 检索即展示：附在本回复后的全部召回切片（含模型参考的 top-1），
    /// 不进模型上下文，仅供用户点击查看原文。
    var citations: [RAGCitation]?
}

struct ToolEvent: Identifiable {
    let id = UUID()
    var name: String
    var arguments: String
    var success: Bool?
    var output: String
    var timestamp = Date()
}

struct LogLine: Identifiable {
    let id = UUID()
    var text: String
    var timestamp = Date()
}

/// 引用切片查看窗口的状态：正在查看哪条回复的第几个切片（0-based）。
struct CitationViewerState: Hashable {
    let messageID: UUID
    var index: Int
}

/// 协作式取消标志：Agent 回调在后台线程读取，UI 在主线程写入。
final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    var isCancelled: Bool {
        lock.lock(); defer { lock.unlock() }
        return value
    }
    func set(_ newValue: Bool) {
        lock.lock(); value = newValue; lock.unlock()
    }
}

/// 确认弹窗取消轮询的一次性状态：confirm 返回后立刻失效，避免迟到的
/// `stopModal` 关掉随后弹出的其它模态框。
private final class ConfirmGuard: @unchecked Sendable {
    private let lock = NSLock()
    private var value = true
    var isActive: Bool {
        lock.lock(); defer { lock.unlock() }
        return value
    }
    func deactivate() {
        lock.lock(); value = false; lock.unlock()
    }
}

/// 维护任务注册表：应用侧所有可能占用模型 / RAG 引擎的 detached Task 统一登记。
/// 同名任务再次启动会取消旧任务；配置切换与退出时统一 cancel + 有界 await，
/// 避免旧任务在引擎关闭后继续写库或占用 GPU。
private final class MaintenanceTaskRegistry: @unchecked Sendable {
    /// 单次收尾等待预算：与外层 10s 看门狗对齐，多个任务并行等待。
    static let defaultTimeoutNanos: UInt64 = 2_000_000_000

    private let lock = NSLock()
    private var tasks: [String: Task<Void, Never>] = [:]

    @discardableResult
    func register(_ key: String, _ task: Task<Void, Never>) -> Task<Void, Never> {
        lock.lock()
        let previous = tasks[key]
        tasks[key] = task
        lock.unlock()
        previous?.cancel()
        return task
    }

    func cancel(_ keys: Set<String>? = nil) {
        lock.lock()
        let snapshot: [Task<Void, Never>]
        if let keys {
            snapshot = tasks.filter { keys.contains($0.key) }.map(\.value)
        } else {
            snapshot = Array(tasks.values)
        }
        lock.unlock()
        for task in snapshot { task.cancel() }
    }

    /// 同步取快照，避免在 async 上下文直接持有 NSLock（Swift 6 警告）。
    private func snapshotTasks() -> [Task<Void, Never>] {
        lock.lock(); defer { lock.unlock() }
        return Array(tasks.values)
    }

    /// 等待已登记任务退出；超时只放行等待，不取消任务（调用方已先 cancel）。
    func waitForExit(timeoutNanos: UInt64 = defaultTimeoutNanos) async {
        let snapshot = snapshotTasks()
        guard !snapshot.isEmpty else { return }
        await withTaskGroup(of: Void.self) { group in
            for task in snapshot {
                group.addTask {
                    _ = await Agent.waitForTaskExit(task, timeoutNanos: timeoutNanos)
                }
            }
            for await _ in group {}
        }
    }

    /// 统一入口：先取消再等待；等待超时后强制放行，避免退出/应用配置被卡死。
    func cancelAndWait(timeoutNanos: UInt64 = defaultTimeoutNanos) async {
        cancel()
        await waitForExit(timeoutNanos: timeoutNanos)
    }
}

/// 无人值守标志：定时任务执行期间置位。此时没有用户坐在屏幕前等待
/// 确认弹窗，`confirm` 自动放行（并记录日志）、`askUser` 直接返回 nil。
/// 与 `CancelFlag` 一样用锁做跨线程读取。
final class UnattendedFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    var isOn: Bool {
        lock.lock(); defer { lock.unlock() }
        return value
    }
    func set(_ newValue: Bool) {
        lock.lock(); value = newValue; lock.unlock()
    }
}

/// 运行代际：跨线程事件回调在派发到主线程**之前**快照当前代际，主线程侧
/// 执行时校验，避免旧轮次的迟到事件（如 rag 引用气泡）挂到新一轮气泡上。
final class GenerationFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    var current: Int {
        lock.lock(); defer { lock.unlock() }
        return value
    }
    func set(_ newValue: Int) {
        lock.lock(); value = newValue; lock.unlock()
    }
}

// MARK: - Callbacks

/// 把 AgentCallbacks 的事件桥接到主线程 UI。
final class UICallbacks: AgentCallbacks, @unchecked Sendable {
    private weak var model: AppViewModel?
    private let cancel: CancelFlag
    /// 定时任务执行期间为 true：无人值守，确认自动放行。
    private let unattended: UnattendedFlag
    private let generation: GenerationFlag

    init(model: AppViewModel, cancel: CancelFlag, unattended: UnattendedFlag,
         generation: GenerationFlag) {
        self.model = model
        self.cancel = cancel
        self.unattended = unattended
        self.generation = generation
    }

    func isCancelled() -> Bool { cancel.isCancelled }

    func onContent(_ text: String) {
        DispatchQueue.main.async { [weak self] in self?.model?.appendContent(text) }
    }

    func onContentReset() {
        DispatchQueue.main.async { [weak self] in self?.model?.resetStreamedContent() }
    }

    func onReasoning(_ text: String) {
        DispatchQueue.main.async { [weak self] in self?.model?.appendReasoning(text) }
    }

    func onToolStart(_ name: String, _ args: [String: JSONValue]) {
        // UI 工具气泡属于日志展示副本；实际执行参数由 dispatcher 原样使用。
        let safeArgs = LogRedactor.redact(args)
        DispatchQueue.main.async { [weak self] in
            self?.model?.beginTool(name: name, args: safeArgs)
        }
    }

    func onToolEnd(_ name: String, _ result: ToolResult) {
        let safeResult = LogRedactor.redact(result)
        DispatchQueue.main.async { [weak self] in
            self?.model?.finishTool(name: name, result: safeResult)
        }
    }

    func onLog(_ line: String) {
        DispatchQueue.main.async { [weak self] in self?.model?.appendLog(line) }
    }

    func onUsage(_ usage: [String: Int]) {
        DispatchQueue.main.async { [weak self] in
            self?.model?.totalTokens = usage["total_tokens"] ?? usage["total"] ?? 0
        }
    }

    func onTokenSpeed(_ totalTokens: Int, _ speed: Double) {
        DispatchQueue.main.async { [weak self] in
            self?.model?.tokenSpeed = speed
        }
    }

    func onPlanUpdated(_ plan: Plan?) {
        DispatchQueue.main.async { [weak self] in self?.model?.plan = plan }
    }

    func onError(_ message: String) {
        DispatchQueue.main.async { [weak self] in
            self?.model?.appendLog("ERROR \(message)")
            self?.model?.appendSystem(message)
        }
    }

    func onContextShrunk(_ summary: String, _ reason: String) {
        DispatchQueue.main.async { [weak self] in
            self?.model?.appendLog("[context] 已收缩（\(reason)）：\(summary.prefix(200))")
        }
    }

    func onSkillSuggested(_ skill: SkillSuggestion) {
        DispatchQueue.main.async { [weak self] in
            self?.model?.appendLog("[skill] 重复请求，可固化为技能：\(skill.name)")
        }
    }

    func onRetrievedChunks(_ chunks: [RAGCitation]) {
        // 在回调线程快照代际；派发到主线程时若已换轮次则丢弃，避免旧轮次
        // 的检索气泡挂到新回复上。
        let generation = self.generation.current
        DispatchQueue.main.async { [weak self] in
            self?.model?.attachCitations(chunks, generation: generation)
        }
    }

    func confirm(_ message: String) -> Bool {
        // 定时任务无人值守执行：没有用户可以点击确认。高风险工具按任务创建时
        // 用户批准的 prompt 自动放行，但把每一次放行显式写进日志，便于事后审计。
        if unattended.isOn {
            DispatchQueue.main.async { [weak self] in
                self?.model?.appendLog(
                    "[schedule] 无人值守：自动批准一次工具调用（"
                    + String(message.prefix(120)).replacingOccurrences(of: "\n", with: " ")
                    + "…）")
            }
            return true
        }
        // 弹窗前已取消：直接拒绝，不必再打扰用户。
        let flag = model?.cancelFlag ?? CancelFlag()
        if flag.isCancelled { return false }
        // 弹窗期间轮询取消：用户点「停止」后同步模态框会立即以「拒绝」收尾，
        // 不再出现「取消了对话但确认框还挂着」的悬挂状态。
        let cancelWatcher = DispatchSource.makeTimerSource(queue: .global(qos: .userInitiated))
        let watchState = ConfirmGuard()
        cancelWatcher.schedule(deadline: .now() + 0.2, repeating: 0.2)
        cancelWatcher.setEventHandler {
            guard watchState.isActive, flag.isCancelled else { return }
            DispatchQueue.main.async {
                // 只中止仍在进行中的本次确认弹窗；已结束或没有模态框时不干预。
                guard watchState.isActive, NSApp.modalWindow != nil else { return }
                NSApp.stopModal(withCode: .alertFirstButtonReturn)
                watchState.deactivate()
            }
        }
        cancelWatcher.resume()
        defer { watchState.deactivate(); cancelWatcher.cancel() }
        return runOnMain {
            let alert = NSAlert()
            alert.messageText = L("需要确认")
            alert.alertStyle = .warning
            // 默认按钮是「拒绝」：回车/误触不会自动放行高风险操作。
            alert.addButton(withTitle: L("拒绝"))
            alert.addButton(withTitle: L("允许"))

            // 确认文案现在包含完整实参（不能只显示摘要，否则「批准 A、执行 B」）。
            // 长参数放进可滚动附件视图，既不撑爆弹窗，也保证用户能看完。
            if message.count > 600 {
                alert.informativeText = L("请核对下面实际执行的完整参数：")
                let frame = NSRect(x: 0, y: 0, width: 560, height: 260)
                let textView = NSTextView(frame: frame)
                textView.string = message
                textView.isEditable = false
                textView.isRichText = false
                textView.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
                textView.textContainerInset = NSSize(width: 4, height: 4)
                let scroll = NSScrollView(frame: frame)
                scroll.documentView = textView
                scroll.hasVerticalScroller = true
                scroll.borderType = .bezelBorder
                alert.accessoryView = scroll
            } else {
                alert.informativeText = message
            }
            return alert.runModal() == .alertSecondButtonReturn
        }
    }

    func askUser(_ prompt: String) -> String? {
        if unattended.isOn {
            DispatchQueue.main.async { [weak self] in
                self?.model?.appendLog(
                    "[schedule] 无人值守：跳过提问，改为由 Agent 自行决策（"
                    + String(prompt.prefix(120)).replacingOccurrences(of: "\n", with: " ")
                    + "…）")
            }
            return nil
        }
        return runOnMain {
            let alert = NSAlert()
            alert.messageText = L("需要补充信息")
            alert.informativeText = prompt
            alert.addButton(withTitle: L("提交"))
            alert.addButton(withTitle: L("取消"))
            let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 420, height: 24))
            field.placeholderString = L("请输入…")
            alert.accessoryView = field
            guard alert.runModal() == .alertFirstButtonReturn else { return nil }
            let value = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            return value.isEmpty ? nil : value
        }
    }

    func onFinished() {
        // 旧回调没有代际信息：若在这里写 isRunning/cancelFlag，迟到回调会打穿
        // 新一轮运行状态。运行状态统一由 AppViewModel 的 runTask completion
        // 在代际校验通过后调用 finishRun() 收口；这里只做旁路日志/统计。
        DispatchQueue.main.async { [weak self] in
            self?.model?.appendLog("[request] Agent 完成回调（运行状态由 runTask 收口）")
        }
    }

    private func runOnMain<T>(_ body: () -> T) -> T {
        if Thread.isMainThread { return body() }
        return DispatchQueue.main.sync(execute: body)
    }
}

// MARK: - AppViewModel

@MainActor
final class AppViewModel: ObservableObject {
    @Published var config: AgentConfig
    /// 识别测试窗口使用的临时配置（含尚未保存的自定义 OCR 设置）；为空时回退 `config`。
    @Published var ocrLabConfig: AgentConfig?
    /// 转换工具窗口使用的临时配置（含尚未保存的 OCR / PDF 设置）；为空时回退 `config`。
    /// 仅作为解析参数快照，不写回 config.json，也不重建 Agent。
    @Published var converterConfig: AgentConfig?
    @Published var chatItems: [ChatItem] = []
    /// 引用切片查看窗口当前展示的位置；nil 表示窗口显示占位内容。
    @Published var citationViewer: CitationViewerState?
    /// 定时任务列表（侧栏展示，来自 ScheduleStore 的变更通知）。
    @Published var scheduledTasks: [ScheduledTask] = []
    @Published var reasoning = ""
    @Published var logs: [LogLine] = []
    @Published var toolEvents: [ToolEvent] = []
    @Published var plan: Plan?
    @Published var isRunning = false {
        didSet {
            if !isRunning {
                flushQueuedSends()
                drainScheduledTasks()
            }
        }
    }
    @Published var statusText = L("就绪")
    @Published var totalTokens = 0
    @Published var tokenSpeed: Double = 0
    @Published var ragStatusText = L("RAG 未就绪")
    @Published var isSyncing = false {
        didSet { if !isSyncing { flushQueuedSends() } }
    }
    /// 已请求停止、正在等当前解析/embedding 批次收尾。
    @Published var isStoppingSync = false
    /// 正在手动清理向量库内的重复切片。
    @Published var isDeduplicating = false {
        didSet { if !isDeduplicating { flushQueuedSends() } }
    }
    /// 正在构建/续建向量库的 ANN 索引（构建期间检索会按超时跳过）。
    @Published var isBuildingANN = false {
        didSet { if !isBuildingANN { flushQueuedSends() } }
    }
    /// 正在构建知识图谱（辅助模型抽取实体/关系）。
    @Published var isBuildingKG = false {
        didSet { if !isBuildingKG { flushQueuedSends() } }
    }
    /// 正在构建知识 Wiki（辅助模型/主模型 isolated 抽取词条）。
    @Published var isBuildingWiki = false {
        didSet { if !isBuildingWiki { flushQueuedSends() } }
    }
    /// 知识 Wiki 词条数（构建完成/进入 wiki 配置块时刷新）。
    @Published var wikiPageCount = 0
    /// 上次 wiki 构建报告的一行摘要（build-report.json；无报告为 nil）。
    @Published var wikiReportSummary: String?
    /// 正在对知识图谱做实体消歧（向量语义相似度合并同指实体）。
    @Published var isResolvingEntities = false {
        didSet { if !isResolvingEntities { flushQueuedSends() } }
    }
    /// 正在构建/续建检索阅读模式的 ANN 向量索引。
    @Published var isBuildingColbertANN = false
    /// 检索阅读模式向量索引构建结果摘要。
    @Published var colbertIndexSummary = ""
    /// 检索阅读模式 ANN 构建任务与取消标志（块间生效，已写块保留）。
    private var colbertANNBuildTask: Task<Void, Never>?
    private let colbertANNCancelFlag = CancelFlag()
    /// 知识图谱是否已构建（决定 4 种图谱检索策略是否可选）。
    @Published var knowledgeGraphBuilt = false
    @Published var knowledgeGraphEntityCount = 0
    @Published var knowledgeGraphRelationCount = 0
    /// 维护态期间用户发来的消息：旧实现直接 return 静默丢弃，改为排队，
    /// 等维护结束（或上一轮生成结束）后依次自动发送。
    private struct QueuedSend {
        let text: String
        let images: [Data]
    }
    private var queuedSends: [QueuedSend] = []
    /// ANN 索引摘要（设置窗口显示，来自 RAG status 快照）。
    @Published var annStatusText = L("ANN 索引未构建")
    /// 二值 ANN 索引摘要（stage 1 自研 bann；未构建时显示回退提示）。
    @Published var binaryANNStatusText = L("二值 ANN 索引未构建")
    /// 闲时后台章节摘要的进度（设置窗口显示）。
    @Published var bookSummaryStatusText = L("章节摘要：空闲")
    /// 当前索引与配置不匹配，需要用户显式重建。
    @Published var vectorRebuildRequired = false
    @Published var vectorRebuildReason = ""
    /// 当前模式向量/编码完备状态（设置窗口 RAG 模式配置区显示）。
    @Published var vectorCompletenessText = L("向量库：未统计")
    @Published var vectorIsComplete = true
    /// 手动补做向量进行中。
    @Published var isBackfillingVectors = false
    @Published var isModelLoading = false
    /// 主模型加载完成后的 KV 预热阶段；期间禁止发送消息，避免和 prefill 争夺模型。
    @Published var isWarmingUp = false
    @Published var mainModelLoaded = false
    @Published var auxModelLoaded = false

    let cancelFlag = CancelFlag()
    /// 定时任务执行期间置位，供 UICallbacks 判断无人值守。
    let unattendedFlag = UnattendedFlag()
    /// 最近一次构建 Agent 时加载的 BASE system prompt
    /// （来自 `<workspace>/assets/system_prompt.txt`）。只在启动 / 应用配置时刷新，
    /// 会话进行中不重读，避免 system 前缀抖动导致 KV cache 全量重建；
    /// 编辑文件后重启（或重新应用配置）生效。
    private var baseSystemPrompt = BASE_SYSTEM_PROMPT
    private(set) var agent: Agent?
    /// RSI 空闲自改进协调器（启用 RSI 后驱动后台自探测周期）。
    private var rsiCoordinator: RSIAppCoordinator?
    /// wiki Dreaming 空闲后台构建协调器（参考 RSIAppCoordinator 的轮询模式）。
    private var dreamingCoordinator: WikiDreamingCoordinator?
    /// 当前 wiki 构建是否由 Dreaming 触发（交互抢占与指纹记账只针对 Dreaming 构建）。
    private var wikiBuildIsDreaming = false
    /// Dreaming 构建整批失败的最近时间（冷却期内不再自动重试）。
    private var dreamingLastFailureAt: Date?
    /// 应用启动时间：Dreaming 的启动错峰冷却基准（大库启动期本就吃紧，
    /// 预热结束后 RSI/摘要/Dreaming 同时被唤醒，构建延迟到启动 3 分钟后）。
    private let launchedAt = Date()
    private var streamingID: UUID?
    private var pendingToolIndices: [String: [Int]] = [:]
    private var runTask: Task<Void, Never>?
    /// 已到期但还没执行的定时任务（对话/维护占用时排队）。
    private var scheduledQueue: [ScheduledTask] = []
    /// 忙时重试等待：避免每 5 秒重建一个 Task。
    private var scheduledRetryTask: Task<Void, Never>?
    /// 启动瞬间预加载的异步 Task 可能还没置位 `isModelLoading`，
    /// 给一次 5 秒宽限，避免把刚恢复的任务误判为「模型未加载」直接跳过。
    private var didWaitForInitialPreload = false
    private var syncTask: Task<Void, Never>?
    /// 所有后台维护任务的统一登记处；具体业务指针（zoneSyncTask / syncTask 等）
    /// 仍保留，供各功能自身做状态复位，生命周期收尾只看这个注册表。
    private let maintenanceTasks = MaintenanceTaskRegistry()
    private enum MaintenanceKey {
        static let modelDownload = "model-download"
        static let summarySession = "summary-session"
        static let dedupePreview = "vector-dedupe-preview"
        static let dedupeApply = "vector-dedupe-apply"
        static let zoneDedupe = "zone-dedupe"
        static let annPrepare = "ann-prepare"
        static let annBuild = "ann-build"
        static let annDrop = "ann-drop"
        static let colbertANN = "colbert-ann"
        static let zoneSync = "zone-sync"
        static let backfill = "vector-backfill"
        static let kgBuild = "kg-build"
        static let wikiBuild = "wiki-build"
        static let entityResolution = "entity-resolution"
        static let knowledgeSync = "knowledge-sync"
        static let modelRestore = "model-restore"
    }
    /// 多分区同步：当前分区同步 Task 与目标分区 id（供「停止同步」中断对应 engine）。
    private var zoneSyncTask: Task<Void, Never>?
    @Published private(set) var zoneSyncEngineID: String?
    /// 当前分区同步的展示文案（含进度），显示在设置面板工作目录区。
    @Published var zoneSyncStatusText = ""
    /// 空闲内存回收：无前台活动 3 分钟后释放可重建的 OCR 权重。
    private var idleUnloadTask: Task<Void, Never>?
    /// 闲时摘要计时：需要比 OCR 回收更长的空闲窗口，避免和前台抢 GPU。
    private var idleSummaryTask: Task<Void, Never>?
    /// 闲时章节摘要会话；只在该会话内使用辅助模型，结束后卸载临时模型。
    private var summarySessionTask: Task<Void, Never>?
    /// 当前会话的协调器。懒创建，避免启动时在同步路径上打开大向量库。
    private var summaryCoordinator: BookSummaryCoordinator?
    /// 会话收尾任务：同步/退出/配置切换等需要串行等待模型释放。
    private var summaryStopTask: Task<Void, Never>?
    /// 每次开始/停止会话递增，旧会话的迟到回调不能覆盖新状态。
    private var summarySessionToken = 0
    /// 每次同步/取消同步递增，旧同步的收尾不能清掉新同步的状态。
    private var syncGeneration = 0
    /// 跨线程回调快照用；读写仍以 runGeneration 的访问点为准。
    private let runGenerationFlag = GenerationFlag()
    private var runGeneration: Int {
        get { runGenerationFlag.current }
        set { runGenerationFlag.set(newValue) }
    }
    private var contentBuffer = ""
    private var reasoningBuffer = ""
    private var summaryFilter = SummaryStreamFilter()
    private var flushScheduled = false
    /// 本轮是否已把第一个 chunk 刷到 UI。首字节延迟是用户最敏感的指标，
    /// 不该为了 50ms 批处理再等一轮。
    private var didFirstFlush = false
    /// 本轮是否已把游离 `</think>` 之前的思考从正文搬到思考区。
    private var didReclassifyStrayThink = false
    /// 本条流式消息的正文（含已 flush 到气泡的部分）是否出现过 '<'。
    /// `</think>` 必然含 '<'；未出现过就绝无可能需要重分类，可跳过每 token 的
    /// 「整段正文拼接 + 全文扫描」O(n²) 开销。一旦出现则保持 true（标签可能跨 chunk）。
    private var streamingSawAngleBracket = false
    private var ragStatusRefreshing = false
    private var configGeneration = 0
    /// `applyConfig { sync }` 路径：记住应用配置前已加载的模型，同步结束后再恢复。
    private var pendingSyncRestore: (main: Bool, aux: Bool)?
    // MARK: RAG MCP 服务（供其它大模型应用对接，共享同一个知识库引擎）
    @Published var ragMCPRunning = false
    private var ragMCPServer: RAGMCPServer?

    /// 启动 RAG MCP 服务（MCP 2025-06-18 Streamable HTTP）。
    /// 与 App 内 RAG 共用同一个 `RAGEngine`：入库/检索/删除就是同一套既有流程。
    @MainActor
    func startRAGMCPService() {
        guard let engine = agent?.ragEngine else {
            appendLog("[rag-mcp] Agent 未就绪，无法启动 MCP 服务")
            return
        }
        stopRAGMCPService(persistDisabled: false)
        let options = RAGMCPServerOptions(
            listenLAN: config.ragMCPListenLan,
            port: config.ragMCPPort)
        let server = RAGMCPServer(engine: engine, options: options) { [weak self] line in
            Task { @MainActor [weak self] in self?.appendLog(line) }
        }
        do {
            try server.start()
            ragMCPServer = server
            ragMCPRunning = true
            config.ragMCPEnabled = true
            try? config.save(Self.configPath)
            appendLog("[rag-mcp] MCP 服务已启动："
                + "http://\(config.ragMCPListenLan ? "0.0.0.0" : "127.0.0.1"):\(config.ragMCPPort)/mcp")
        } catch {
            appendLog("[rag-mcp] 启动失败：\(error.localizedDescription)")
        }
    }

    /// 停止 RAG MCP 服务。`persistDisabled=false` 用于配置重建等场景：
    /// 只停实例，不把用户「启用」的开关落盘成关闭。
    @MainActor
    func stopRAGMCPService(persistDisabled: Bool = true) {
        guard ragMCPServer != nil || ragMCPRunning else {
            if persistDisabled, config.ragMCPEnabled {
                config.ragMCPEnabled = false
                try? config.save(Self.configPath)
            }
            return
        }
        ragMCPServer?.stop()
        ragMCPServer = nil
        ragMCPRunning = false
        if persistDisabled {
            config.ragMCPEnabled = false
            try? config.save(Self.configPath)
        }
    }

    /// 只更新监听配置（不重建 Agent）：成功返回 true，端口非法返回 false。
    @MainActor
    @discardableResult
    func updateRAGMCPSettings(listenLAN: Bool, port: Int) -> Bool {
        guard (1...65535).contains(port) else { return false }
        config.ragMCPListenLan = listenLAN
        config.ragMCPPort = port
        do {
            try config.save(Self.configPath)
        } catch {
            appendLog("[rag-mcp] 配置保存失败: \(error.localizedDescription)")
        }
        return true
    }

    static var configPath: String {
        (NSHomeDirectory() as NSString).appendingPathComponent(".base-agent/config.json")
    }

    init() {
        config = AgentConfig.load(Self.configPath)
        config.ensureWorkspace()
        // `AgentLog` 只写 stderr + sink；不接线的话 `[mlx-kv] rebuild/prefix-reuse`、
        // `[mlx] prompt=... tps` 这类关键诊断在 UI 日志里永远看不到。
        // 必须在 config 初始化之后：闭包捕获 self 前所有存储属性都要就绪。
        AgentLog.sink = { [weak self] line in
            Task { @MainActor [weak self] in self?.appendLog(line) }
        }
        buildAgent()
        checkDefaultModels()
        appendLog("base-agent 启动，workspace=\(config.workspace)")
        // 上次退出时未完成的计划不跨启动恢复：直接丢弃，避免开盘即自动续跑。
        if agent?.discardPersistedPlan() == true {
            appendLog("[plan] 已清除上次未完成的计划")
        }
        // 启动时是否预加载主模型由 auto_preload_main 控制；辅助模型需在设置中
        // 显式启用后才加载。模型缺失时只记录可诊断错误，不阻塞启动。
        let shouldPreloadMain = config.llmProvider == "local" && config.autoPreloadMain
        if !shouldPreloadMain, config.llmProvider == "local" {
            appendLog("[model] 已关闭启动预加载，主模型需在配置窗口手动加载")
        }
        if !config.auxEnabled {
            appendLog("[model] 辅助模型未启用，启动时不加载")
        }
        if missingDefaultModels.isEmpty {
            // 启动期 GPU 仲裁：主模型 preload + 全量前缀预热（实测 40~55s）是
            // 启动阶段最重的 GPU 任务，Embedding/Reranker/ColBERT 的 preload 与
            // 向量回填会同时抢 GPU，互相拖慢且造成 token 间抖动。
            // 让后台预加载等主预热结束再启动；主模型不预加载/加载失败/配置切换时
            // 这个 Task 会立即结束，不会把 RAG 预加载永久卡住。
            let mainPreloadTask = Task {
                await preloadModels(main: shouldPreloadMain,
                                    aux: config.auxEnabled)
            }
            Task {
                await preloadRAGModels(waitForMainPreload: mainPreloadTask)
            }
        } else {
            // 默认模型缺失：预加载必然失败，等下载补齐后由用户重新触发加载。
            appendLog("[models] 默认模型缺失，已跳过预加载："
                + missingDefaultModels.map(\.repo).joined(separator: ", "))
            // 但向量回填续做不应被无关模型（如主 LLM）缺失阻断：
            // 普通模式回填在无模型时也能读 pending；这里独立 kick 一次。
            // 与 preloadRAGModels 末尾的 kick 幂等。
            kickAllRAGBackfills()
        }
        // 即使无需预加载模型（API 模式/未启用辅助模型），也要让闲时摘要
        // 在启动后按空闲计时自动开始。
        scheduleIdleUnload()
        // 按配置恢复 RAG MCP 服务（默认关闭；上次运行中才会自动重启）。
        if config.ragMCPEnabled {
            startRAGMCPService()
        }
    }

    // MARK: 默认模型下载（hf-mirror）

    /// 当前配置需要但本地尚未就绪的默认模型（arlenecc/<模型名>）。
    @Published var missingDefaultModels: [RequiredModel] = []
    @Published var isDownloadingModels = false
    /// 0...1，按「已就绪字节 / 需下载总字节」聚合全部缺失模型。
    @Published var modelDownloadProgress: Double = 0
    @Published var modelDownloadStatusText = ""
    private var modelDownloadTask: Task<Void, Never>?
    private var downloadPromptShown = false
    private let hfDownloader = HFModelDownloader()

    /// 检查当前配置引用的本地模型是否就绪（权重 + MLX/ONNX 必需的 tokenizer）。
    func checkDefaultModels() {
        missingDefaultModels = RequiredModelCatalog.missingModels(for: config)
    }

    /// 首启提醒：模型缺失时弹窗让用户选择「自动下载补全」或「自行下载指定」。
    /// 选择自行下载指定后写入配置持久化，不再自动下载；未就绪前对话与同步
    /// 仍不可用，直到用户在配置窗口指定好可用模型。
    func promptModelDownloadIfNeeded() {
        guard !missingDefaultModels.isEmpty, !isDownloadingModels,
              config.autoDownloadMissingModels,
              !downloadPromptShown else { return }
        downloadPromptShown = true
        let names = missingDefaultModels
            .map { "\($0.kind)：\($0.repo)" }
            .joined(separator: "\n")
        let alert = NSAlert()
        alert.messageText = L("默认模型缺失，需要联网下载或自行指定")
        alert.informativeText = L("以下默认模型尚未就绪：\n\(names)\n\n")
            + L("· 自动下载补全：从 \(HFModelDownloader.defaultMirrorBase) 下载运行")
            + L("所需文件（支持断点续传，中断后可继续），完成后才能正常使用软件；\n")
            + L("· 自行下载指定：不再自动下载，由你自行获取模型并在配置窗口指定")
            + L("各阶段使用的模型，配置就绪后自动解除限制。")
        alert.addButton(withTitle: L("自动下载补全"))
        alert.addButton(withTitle: L("自行下载指定"))
        alert.addButton(withTitle: L("稍后再说"))
        NSApp.activate(ignoringOtherApps: true)
        switch alert.runModal() {
        case .alertFirstButtonReturn:
            startModelDownload()
        case .alertSecondButtonReturn:
            config.autoDownloadMissingModels = false
            do {
                try config.save(Self.configPath)
                appendLog("[models] 已选择自行下载指定模型（auto_download_missing_models=false），"
                    + L("跳过自动下载"))
            } catch {
                appendLog("[models] 配置保存失败：\(error.localizedDescription)")
            }
        default:
            // 稍后再说：本次启动不再提示，状态栏保留手动下载入口。
            break
        }
    }

    /// 开始补齐缺失的默认模型：REST API 列文件 → URLSession Range 续传。
    func startModelDownload() {
        guard !isDownloadingModels else { return }
        checkDefaultModels()
        guard !missingDefaultModels.isEmpty else { return }
        isDownloadingModels = true
        modelDownloadProgress = 0
        modelDownloadStatusText = L("正在获取模型文件列表…")
        let missing = missingDefaultModels
        let task = Task { [weak self] in
            do {
                try await self?.runModelDownload(missing: missing)
            } catch is CancellationError {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isDownloadingModels = false
                    self.statusText = L("模型下载已停止")
                    self.modelDownloadStatusText = L("模型下载已停止（已下载部分保留，可续传）")
                    self.appendLog("[models] 模型下载已停止")
                }
            } catch {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isDownloadingModels = false
                    self.statusText = L("模型下载失败")
                    self.modelDownloadStatusText = L("模型下载失败：\(error.localizedDescription)")
                    self.appendLog("[models] 模型下载失败：\(error.localizedDescription)")
                    self.showInfoAlert(title: L("模型下载失败"),
                                       message: error.localizedDescription
                                       + L("\n\n已下载的部分会保留，可再次点击下载从断点继续。"))
                }
            }
        }
        modelDownloadTask = task
        maintenanceTasks.register(MaintenanceKey.modelDownload, task)
    }

    func cancelModelDownload() {
        modelDownloadTask?.cancel()
        hfDownloader.cancelCurrent()
    }

    @MainActor
    private func runModelDownload(missing: [RequiredModel]) async throws {
        // 先列全部缺失模型的文件清单，统计总字节，得到聚合进度基数。
        var plan: [(model: RequiredModel, files: [HFModelDownloader.FileEntry])] = []
        var totalBytes: Int64 = 0
        for model in missing {
            try Task.checkCancellation()
            let listed = try await hfDownloader.listNeededFiles(repo: model.repo)
            let files = RequiredModelCatalog.scopedFiles(for: model, in: listed)
            let pending = files.filter { file in
                HFModelDownloader.fileSize(at: model.directory
                    .appendingPathComponent(file.path)) != file.size
            }
            plan.append((model, pending))
            totalBytes += pending.reduce(0) { $0 + $1.size }
        }
        guard totalBytes > 0 else {
            checkDefaultModels()
            // 清单里没有任何待下载文件却仍判缺失：远端仓库本身缺少运行必需
            // 的文件（通常是没有 tokenizer.json），必须报错，不能提示已就绪。
            if let still = missingDefaultModels.first {
                throw HFModelDownloader.HFError.badResponse(
                    L("\(still.repo) 缺少运行必需的文件（权重或 tokenizer.json），")
                        + L("镜像仓库可能不完整，请在配置窗口指定其它已就绪的模型"))
            }
            isDownloadingModels = false
            statusText = L("默认模型已就绪")
            return
        }

        var completedBytes: Int64 = 0
        for entry in plan {
            for file in entry.files {
                try Task.checkCancellation()
                let base = completedBytes
                let filePath = file.path
                appendLog("[models] 下载 \(entry.model.repo)/\(filePath)")
                try await hfDownloader.download(
                    repo: entry.model.repo, file: file, into: entry.model.directory
                ) { [weak self] received, total in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        let done = Double(base + received)
                        self.modelDownloadProgress = min(1, done / Double(totalBytes))
                        self.modelDownloadStatusText = String(
                            format: "%@ · %@ %.0f%%",
                            entry.model.repo, filePath,
                            min(1, done / Double(totalBytes)) * 100)
                    }
                }
                completedBytes += file.size
                modelDownloadProgress = Double(completedBytes) / Double(totalBytes)
            }
            // 逐模型校验：只有权重下完、tokenizer 还没下（或远端缺文件）时
            // 不能宣布就绪，否则启动加载会报「缺少 tokenizer」且不再触发补全。
            guard RequiredModelCatalog.isComplete(entry.model) else {
                throw HFModelDownloader.HFError.badResponse(
                    L("\(entry.model.repo) 下载完成后仍缺少权重或 tokenizer.json，")
                        + L("请再次点击下载（支持断点续传）或手动指定可用模型"))
            }
            appendLog("[models] 已就绪：\(entry.model.repo)")
        }

        checkDefaultModels()
        if let still = missingDefaultModels.first {
            isDownloadingModels = false
            statusText = L("模型下载未完成")
            modelDownloadStatusText = L("\(still.repo) 仍未就绪")
            throw HFModelDownloader.HFError.badResponse(
                L("\(still.repo) 仍未就绪（缺少权重或 tokenizer.json），请在配置窗口检查模型目录"))
        }
        isDownloadingModels = false
        statusText = L("默认模型已就绪")
        modelDownloadStatusText = ""
        appendLog("[models] 默认模型下载完成")
        showInfoAlert(title: L("模型下载完成"),
                      message: L("默认模型已就绪，软件可以正常使用了。"))
    }

    /// 默认模型未就绪时的统一拦截提示（区分自动下载与自行指定两种模式）。
    private func blockForMissingModels(_ operation: String) -> Bool {
        guard !missingDefaultModels.isEmpty else { return false }
        let models = missingDefaultModels.map(\.repo).joined(separator: "、")
        // 开启自动下载时，用户真正发起操作即触发补全，不再只给一个静态提示。
        if config.autoDownloadMissingModels, !isDownloadingModels {
            startModelDownload()
            showInfoAlert(
                title: L("默认模型未就绪，已开始自动下载"),
                message: L("\(operation)需要以下模型就绪：\(models)。\n")
                    + L("正在从 hf-mirror.com 自动补全（支持断点续传），完成后即可继续操作。"))
            return true
        }
        let hint = config.autoDownloadMissingModels
            ? L("正在自动下载补全，请稍候；也可在配置窗口指定已就绪的模型。")
            : L("你已选择自行下载指定模型：请自行获取后，在配置窗口为各阶段指定")
                + L("已就绪的模型并应用，配置就绪后自动解除限制。")
        showInfoAlert(
            title: L("默认模型未就绪"),
            message: L("\(operation)需要以下模型就绪：\(models)。\n\(hint)"))
        return true
    }

    // MARK: Agent 生命周期

    /// 丢弃当前流式缓冲。配置切换/清空对话后，旧任务迟到的 flush 不应写进新气泡。
    private func clearStreamingState() {
        contentBuffer = ""
        reasoningBuffer = ""
        streamingID = nil
        flushScheduled = false
        didFirstFlush = false
        didReclassifyStrayThink = false
        streamingSawAngleBracket = false
        summaryFilter.reset()
    }

    private func buildAgent() {
        // 每次构建 Agent（启动 / 应用配置）都以当前 workspace 的可编辑文件为准：
        // 首启写出内置提示词；切换工作区时自动改用新目录下的文件。
        let promptFile = SystemPromptFile.resolve(workspace: config.workspace)
        baseSystemPrompt = promptFile.text
        switch promptFile.status {
        case .created:
            appendLog("[prompt] 首次启动已生成可编辑 system prompt："
                + L("\(promptFile.path)（编辑后重启生效）"))
        case .loaded:
            appendLog("[prompt] 已加载自定义 system prompt：\(promptFile.path)"
                + L("（\(promptFile.text.count) 字符）"))
        case .fallback:
            appendLog("[prompt] \(promptFile.note)；文件：\(promptFile.path)")
        }
        // 新 Agent 的模型服务尚未预加载；成功 preload 后再置为已加载。
        mainModelLoaded = false
        auxModelLoaded = false
        LocalModelFactory.shared.setCacheLimitMB(config.mlxCacheLimitMB)
        LocalModelFactory.shared.setMemoryLimitMB(config.mlxMemoryLimitMB)
        if config.effectiveMainContextTokens < config.maxContextTokens {
            appendLog("[memory] 主模型上下文按 KV 上限收紧到 "
                + "\(config.effectiveMainContextTokens) tokens")
        }
        if config.effectiveAuxContextTokens < config.auxMaxContextTokens {
            appendLog("[memory] 辅助模型上下文按 KV 上限收紧到 "
                + "\(config.effectiveAuxContextTokens) tokens")
        }
        let llm = LocalModelFactory.shared.makeLLM(config: config)
        let callbacks = UICallbacks(model: self, cancel: cancelFlag,
                                    unattended: unattendedFlag,
                                    generation: runGenerationFlag)
        // RSI 组件树挂载：产品 Agent 必须与探针 Agent 看到同一套 always-on 组件，
        // 否则合并进 components/current 的改进只对探针生效、对用户会话无影响。
        // `baseSystemPrompt` 属性保持原始（未挂载）版本：协调器把原始串交给
        // RealLoopRunner，由它按周期指定的 harnessVersion 自行挂载，避免重复挂载。
        let mount = ProductHarnessMount.systemPrompt(
            base: baseSystemPrompt, rsiEnabled: config.rsiEnabled,
            components: HarnessComponents())
        if let version = mount.mountedVersion {
            appendLog("[rsi] 产品 Agent 已挂载 harness v\(version)（当前组件树）")
        } else if config.rsiEnabled {
            appendLog("[rsi] 已启用但 components/current 不可读，产品 Agent 未挂载组件树")
        }
        let newAgent = Agent(llm: llm, config: config, callbacks: callbacks,
                             baseSystemPrompt: mount.systemPrompt,
                             harnessVersion: mount.mountedVersion)
        // 主模型失败降级：按开关预生成备用配置（真正构造模型延迟到首次失败，
        // 避免启动时同时加载两份本地模型）。
        if config.llmFallbackEnabled,
           let fallbackConfig = Self.fallbackConfig(for: config) {
            newAgent.fallbackLLMProvider = {
                LocalModelFactory.shared.makeLLM(config: fallbackConfig)
            }
            appendLog("[llm] 已启用主模型失败降级（备用：\(fallbackConfig.llmProvider)）")
        }
        // 未启用时保持 auxLLM 为 nil：RAG 精简会直接跳过，后台任务回退主模型，
        // 也不会被同步前后的恢复逻辑误加载。
        newAgent.auxLLM = config.auxEnabled
            ? LocalModelFactory.shared.makeAuxLLM(config: config)
            : nil
        // 后台回填排空 / ANN 构建完成后回调刷新 UI 完备状态（这些流程不经过
        // 同步结束等 AppModel 事件点）。回主线程刷新，且只刷新仍存活的当前 agent。
        newAgent.ragEngine.onBackgroundStatusChanged = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.agent === newAgent else { return }
                self.refreshRAGStatus()
            }
        }
        // 决策模型运行时自下载进度（在任何 scorer 构造前设置）。
        newAgent.ragEngine.decisionModelDownloadHandler = { [weak self] text in
            DispatchQueue.main.async {
                self?.statusText = text
                self?.appendLog("[decision] \(text)")
            }
        }
        // 技能静态检索模型（blink/shimmer）按需自下载：skill tool 用到时
        // 补齐缺失权重并同步刷新状态栏与 missingDefaultModels。
        newAgent.skillStaticRetriever?.downloadStatusHandler = { [weak self] text in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.statusText = text
                self.checkDefaultModels()
            }
        }
        // 知识图谱抽取/关键词提取复用辅助模型实例。
        newAgent.ragEngine.auxLLM = newAgent.auxLLM
        // 辅助模型不可用时，知识图谱抽取回退到主模型（isolated，动态读取当前实例）。
        newAgent.ragEngine.fallbackLLMProvider = { [weak newAgent] in newAgent?.llm }
        newAgent.ragEngine.onMainModelFallback = { [weak self] in
            Task { @MainActor [weak self] in
                self?.showKnowledgeGraphMainFallbackNotice()
            }
        }
        kgMainFallbackAlertShown = false
        agent = newAgent
        bindScheduler()
        syncRSICoordinator()
        syncDreamingCoordinator()
        refreshRAGStatus()
        refreshKnowledgeGraphStatus()
        scheduleReferenceIndexScan()
        Task { [weak newAgent] in
            await newAgent?.connectMCP()
        }
    }

    /// 周期性扫描 `<workspace>/rag_data` 下新出现的文件夹。完整索引分区会被
    /// 导入为「附加参考索引」：只进联合检索，不写入配置、不参与同步/回填，
    /// 也不要求其目录名与本机源目录路径哈希一致（拷机迁移场景）。
    private func scheduleReferenceIndexScan() {
        guard let agent else { return }
        let generation = configGeneration
        let cfg = config
        let workspace = cfg.workspace
        let colbertMode = cfg.colbertReaderEnabled
        // 只排除应用自己正在用的分区；参考分区本身要留在扫描结果里，
        // 否则下一次轮询会误判为「已移除」而反复重建引擎。
        let excluded = Set([agent.ragEngine.ragDir]
            + agent.zoneEngines.values.map(\.ragDir))
        let registry = agent.referenceRegistry
        let task = Task.detached(priority: .utility) { [weak self] in
            var firstPass = true
            while !Task.isCancelled {
                if !firstPass {
                    // 大库同步/对话期间不做目录 IO，空闲后再看变化。
                    let allowed = await MainActor.run { [weak self] in
                        self?.canStartIdleWork ?? false
                    }
                    if !allowed {
                        try? await Task.sleep(nanoseconds: 5_000_000_000)
                        continue
                    }
                }
                firstPass = false
                let descriptors = ReferenceIndexDiscovery
                    .scan(workspace: workspace, excluding: excluded)
                    .filter { $0.isColbert == colbertMode }
                let wanted = Set(descriptors.map(\.ragDir))
                if wanted != registry.ragDirs() {
                    let embedding = LocalModelFactory.shared.makeEmbedding(config: cfg)
                    let reranker = LocalModelFactory.shared.makeReranker(config: cfg)
                    let entries = descriptors.map { descriptor in
                        ReferenceIndexRegistry.Entry(
                            zone: KnowledgeZone(id: descriptor.id, name: descriptor.name,
                                                source: descriptor.ragDir,
                                                enabled: true, isDefault: false),
                            engine: RAGEngine(config: cfg, knowledgeBase: descriptor.ragDir,
                                              embedding: embedding, reranker: reranker,
                                              ragDirOverride: descriptor.ragDir))
                    }
                    registry.replace(with: entries)
                    AgentLog.info("[reference-index] 已导入 \(entries.count) 个附加参考索引："
                        + descriptors.map(\.name).joined(separator: "、"))
                    await MainActor.run { [weak self] in
                        guard let self, self.configGeneration == generation else { return }
                        self.refreshRAGStatus()
                    }
                }
                try? await Task.sleep(nanoseconds: 15_000_000_000)
            }
        }
        maintenanceTasks.register("reference-index-scan", task)
    }

    /// 备用提供方配置：local ↔ api 互换；api 未配置凭据时返回 nil（不启用降级）。
    private static func fallbackConfig(for config: AgentConfig) -> AgentConfig? {
        var cfg = config
        if config.llmProvider.lowercased() == "api" {
            cfg.llmProvider = "local"
        } else {
            let base = config.baseURL.trimmingCharacters(in: .whitespaces)
            let key = config.apiKey.trimmingCharacters(in: .whitespaces)
            guard !base.isEmpty, !key.isEmpty else { return nil }
            cfg.llmProvider = "api"
        }
        cfg.llmFallbackEnabled = false
        return cfg
    }

    /// 按当前配置启用/停用 RSI 空闲自改进，并把当前 agent.llm 交给协调器。
    /// buildAgent / swapModel / 同步恢复模型后都要调用，避免协调器持有已降级/
    /// 已卸载的旧实例。周期在跑时协调器内部会先 stopAndWait 再换引用。
    private func syncRSICoordinator() {
        guard let agent else {
            rsiCoordinator?.stop()
            rsiCoordinator = nil
            return
        }
        guard config.rsiEnabled else {
            rsiCoordinator?.stop()
            rsiCoordinator = nil
            return
        }
        let coordinator: RSIAppCoordinator
        if let rsiCoordinator {
            coordinator = rsiCoordinator
        } else {
            coordinator = RSIAppCoordinator(
                llm: agent.llm, config: config, baseSystemPrompt: baseSystemPrompt,
                isBusy: { [weak self] in !(self?.isRSIIdle ?? false) },
                mainModelReady: { [weak self] in self?.mainModelLoaded ?? false },
                log: { [weak self] line in
                    Task { @MainActor [weak self] in self?.appendLog(line) }
                })
            rsiCoordinator = coordinator
        }
        let generation = configGeneration
        Task { @MainActor [weak self] in
            guard let self, self.rsiCoordinator === coordinator,
                  self.configGeneration == generation,
                  let currentAgent = self.agent else { return }
            await coordinator.sync(config: self.config,
                                   baseSystemPrompt: self.baseSystemPrompt,
                                   llm: currentAgent.llm)
        }
    }

    /// 配置切换/退出前取消所有分区引擎（含默认分区）的 ingest 与回填。
    /// 单独抽成方法，避免在跨 actor 闭包里直接遍历非 Sendable 引擎触发编译诊断。
    private func cancelAllZoneEngines() {
        guard let agent else { return }
        for engine in agent.zoneEngines.values {
            engine.cancel()
            engine.requestStopBackfill()
        }
        for entry in agent.referenceRegistry.snapshot() {
            entry.engine.cancel()
            entry.engine.requestStopBackfill()
        }
    }

    /// 应用完整配置（知识库、Agent、模型等）。重建 Agent 会关闭旧模型实例；
    /// 这里记住此前的加载状态，应用配置后自动恢复。
    /// `afterApply` 用于「先应用知识库配置、再同步」这类链式操作。
    func applyConfig(_ newConfig: AgentConfig,
                     afterApply: (@MainActor () -> Void)? = nil) {
        // 先停掉在途对话，再关闭 Agent，避免旧 Task 继续使用已释放/已换配置的模型。
        let wasMainLoaded = mainModelLoaded
        let auxWasLoaded = auxModelLoaded
        // 新配置关闭辅助模型时，即使旧模型已加载也不恢复，避免误启动。
        let wasAuxLoaded = auxWasLoaded && newConfig.auxEnabled
        let oldTask = runTask
        runGeneration += 1
        configGeneration += 1
        let generation = configGeneration
        isModelLoading = false
        cancelFlag.set(true)
        oldTask?.cancel()
        Task { [weak self] in
            // 统一取消/等待所有维护任务：旧 Agent 的引擎可能在同步/索引/回填中，
            // 不先收口就 close 会让 detached Task 操作已释放实例。等待有 2s 上限。
            await self?.maintenanceTasks.cancelAndWait()
            // 摘要会话可能正占用辅助模型与向量库；先等它收尾，再关闭旧 Agent。
            await self?.stopSummaryIdleSession(timeout: 2)
            _ = await oldTask?.value
            await MainActor.run {
                guard let self else { return }
                // 连续修改配置时只应用最后一次，避免旧任务晚到把新 agent 覆盖掉。
                guard self.configGeneration == generation else { return }
                self.cancelIdleUnload()
                self.clearStreamingState()
                // 旧 Agent 的在途运行已被取消；立即退出无人值守模式，
                // 避免用户紧接着发消息时确认弹窗被自动放行。
                self.unattendedFlag.set(false)
                self.isWarmingUp = false
                self.config = newConfig
                do {
                    try self.config.save(Self.configPath)
                } catch {
                    self.appendLog("配置保存失败: \(error.localizedDescription)")
                }
                // 配置可能指向了用户自行准备好的模型：重检缺失清单并解除/
                // 维持使用限制；仍缺且允许自动下载时允许再次弹出选择提示。
                self.checkDefaultModels()
                self.downloadPromptShown = false
                // 取消旧知识库同步，避免旧 agent 的 ingest 在 close 时占着锁，
                // 导致连接迟迟不释放（close 会在同步结束后补关）。
                self.agent?.ragEngine.cancel()
                // 多分区各自有独立 cancel 标志与回填队列，必须逐个取消；
                // 只停 zoneSyncTask 无法中断已经进入 ingest 的分区 engine。
                self.zoneSyncTask?.cancel()
                self.zoneSyncTask = nil
                self.cancelAllZoneEngines()
                // 检索阅读模式下若正在下载/加载 ColBERT 模型（几百 MB），配置切换会
                // 重建 Agent；不取消旧 service 的下载任务，它会因 loadTask 引用环继续
                // 写同一个 .part 文件，与重建后的新 service 争用导致下载反复失败。
                self.agent?.ragEngine.cancelColbertLoading()
                // ColBERT ANN 构建是独立的 detached task：配置切换必须显式停掉并复位，
                // 否则旧任务对已关闭引擎继续跑，按钮永久停在「索引构建中…」。
                self.colbertANNCancelFlag.set(true)
                self.colbertANNBuildTask?.cancel()
                self.colbertANNBuildTask = nil
                self.isBuildingColbertANN = false
                if !newConfig.colbertReaderEnabled { self.colbertIndexSummary = "" }
                self.syncGeneration += 1
                self.syncTask?.cancel()
                self.syncTask = nil
                self.isStoppingSync = false
                // 旧 Agent 即将关闭：先停 MCP 服务（共享同一引擎），不改动开关。
                self.stopRAGMCPService(persistDisabled: false)
                self.agent?.close()
                LocalModelFactory.shared.clearCaches()
                self.buildAgent()
                // 新引擎就绪后按新配置恢复服务（监听范围/端口可能已变化）。
                if newConfig.ragMCPEnabled {
                    self.startRAGMCPService()
                }
                if auxWasLoaded && !newConfig.auxEnabled {
                    self.appendLog("[model] 辅助模型已关闭，不再加载")
                }
                self.plan = nil
                self.isRunning = false
                self.isSyncing = false
                self.zoneSyncStatusText = ""
                self.zoneSyncEngineID = nil
                self.pendingToolIndices.removeAll()
                self.toolEvents.removeAll()
                self.cancelFlag.set(false)
                self.colbertANNCancelFlag.set(false)
                self.appendLog("配置已应用："
                    + (self.config.llmProvider == "local"
                       ? self.config.localLLMModel : self.config.model))
                self.appendLog("知识库目录：\(self.config.resolvedKnowledgeBase)"
                    + (self.config.knowledgeBase.isEmpty ? L("（跟随工作目录）") : ""))
                if let afterApply {
                    // 同步会先卸载模型、结束后再恢复；这里不要同时预加载，
                    // 否则同步期间模型又常驻内存，抵消资源释放。
                    self.pendingSyncRestore = (wasMainLoaded, wasAuxLoaded)
                    afterApply()
                } else {
                    Task { await self.preloadRAGModels() }
                    if wasMainLoaded || wasAuxLoaded {
                        Task {
                            await self.preloadModels(main: wasMainLoaded,
                                                     aux: wasAuxLoaded)
                        }
                    }
                }
                // 配置应用会先取消空闲计时；若本次不触发预加载/同步，也必须
                // 重新计时，否则闲时摘要要等到下一次前台活动才会恢复。
                self.scheduleIdleUnload()
            }
        }
    }

    // MARK: 单模型重载

    private enum ModelSlot { case main, aux }

    /// 只重载主模型，保留已加载的辅助模型与当前会话。
    func reloadMainModel(config newConfig: AgentConfig) {
        reloadModel(.main, config: newConfig)
    }

    /// 只重载辅助模型，保留已加载的主模型与当前会话。
    func reloadAuxModel(config newConfig: AgentConfig) {
        reloadModel(.aux, config: newConfig)
    }

    /// 「加载主/辅助模型」的统一入口：面板除了本槽位模型参数之外还改了别的
    /// （切片大小、语义切片、知识库目录、embedding / reranker 后端、OCR……）时，
    /// 不能只替换 LLM —— Agent 与 RAGEngine 都持有配置快照，必须整体重建，
    /// 否则会出现「面板设了长切片、运行时仍按短切片处理」这类不同步。
    private func reloadModel(_ slot: ModelSlot, config newConfig: AgentConfig) {
        guard !isSyncing, !isDeduplicating, !isBuildingANN else {
            isModelLoading = false
            appendLog("[model] 知识同步/索引构建进行中，暂不加载模型")
            return
        }
        let allowed = slot == .main
            ? AgentConfig.mainLLMOnlyKeys : AgentConfig.auxLLMOnlyKeys
        let drifted = newConfig.agentRebuildKeys(comparedTo: config, allowing: allowed)
        guard !drifted.isEmpty else {
            swapModel(slot, config: newConfig)
            return
        }
        let slotLabel = slot == .main ? L("主模型") : L("辅助模型")
        let sample = drifted.prefix(6).joined(separator: "、")
        appendLog("[model] 检测到 \(drifted.count) 项配置变化（\(sample)"
            + (drifted.count > 6 ? L(" 等") : "") + L("），重建 Agent 后加载\(slotLabel)"))
        let wasMain = mainModelLoaded
        let wasAux = auxModelLoaded
        applyConfig(newConfig) { [weak self] in
            guard let self else { return }
            // 这里不在同步流程内，清掉 applyConfig 留下的恢复标记，直接加载目标槽位。
            self.pendingSyncRestore = nil
            let main = wasMain || slot == .main
            let aux = (wasAux || slot == .aux) && newConfig.auxEnabled
            guard main || aux else { return }
            Task { await self.preloadModels(main: main, aux: aux) }
        }
    }

    /// 重建 Agent 会同时关闭主/辅模型；这里只替换目标槽位，另一个模型保持常驻。
    private func swapModel(_ slot: ModelSlot, config newConfig: AgentConfig) {
        guard !isSyncing, !isDeduplicating, !isBuildingANN else {
            isModelLoading = false
            appendLog("[model] 知识同步/索引构建进行中，暂不加载模型")
            return
        }
        let oldTask = runTask
        runGeneration += 1
        configGeneration += 1
        let generation = configGeneration
        cancelFlag.set(true)
        oldTask?.cancel()
        // 必须在 isRunning=false 之前清掉无人值守：这里会让排队消息立刻开跑，
        // 否则用户消息可能继承定时任务的自动放行状态。
        unattendedFlag.set(false)
        agent?.tools.setUnattended(false)
        cancelIdleUnload()
        isRunning = false
        isModelLoading = true
        statusText = L("模型加载中…")

        Task { [weak self] in
            // 替换模型前先让闲时摘要释放对辅助模型的占用。
            await self?.stopSummaryIdleSession(timeout: 2)
            _ = await oldTask?.value
            guard let self, self.configGeneration == generation else { return }
            guard let agent = self.agent else {
                self.isModelLoading = false
                return
            }

            self.clearStreamingState()
            self.isWarmingUp = false
            self.config = newConfig
            do {
                try self.config.save(Self.configPath)
            } catch {
                self.appendLog("配置保存失败: \(error.localizedDescription)")
            }
            // 槽位切换同样可能指向用户自行准备好的模型：重检缺失清单。
            self.checkDefaultModels()
            self.downloadPromptShown = false
            // 温度等请求参数由 KernelLoop 读取 agent.config，必须同步。
            agent.config = newConfig
            self.pendingToolIndices.removeAll()
            self.cancelFlag.set(false)

            switch slot {
            case .main:
                // 先释放旧主模型，再按新参数创建；辅助模型不受影响。
                agent.switchLLM(UnloadedLLMService())
                // 卸载完成即同步 RSI：协调器会先停掉在途周期再换引用，
                // 不能在加载新模型的几秒里继续用已关闭的旧实例跑探针。
                self.syncRSICoordinator()
                self.syncDreamingCoordinator()
                LocalModelFactory.shared.unloadLLMCaches()
                let service = LocalModelFactory.shared.makeLLM(config: newConfig)
                do {
                    if let preloadable = service as? PreloadableLLMService {
                        try await preloadable.preload()
                    }
                    guard self.configGeneration == generation else { return }
                    agent.switchLLM(service)
                    self.syncRSICoordinator()
                    self.syncDreamingCoordinator()
                    self.mainModelLoaded = true
                    let label = newConfig.localLLMModel.isEmpty
                        ? L("默认主模型") : newConfig.localLLMModel
                    self.appendLog("[model] 主模型已加载：\(label)")
                    self.statusText = L("模型加载成功")
                    guard self.configGeneration == generation else { return }
                    if let warmable = service as? WarmupLLMService {
                        await self.warmupMainModel(warmable, generation: generation)
                    } else if !self.isRunning {
                        self.statusText = L("就绪")
                    }
                } catch {
                    self.mainModelLoaded = false
                    self.appendLog("[model] 主模型加载失败：\(error.localizedDescription)")
                    if !self.isRunning { self.statusText = L("模型加载失败") }
                }

            case .aux:
                // 配置关闭辅助模型时，卸载旧实例并直接返回，绝不创建新实例。
                guard newConfig.auxEnabled else {
                    agent.unloadAuxLLM()
                    LocalModelFactory.shared.unloadLLMCaches()
                    self.auxModelLoaded = false
                    self.appendLog("[model] 辅助模型未启用，跳过加载")
                    self.statusText = L("辅助模型未启用")
                    break
                }
                // 先释放旧辅助模型，再按新参数创建；主模型不受影响。
                agent.unloadAuxLLM()
                LocalModelFactory.shared.unloadLLMCaches()
                let service = LocalModelFactory.shared.makeAuxLLM(config: newConfig)
                do {
                    if let preloadable = service as? PreloadableLLMService {
                        try await preloadable.preload()
                    }
                    guard self.configGeneration == generation else { return }
                    agent.auxLLM = service
                    self.auxModelLoaded = true
                    let label = newConfig.auxLocalLLMModel.isEmpty
                        ? L("默认辅助模型") : newConfig.auxLocalLLMModel
                    self.appendLog("[model] 辅助模型已加载：\(label)")
                    self.statusText = L("模型加载成功")
                    if !self.isRunning { self.statusText = L("就绪") }
                } catch {
                    self.auxModelLoaded = false
                    self.appendLog("[model] 辅助模型加载失败：\(error.localizedDescription)")
                    if !self.isRunning { self.statusText = L("模型加载失败") }
                }
            }

            if self.configGeneration == generation {
                // 主槽位已在卸载/装载两个边界同步；这里覆盖辅助槽位与配置变化。
                self.syncRSICoordinator()
                self.syncDreamingCoordinator()
                self.isModelLoading = false
                // 单槽位重载前已取消空闲计时；重载结束后恢复闲时摘要调度。
                if !self.isRunning { self.scheduleIdleUnload() }
            }
        }
    }

    // MARK: 模型加载 / 卸载

    /// 主动把主/辅模型权重加载到内存。API 模式的主模型不需要预加载。
    func preloadModels(main: Bool, aux: Bool) async {
        // 未启用时忽略所有 aux 预加载请求，避免同步恢复/旧调用误启动。
        let shouldLoadAux = aux && config.auxEnabled
        guard main || shouldLoadAux else { return }
        let generation = configGeneration
        isModelLoading = true
        statusText = L("模型加载中…")
        var hadError = false
        var loadedAny = false
        var warmable: WarmupLLMService?
        defer {
            // 配置已切换时，旧预加载无权清掉新一次加载的状态。
            if configGeneration == generation {
                isModelLoading = false
                isWarmingUp = false
            }
        }

        if main, config.llmProvider.lowercased() == "local",
           let service = agent?.llm as? PreloadableLLMService {
            do {
                try await service.preload()
                guard configGeneration == generation else { return }
                mainModelLoaded = true
                loadedAny = true
                warmable = service as? WarmupLLMService
                let label = config.localLLMModel.isEmpty
                    ? L("默认主模型") : config.localLLMModel
                appendLog("[model] 主模型已加载：\(label)")
            } catch {
                guard configGeneration == generation else { return }
                hadError = true
                mainModelLoaded = false
                appendLog("[model] 主模型加载失败：\(error.localizedDescription)")
            }
        }

        if shouldLoadAux, let service = agent?.auxLLM as? PreloadableLLMService {
            do {
                try await service.preload()
                guard configGeneration == generation else { return }
                auxModelLoaded = true
                loadedAny = true
                let label = config.auxLocalLLMModel.isEmpty
                    ? L("默认辅助模型") : config.auxLocalLLMModel
                appendLog("[model] 辅助模型已加载：\(label)")
            } catch {
                guard configGeneration == generation else { return }
                hadError = true
                auxModelLoaded = false
                appendLog("[model] 辅助模型加载失败：\(error.localizedDescription)")
            }
        }

        guard configGeneration == generation else { return }
        if loadedAny {
            statusText = L("模型加载成功")
        }
        guard configGeneration == generation else { return }
        // 辅助模型失败不应阻止主模型预热。
        if let warmable {
            await warmupMainModel(warmable, generation: generation)
        } else if !isRunning {
            statusText = hadError ? L("模型加载失败") : L("就绪")
        }
        if !isRunning { scheduleIdleUnload() }
    }

    /// 启动/配置应用后把本地 Embedding / Reranker 权重拉起来并常驻。
    ///
    /// 首次检索现场加载 ONNX session 实测 10~15s；失败只记录日志，不阻塞启动，
    /// 下次检索仍会按需加载并重试。
    func preloadRAGModels(waitForMainPreload: Task<Void, Never>? = nil) async {
        guard let agent else { return }
        let generation = configGeneration
        // 检索阅读模式模型下载状态上抛到状态栏（几百 MB 下载不再「静默」）。
        agent.ragEngine.colbertDownloadStatusHandler = { [weak self] text in
            DispatchQueue.main.async {
                self?.statusText = text
                self?.appendLog("[colbert] \(text)")
            }
        }
        // 决策模型运行时自下载状态同样上抛状态栏（缺 readout 时按需补齐）。
        agent.ragEngine.decisionModelDownloadHandler = { [weak self] text in
            DispatchQueue.main.async {
                self?.statusText = text
                self?.appendLog("[decision] \(text)")
            }
        }
        // handler 注入不占 GPU，先做；真正抢 GPU 的权重加载与回填等主预热结束。
        // 等待期间若配置被切换，generation 校验会让本次预加载整体作废。
        if let waitForMainPreload { await waitForMainPreload.value }
        guard configGeneration == generation else { return }
        let outcome = await agent.ragEngine.preloadAuxiliaryModels()
        guard configGeneration == generation else { return }
        if !outcome.loaded.isEmpty {
            appendLog("[model] 已预加载并常驻：\(outcome.loaded.joined(separator: "、"))")
        }
        for failure in outcome.failures {
            appendLog("[model] 预加载失败：\(failure)")
        }
        // 启动续做：若上次同步中断留下「正文已入库、向量未回填」的切片，
        // 预加载完成后启动后台回填补齐；无待回填项时循环会自行退出。
        kickAllRAGBackfills()
    }

    /// 用稳定的 system prompt + 工具清单预热主模型 KV cache，并更新状态栏。
    private func warmupMainModel(_ service: WarmupLLMService,
                                 generation: Int? = nil) async {
        guard let agent else { return }
        if let generation, configGeneration != generation { return }
        isWarmingUp = true
        defer {
            if generation == nil || configGeneration == generation {
                isWarmingUp = false
            }
            service.setWarmupProgressHandler(nil)
        }
        // 把后端预热 stage 上抛到状态栏：静态「预热中…」换成可读阶段，
        // 让 40~55s 的窗口不再像卡死。
        service.setWarmupProgressHandler { [weak self] text in
            DispatchQueue.main.async {
                guard let self, self.isWarmingUp else { return }
                self.statusText = text
            }
        }
        statusText = L("模型预热中…")
        // MCP 工具清单会进入 system 前缀，预热前先等连接完成。
        await agent.connectMCP()
        guard generation == nil || configGeneration == generation else { return }
        do {
            try await service.warmup(systemPrompt: agent.systemPrompt(),
                                     tools: agent.dispatcher.schemas())
            guard generation == nil || configGeneration == generation else { return }
            appendLog("[model] 主模型预热结束")
            // 决策模型（0.8B）冷加载 + 首次前向要十几秒，空闲时先预热，
            // 避免首个判定撞上 10s 超时（门一旦失败会整场静默放行）。
            if config.kernelDecisionGateEnabled,
               let scorer = try? agent.ragEngine.sharedDecisionScorer(),
               scorer.isModelAvailable {
                Task { await scorer.warmup() }
            }
            // 预热期间已排队的用户请求此时开始生成，状态切回「思考中…」；
            // 否则直接就绪。旧实现固定睡 1.2s 只为让中间状态可见。
            statusText = isRunning ? L("思考中…") : L("就绪")
        } catch {
            guard generation == nil || configGeneration == generation else { return }
            appendLog("[model] 主模型预热失败：\(error.localizedDescription)")
            if !isRunning { statusText = L("预热失败") }
        }
    }

    /// 卸载主模型，保留会话与 RAG；再次对话前需要在配置窗口重新加载。
    func unloadMainModel() {
        // 生成/加载/预热/维护期间切换 LLM 会让在途请求使用已关闭的模型。
        guard !isRunning, !isModelLoading, !isWarmingUp, !isDeduplicating,
              !isSyncing, !isBuildingANN else { return }
        // 取消待触发的空闲计时，避免刚卸载完又被后台摘要重新拉起模型。
        cancelIdleUnload()
        agent?.switchLLM(UnloadedLLMService())
        LocalModelFactory.shared.unloadLLMCaches()
        mainModelLoaded = false
        appendLog("[model] 主模型已卸载")
        statusText = L("主模型未加载")
        scheduleIdleUnload()
    }

    /// 卸载辅助模型；主模型不受影响。
    func unloadAuxModel() {
        guard !isRunning, !isModelLoading, !isWarmingUp, !isDeduplicating,
              !isSyncing, !isBuildingANN else { return }
        // 取消待触发的空闲计时，并等当前摘要会话（可能正借用辅助模型）
        // 彻底结束后再 close，避免与在途生成并发释放同一份权重。
        cancelIdleUnload()
        Task { [weak self] in
            guard let self else { return }
            await self.stopSummaryIdleSession()
            // 等待期间用户可能已经开始对话/同步/维护；此时不能再卸载。
            guard !self.isRunning, !self.isModelLoading, !self.isWarmingUp,
                  !self.isDeduplicating, !self.isSyncing,
                  !self.isBuildingANN else {
                self.appendLog("[model] 前台任务已开始，暂不卸载辅助模型")
                self.scheduleIdleUnload()
                return
            }
            self.agent?.unloadAuxLLM()
            LocalModelFactory.shared.unloadLLMCaches()
            self.auxModelLoaded = false
            self.appendLog("[model] 辅助模型已卸载")
            self.scheduleIdleUnload()
        }
    }

    func resetConversation() {
        cancelIdleUnload()
        let oldTask = runTask
        runGeneration += 1
        cancelFlag.set(true)
        agent?.ragEngine.cancel()
        oldTask?.cancel()
        Task { [weak self] in
            _ = await oldTask?.value
            await MainActor.run {
                guard let self else { return }
                self.chatItems.removeAll()
                self.citationViewer = nil
                self.reasoning = ""
                self.toolEvents.removeAll()
                self.pendingToolIndices.removeAll()
                self.plan = nil
                self.clearStreamingState()
                // 保留冻结的 system+tools 前缀：清空后下一轮直接命中预热 KV 快照
                // （MLX prefix-reuse / GGUF 主对话前缀恢复），只 prefill 新问句，
                // 不必重跑 7~8k token 的整段 prefill。
                self.agent?.reset(keepSystemPrefix: true)
                self.cancelFlag.set(false)
                // 清空对话后不应残留无人值守状态。
                self.unattendedFlag.set(false)
                self.agent?.tools.setUnattended(false)
                self.isRunning = false
                self.totalTokens = 0
                self.tokenSpeed = 0
                self.statusText = L("就绪")
                self.refreshRAGStatus()
                self.appendLog("对话已清空（上下文已复位，保留 system 预热 KV 前缀以加速下一轮）")
                self.scheduleIdleUnload()
            }
        }
    }

    func cancel() {
        guard isRunning else { return }
        cancelFlag.set(true)
        runTask?.cancel()
        statusText = L("正在终止…")
        appendLog("[request] generation=\(runGeneration) 用户请求终止")
        agent?.ragEngine.cancel()
        // 保险：若工具仍阻塞（如 MCP 300s 未轮询取消），2s 后检查并把排队
        // 消息的处置结果写进日志，避免用户完全看不到任何反馈。
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, self.isRunning, self.cancelFlag.isCancelled else { return }
            self.appendLog("[request] 终止仍在进行（等待阻塞的工具返回）；排队消息将在循环收尾后处理")
        }
    }

    /// 清空任务计划：运行中先请求终止，结束后再次清掉迟到的计划更新。
    func clearPlan() {
        cancelIdleUnload()
        let wasRunning = isRunning
        if wasRunning { cancel() }
        let task = runTask
        agent?.discardPersistedPlan()
        plan = nil
        appendLog(wasRunning ? "已请求终止，并清空任务计划" : "任务计划已清空")
        guard let task else {
            // 没有在途任务：本次操作结束即可恢复空闲计时。
            scheduleIdleUnload()
            return
        }
        Task { [weak self] in
            _ = await task.value
            await MainActor.run {
                guard let self else { return }
                self.agent?.discardPersistedPlan()
                self.plan = nil
                self.scheduleIdleUnload()
            }
        }
    }

    // MARK: 发送

    /// 维护态解除 / 上一轮结束后，把排队消息依次发出。每次只发一条，
    /// isRunning 的 didSet 会在本轮结束时触发下一次 flush。
    private func flushQueuedSends() {
        guard !queuedSends.isEmpty, !isRunning,
              !isSyncing, !isDeduplicating, !isBuildingANN else { return }
        let next = queuedSends.removeFirst()
        appendLog("[ui] 维护任务已结束，自动发送排队消息")
        send(next.text, images: next.images)
    }

    func send(_ input: String, images: [Data] = []) {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        // 用户交互即抢占：RSI 后台周期在最近探针边界中断续跑；
        // Dreaming 后台 wiki 构建在最近批次边界中断（已完成部分保留）。
        if !text.isEmpty || !images.isEmpty {
            rsiCoordinator?.noteUserInteraction()
            cancelDreamingWikiBuild()
        }
        // 模型加载/预热期间不再丢弃用户输入：请求排队，MLXLLMService.chatStream
        // 等预热结束后直接复用刚建好的 system+tools 前缀。
        guard !text.isEmpty || !images.isEmpty, !isRunning, let agent else { return }
        // 知识同步 / 向量去重 / ANN 构建期间不再静默丢弃输入。
        if isSyncing || isDeduplicating || isBuildingANN {
            // 队列满时明确拒绝并提示，不再静默丢弃最旧的用户消息。
            if queuedSends.count >= 20 {
                appendLog("[ui] 排队消息已满（20 条），本次输入未排队；请等待维护任务结束后重发")
                return
            }
            queuedSends.append(QueuedSend(text: text, images: images))
            statusText = L("维护任务进行中，消息已排队（\(queuedSends.count)）…")
            appendLog("[ui] 知识同步/向量去重/索引构建进行中，消息已排队，结束后自动发送")
            return
        }
        if blockForMissingModels(L("发送消息")) { return }
        cancelIdleUnload()
        runGeneration += 1
        let generation = runGeneration
        // 请求代际入日志：与 AgentTrace 的 traceId 一起可离线定位「哪一代
        // 请求的循环」；isRunning 守卫保证同一时刻只有一个内核循环使用 Session。
        appendLog("[request] generation=\(generation) 开始")
        // 长会话只保留最近 1000 条消息，避免 UI 数组与布局无限增长。
        if chatItems.count > 1_000 { chatItems.removeFirst(chatItems.count - 1_000) }
        clearStreamingState()
        chatItems.append(ChatItem(role: .user, content: text, images: images.isEmpty ? nil : images))
        let item = ChatItem(role: .assistant, content: "")
        chatItems.append(item)
        streamingID = item.id
        reasoning = ""
        toolEvents.removeAll()
        pendingToolIndices.removeAll()
        isRunning = true
        // 预热尚未结束时正式任务会排队等前缀就绪（约 20s，只有启动这一次）。
        // 明确显示排队状态，避免「思考中…」却长时间无首个 token 像卡死。
        if isWarmingUp {
            statusText = L("模型预热中，问题已排队…")
            appendLog("[model] 预热期间收到请求，前缀就绪后立即开始处理")
        } else {
            statusText = L("思考中…")
        }
        totalTokens = 0
        tokenSpeed = 0
        cancelFlag.set(false)
        // 用户主动发起的对话永远是有人值守的：清除可能残留的定时任务无人值守状态。
        unattendedFlag.set(false)
        agent.tools.setUnattended(false)

        runTask = Task { [weak self, weak agent] in
            guard let self, let agent else { return }
            // 闲时摘要可能正借用同一个辅助模型；给它 1.5s 让出 GPU，
            // 超时也不再阻塞用户这一轮（卸载继续在后台完成）。
            await self.stopSummaryIdleSession(timeout: 1.5)
            // 等待期间用户可能已点「终止」，或配置切换已作废旧一轮。
            let answer: String
            if Task.isCancelled || self.runGeneration != generation {
                answer = ""
            } else {
                answer = await agent.run(text, images: images)
            }
            await MainActor.run {
                guard self.runGeneration == generation else { return }
                self.finishSummaryFilter()
                self.flushBuffers()
                self.finalizeStreaming(with: answer)
                // 运行状态只在这里（代际校验后）收口，Agent 的 onFinished 只是旁路日志。
                self.finishRun()
                // 本轮对话结束：空闲计时从此刻起算（RSI 周期候选窗口）。
                self.rsiCoordinator?.noteUserInteraction()
                self.refreshRAGStatus()
                self.scheduleIdleUnload()
            }
        }
    }

    /// 退出前的有序收尾：停止在途生成/同步，等待 GPU 工作结束并释放模型。
    /// 不做这步直接退出，MLX 的 asyncEval 会与进程退出并发而崩溃。
    func prepareForTermination() async {
        cancelIdleUnload()
        // 维护任务统一先 cancel 再等（最多 2s，超时强制放行）。
        await maintenanceTasks.cancelAndWait()
        // RSI 后台周期可能正在跑探针（含 LLM 生成）；停止后等它退出，
        // 否则它会在模型卸载/退出时继续占用 GPU。带 3s 超时兜底。
        if let rsi = rsiCoordinator {
            await rsi.stopAndWait()
            rsiCoordinator = nil
        }
        // 等待闲时摘要会话退出并卸载临时辅助模型，避免和退出流程并发。
        // 带 2s 超时：会话卡在 GPU 上时不能把退出流程一起拖死。
        await stopSummaryIdleSession(timeout: 2)
        cancelFlag.set(true)
        runGeneration += 1
        let running = runTask
        runTask = nil
        running?.cancel()
        agent?.ragEngine.cancel()
        maintenanceTasks.cancel()
        syncTask?.cancel()
        if let running {
            // 退出不能被卡死的生成无限拖延；2s 后强制继续卸载。
            let exited = await Agent.waitForTaskExit(running, timeoutNanos: 2_000_000_000)
            if !exited { appendLog("[exit] 在途生成 2s 未退出，继续卸载模型") }
        }
        if let agent {
            await agent.shutdownForTermination()
        }
        await LocalModelFactory.shared.unloadAllForTermination()
        LocalModelFactory.shared.unloadLLMCaches()
        LocalModelFactory.shared.synchronizeGPU()
    }

    // MARK: 定时任务

    /// 绑定当前 Agent 的调度器：恢复任务列表、接线到期回调并启动扫描。
    /// Agent 重建（应用配置）后由 `buildAgent` 重新调用；旧 runner 随旧 Agent
    /// 的 `close()` 停止。
    private func bindScheduler() {
        // 重建 Agent（通常是切换工作区/配置）时，旧任务属于旧 store，
        // 不能继续用新 Agent 的会话/工具执行。
        scheduledRetryTask?.cancel()
        scheduledRetryTask = nil
        didWaitForInitialPreload = false
        if !scheduledQueue.isEmpty {
            appendLog("[schedule] Agent 已重建，丢弃 \(scheduledQueue.count) 个排队中的旧任务")
            scheduledQueue.removeAll()
        }
        guard let store = agent?.scheduleStore, let runner = agent?.scheduleRunner else {
            scheduledTasks = []
            return
        }
        store.onChange = { [weak self] tasks in
            Task { @MainActor [weak self] in self?.scheduledTasks = tasks }
        }
        runner.onTaskDue = { [weak self] task in
            Task { @MainActor [weak self] in self?.enqueueScheduledTask(task) }
        }
        runner.onLog = { [weak self] line in
            Task { @MainActor [weak self] in self?.appendLog(line) }
        }
        scheduledTasks = store.all()
        if !scheduledTasks.isEmpty {
            appendLog("[schedule] 已恢复 \(scheduledTasks.count) 个定时任务")
        }
        runner.start()
    }

    /// 到期任务先入队：对话/维护进行中时不打断当前工作，空闲后自动执行。
    private func enqueueScheduledTask(_ task: ScheduledTask) {
        // 过滤旧 store 的迟到回调（配置重建时旧 runner 可能还有一个 tick
        // 正在执行）以及已删除的任务。
        guard let store = agent?.scheduleStore,
              store.all().contains(where: { $0.id == task.id }) else {
            appendLog("[schedule] 忽略过期任务「\(task.title)」")
            return
        }
        guard !scheduledQueue.contains(where: { $0.id == task.id }) else { return }
        scheduledQueue.append(task)
        drainScheduledTasks()
    }

    private func drainScheduledTasks() {
        guard !scheduledQueue.isEmpty else { return }
        // 启动预加载还没把 mainModelLoaded 置位时（异步任务尚未开始），
        // 不能把任务判成「模型未加载」直接跳过；只宽限一次，避免预加载
        // 失败后任务无限等待。
        let waitingForPreload = config.llmProvider == "local"
            && !mainModelLoaded && config.autoPreloadMain
            && missingDefaultModels.isEmpty && !didWaitForInitialPreload
        if waitingForPreload { didWaitForInitialPreload = true }
        // 与用户消息共用同一个模型/会话，必须串行。
        guard !isRunning, !isModelLoading, !isWarmingUp, !isSyncing,
              !isDeduplicating, !isBuildingANN, !isBuildingKG, !isBuildingWiki,
              !isResolvingEntities, !waitingForPreload else {
            scheduleScheduledRetry()
            return
        }
        guard let store = agent?.scheduleStore else {
            scheduledQueue.removeAll()
            return
        }
        // 排队期间任务可能已被用户删除：以 store 为准，避免执行幽灵任务。
        while !scheduledQueue.isEmpty {
            let queued = scheduledQueue.removeFirst()
            guard let live = store.all().first(where: { $0.id == queued.id }) else {
                appendLog("[schedule] 任务「\(queued.title)」已被删除，跳过执行")
                continue
            }
            executeScheduledTask(live)
            return
        }
    }

    /// 忙态解除没有统一的 didSet 时，用 5 秒轮询兜底（队列非空才会创建）。
    private func scheduleScheduledRetry() {
        guard scheduledRetryTask == nil else { return }
        scheduledRetryTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 5_000_000_000)
            guard let self else { return }
            self.scheduledRetryTask = nil
            self.drainScheduledTasks()
        }
    }

    /// 在对话里执行一个定时任务：系统气泡标记开始，Assistant 气泡流式展示结果。
    /// 执行期间置位 `unattendedFlag`：没有人工确认通道，`confirm` 自动放行并记日志。
    private func executeScheduledTask(_ task: ScheduledTask) {
        guard let agent else { return }
        guard missingDefaultModels.isEmpty else {
            let note = L("⏰ 定时任务「\(task.title)」已跳过：默认模型未就绪")
            appendSystem(note)
            try? agent.scheduleStore?.setLastResult(id: task.id, summary: note)
            return
        }
        // 本地模型未加载时执行只会得到一个错误回复，直接说明原因更清楚。
        if config.llmProvider == "local", !mainModelLoaded {
            let note = L("⏰ 定时任务「\(task.title)」已跳过：主模型未加载")
            appendSystem(note)
            appendLog("[schedule] \(note)，请在配置中加载模型后等待下次触发")
            try? agent.scheduleStore?.setLastResult(id: task.id, summary: note)
            return
        }

        cancelIdleUnload()
        runGeneration += 1
        let generation = runGeneration
        if chatItems.count > 1_000 { chatItems.removeFirst(chatItems.count - 1_000) }
        clearStreamingState()
        appendSystem(L("⏰ 定时任务「\(task.title)」开始执行（\(scheduleLocalTimeText(Date()))）"))
        let item = ChatItem(role: .assistant, content: "")
        chatItems.append(item)
        streamingID = item.id
        reasoning = ""
        toolEvents.removeAll()
        pendingToolIndices.removeAll()
        isRunning = true
        statusText = L("定时任务执行中：\(task.title)")
        totalTokens = 0
        tokenSpeed = 0
        cancelFlag.set(false)
        unattendedFlag.set(true)
        // 工具层据此拒绝任务自我调度（无人值守期间禁止增删改定时任务）。
        agent.tools.setUnattended(true)

        runTask = Task { [weak self, weak agent] in
            guard let self, let agent else { return }
            await self.stopSummaryIdleSession(timeout: 1.5)
            let answer: String
            if Task.isCancelled || self.runGeneration != generation {
                answer = ""
            } else {
                // 独立运行：不继承/不遗留用户当前计划，避免无人值守时续跑旧任务。
                answer = await agent.runIsolated(task.prompt)
            }
            await MainActor.run {
                // 只有本轮仍是当前轮时才重置无人值守：若已开始新的一轮（用户消息
                // 或下一个定时任务），状态归新任务所有，不能在这里清掉。
                guard self.runGeneration == generation else { return }
                self.unattendedFlag.set(false)
                agent.tools.setUnattended(false)
                self.finishSummaryFilter()
                self.flushBuffers()
                self.finalizeStreaming(with: answer)
                self.refreshRAGStatus()
                self.scheduleIdleUnload()
                let summary = Self.scheduledResultSummary(answer)
                try? self.agent?.scheduleStore?.setLastResult(id: task.id, summary: summary)
                self.appendLog("[schedule] 任务「\(task.title)」执行完成：\(summary)")
                // 最后再置空闲：didSet 会立刻启动排队的用户消息/下一个定时任务，
                // 提前置 false 会让本方法的收尾语句覆盖新任务的“思考中…”状态。
                // finishRun 统一收口 isRunning/statusText/cancelFlag。
                self.finishRun()
            }
        }
    }

    private static func scheduledResultSummary(_ text: String) -> String {
        let cleaned = text
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "\n", with: " ")
        return cleaned.isEmpty ? L("（无输出）") : String(cleaned.prefix(160))
    }

    /// 侧栏「立即执行」：与自然到点走同一条执行链路。
    func runScheduledTaskNow(_ task: ScheduledTask) {
        agent?.scheduleRunner?.triggerNow(task)
    }

    /// 手动刷新任务列表（正常情况下由 ScheduleStore 的变更通知自动刷新）。
    func refreshScheduledTasks() {
        scheduledTasks = agent?.scheduleStore?.all() ?? []
    }

    func setScheduledTaskEnabled(_ task: ScheduledTask, enabled: Bool) {
        do {
            _ = try agent?.scheduleStore?.setEnabled(id: task.id, enabled)
        } catch {
            appendLog("[schedule] 更新任务状态失败：\(error.localizedDescription)")
        }
    }

    func deleteScheduledTask(_ task: ScheduledTask) {
        do {
            _ = try agent?.scheduleStore?.remove(id: task.id)
        } catch {
            appendLog("[schedule] 删除任务失败：\(error.localizedDescription)")
        }
    }

    // MARK: 空闲内存回收

    /// 延迟 3 分钟无前台活动后释放可重建的 OCR 权重。
    /// Embedding / Reranker 启动预加载后常驻，模型服务对象保留。
    private func scheduleIdleUnload() {
        idleUnloadTask?.cancel()
        idleUnloadTask = Task { [weak self] in
            guard let self else { return }
            var wait = IdleWorkPolicy.ocrUnloadDelayNanoseconds
            while !Task.isCancelled {
                do {
                    try await Task.sleep(nanoseconds: wait)
                } catch {
                    return
                }
                guard !Task.isCancelled else { return }
                guard self.canStartIdleWork else {
                    // 前台对话/加载/同步或 Agent 后台任务尚未结束：一分钟后
                    // 再检查，避免一次短暂忙碌让本次空闲窗口被永久跳过。
                    wait = 60_000_000_000
                    continue
                }
                await LocalModelFactory.shared.unloadIdleOCRWeights()
                return
            }
        }
        scheduleIdleSummary()
    }

    /// 空闲摘要使用更长的窗口（10 分钟）：会话一旦启动会持续占用辅助模型，
    /// 用户只是短暂离开时不能和下一次前台请求抢 GPU。
    private func scheduleIdleSummary(
        delay: UInt64 = IdleWorkPolicy.summaryDelayNanoseconds
    ) {
        idleSummaryTask?.cancel()
        idleSummaryTask = Task { [weak self] in
            guard let self else { return }
            var wait = delay
            while !Task.isCancelled {
                do {
                    try await Task.sleep(nanoseconds: wait)
                } catch {
                    return
                }
                guard !Task.isCancelled else { return }
                guard self.canStartIdleWork else {
                    wait = 60_000_000_000
                    continue
                }
                // 摘要会话在独立 Task 里继续运行（内部按 15/5 分钟节流逐章处理）。
                self.startSummaryIdleSession()
                return
            }
        }
    }

    /// 闲时摘要/回收的启动条件；忙碌时由上面的计时任务每分钟重试。
    private var canStartIdleWork: Bool {
        !isRunning && !isModelLoading && !isWarmingUp && !isSyncing
            && !isDeduplicating && !isBuildingANN
            && summaryStopTask == nil
            && (agent?.isBackgroundIdle() ?? true)
    }

    /// RSI 周期的空闲判定（协调器 isBusy 闭包）：比 `canStartIdleWork` 更严。
    /// 探针周期会独占主模型跑几十次任务，任何与它争 GPU 的后台流程都必须先让路：
    /// 无在途对话、无模型加载/预热、无同步/去重/ANN（含检索阅读模式）/KG/实体消歧/
    /// 向量回填、无闲时摘要会话，且 agent 后台任务空闲。
    /// 主模型 ready 条件由协调器的 mainModelReady 单独把关，这里不重复。
    private var isRSIIdle: Bool {
        !isRunning && !isModelLoading && !isWarmingUp
            && !isSyncing && !isStoppingSync && !isDeduplicating
            && !isBuildingANN && !isBuildingColbertANN
            && !isBuildingKG && !isBuildingWiki && !isResolvingEntities
            && !isBackfillingVectors
            && summarySessionTask == nil && summaryCoordinator == nil
            && summaryStopTask == nil
            && (agent?.isBackgroundIdle() ?? true)
    }

    private func cancelIdleUnload() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        idleSummaryTask?.cancel()
        idleSummaryTask = nil
        requestSummaryStop()
    }

    // MARK: 闲时章节摘要

    /// 10 分钟空闲后开启一个摘要会话；一次只处理一个章节/一次全书摘要。
    /// 临时辅助模型由会话创建和卸载，常驻辅助模型只借用、不关闭。
    private func startSummaryIdleSession() {
        guard summarySessionTask == nil, summaryCoordinator == nil,
              summaryStopTask == nil, let agent else { return }
        summarySessionToken += 1
        let token = summarySessionToken
        // 常驻条件：辅助引擎已启用且当前可用。API 客户端无需预加载，实例存在
        // 即可复用；本地模型必须已成功预加载，否则交给临时会话加载并及时释放。
        let canUseResident: Bool
        if config.auxEnabled, let aux = agent.auxLLM {
            canUseResident = auxModelLoaded || !(aux is PreloadableLLMService)
        } else {
            canUseResident = false
        }
        let mode: BookSummaryMode = canUseResident ? .resident : .temporary
        bookSummaryStatusText = L("章节摘要：准备中…")
        let task = Task.detached(priority: .utility) { [weak self, weak agent] in
            guard let agent, !Task.isCancelled else { return }
            // 日志闭包会在会话期间多次逃逸执行；先取不可变弱引用，
            // 避免嵌套 Task 直接捕获外层并发闭包里的 var self。
            let model = self
            let coordinator: BookSummaryCoordinator
            do {
                coordinator = try agent.ragEngine.makeBookSummaryCoordinator(
                    residentAuxProvider: { agent.auxLLM },
                    transientAuxFactory: { config in
                        LocalModelFactory.shared.makeTransientAuxLLM(config: config)
                    },
                    log: { line in
                        Task { @MainActor in model?.appendLog(line) }
                    })
            } catch {
                let message = error.localizedDescription
                await MainActor.run { [weak self] in
                    guard let self, self.summarySessionToken == token else { return }
                    self.summarySessionTask = nil
                    self.bookSummaryStatusText = L("章节摘要：不可用")
                    self.appendLog("章节摘要：初始化失败 — \(message)")
                }
                return
            }
            // 加载临时辅助模型前先检查候选：既避免为必然失败的 tick 空转一次
            // 大模型加载，也把 Markdown 已失联的候选轮转到队尾，防止它们长期
            // 占住队首导致后面的书永远排不到。
            switch coordinator.checkIdleWork() {
            case .noWork:
                await MainActor.run { [weak self] in
                    guard let self, self.summarySessionToken == token else { return }
                    self.summarySessionTask = nil
                    self.bookSummaryStatusText = L("章节摘要：空闲")
                }
                return
            case .rotated:
                // 本轮只清理了失联文档；一分钟后再检查一次，避免为了必然
                // 失败的 tick 反复加载辅助模型。
                await MainActor.run { [weak self] in
                    guard let self, self.summarySessionToken == token else { return }
                    self.summarySessionTask = nil
                    self.bookSummaryStatusText = L("章节摘要：稍后继续")
                    self.scheduleIdleSummary(delay: 60_000_000_000)
                }
                return
            case .ready:
                break
            }
            await MainActor.run { [weak self] in
                guard let self, self.summarySessionToken == token else { return }
                self.summaryCoordinator = coordinator
                self.bookSummaryStatusText = L("章节摘要：准备辅助模型…")
            }
            guard await coordinator.beginSession(mode: mode) else {
                await coordinator.endSession()
                await MainActor.run { [weak self] in
                    guard let self, self.summarySessionToken == token else { return }
                    self.summaryCoordinator = nil
                    self.summarySessionTask = nil
                    self.bookSummaryStatusText = L("章节摘要：辅助模型不可用")
                }
                return
            }
            await MainActor.run { [weak self] in
                guard let self, self.summarySessionToken == token else { return }
                self.bookSummaryStatusText = coordinator.statusSnapshot()
            }
            var consecutiveFailures = 0
            session: while !Task.isCancelled {
                let outcome = await coordinator.runTick(mode: mode)
                await MainActor.run { [weak self] in
                    guard let self, self.summarySessionToken == token else { return }
                    self.bookSummaryStatusText = coordinator.statusSnapshot()
                    if case .failed(let docName, let message) = outcome {
                        self.appendLog("章节摘要：\(docName) 处理失败 — \(message)")
                    }
                }
                switch outcome {
                case .processedChapter, .processedBook:
                    consecutiveFailures = 0
                    continue session
                case .throttled(let waitSeconds):
                    // wait=0 表示另一个 tick 正在收尾，短暂让出后重试。
                    let seconds = waitSeconds > 0 ? waitSeconds : 5
                    do {
                        try await Task.sleep(
                            nanoseconds: UInt64(seconds * 1_000_000_000))
                    } catch {
                        break session
                    }
                case .failed:
                    // 连续失败达到上限后及时结束会话；可能是模型配置/存储等
                    // 系统性故障，继续逐本重试只会空转并占用资源。
                    consecutiveFailures += 1
                    if consecutiveFailures >= 2 {
                        await MainActor.run { [weak self] in
                            guard let self, self.summarySessionToken == token else { return }
                            self.appendLog("章节摘要：连续处理失败，结束本次空闲会话")
                        }
                        break session
                    }
                    do { try await Task.sleep(nanoseconds: 30_000_000_000) }
                    catch { break session }
                case .noWork:
                    await MainActor.run { [weak self] in
                        guard let self, self.summarySessionToken == token else { return }
                        self.appendLog("章节摘要：本次空闲会话没有待处理章节")
                    }
                    break session
                }
            }
            await coordinator.endSession()
            await MainActor.run { [weak self] in
                guard let self, self.summarySessionToken == token else { return }
                self.summaryCoordinator = nil
                self.summarySessionTask = nil
                self.bookSummaryStatusText = L("章节摘要：空闲")
            }
        }
        summarySessionTask = task
        maintenanceTasks.register(MaintenanceKey.summarySession, task)
    }

    /// 请求停止摘要会话；不等待完成，供前台操作即时取消。
    private func requestSummaryStop() {
        guard summaryStopTask == nil,
              summarySessionTask != nil || summaryCoordinator != nil else { return }
        summaryStopTask = Task { @MainActor [weak self] in
            await self?.performSummaryStop()
        }
    }

    /// 等待摘要会话彻底结束（含临时模型卸载）；可重复调用。
    ///
    /// `timeout` 只给前台发送请求用：闲时摘要的 `cancelCurrent()` +
    /// `unloadAndWait()` 可能耗时数十秒，不能让用户每轮都等它。超时后
    /// 直接放行，卸载仍在后台完成；配置切换/卸载模型/退出等必须真正等完
    /// 的调用点继续用默认的无限等待。
    private func stopSummaryIdleSession(timeout: TimeInterval? = nil) async {
        requestSummaryStop()
        guard summaryStopTask != nil else { return }
        guard let timeout else {
            if let task = summaryStopTask { _ = await task.value }
            return
        }
        let deadline = Date().addingTimeInterval(timeout)
        while summaryStopTask != nil, Date() < deadline {
            try? await Task.sleep(nanoseconds: 50_000_000)
        }
    }

    private func performSummaryStop() async {
        let session = summarySessionTask
        let coordinator = summaryCoordinator
        summarySessionTask = nil
        summarySessionToken += 1
        session?.cancel()
        // runTick 内部是独立 Task，外层取消不会自动传递；先取消当前章节。
        if let coordinator {
            await coordinator.cancelCurrent()
        }
        if let session {
            _ = await session.value
        }
        summaryCoordinator = nil
        summaryStopTask = nil
        bookSummaryStatusText = L("章节摘要：空闲")
    }

    // MARK: 流式更新

    /// 新一轮正文流开始前丢弃上一轮的流式正文（内核完成度返工会连续多轮
    /// 生成正文）。只清正文，不动 reasoning / summaryFilter / streamingID：
    /// 思考轨迹要完整保留，协议标签状态机跨轮连续，气泡 id 不变。
    func resetStreamedContent() {
        guard streamingID != nil else { return }
        contentBuffer = ""
        if let id = streamingID,
           let index = chatItems.firstIndex(where: { $0.id == id }) {
            chatItems[index].content = ""
        }
        didReclassifyStrayThink = false
        streamingSawAngleBracket = false
    }

    func appendContent(_ text: String) {
        guard streamingID != nil else { return }
        // `<summary>` 是内核协议标签：正文照常进对话，摘要转进思考区。
        let parts = summaryFilter.feed(text)
        if !parts.content.isEmpty {
            if parts.content.contains("<") { streamingSawAngleBracket = true }
            contentBuffer += parts.content
        }
        if !parts.summary.isEmpty { reasoningBuffer += parts.summary }
        reclassifyStrayThinking()
        if !parts.content.isEmpty || !parts.summary.isEmpty {
            scheduleFlush()
        }
        statusText = L("生成中…")
    }

    /// 模型跳过思考起始标签、直接输出思考并以关闭标签收尾时，
    /// 把标签之前的正文改判为思考，避免思考过程停留在对话气泡里。
    /// 兼容 `</think>` / `</thinking>` 两种方言。
    private func reclassifyStrayThinking() {
        // 未出现过 '<' → 不可能有思考关闭标签；普通正文（绝大多数 token）直接跳过，
        // 省掉每 token 一次「整段正文拼接 + 全文扫描」的 O(n²) 开销。
        guard streamingSawAngleBracket else { return }
        guard let id = streamingID,
              let index = chatItems.firstIndex(where: { $0.id == id }) else { return }
        let combined = chatItems[index].content + contentBuffer
        guard let range = firstThinkCloseRange(in: combined) else { return }
        let prefix = String(combined[..<range.lowerBound])
        // 完整思考块由 LLM 层切分，不会进正文；出现开标签说明是完整块，
        // 交给内核统一处理，这里不重复搬运。
        guard !hasThinkOpenTag(prefix) else { return }
        let tail = String(combined[range.upperBound...]).drop(while: \.isWhitespace)
        if didReclassifyStrayThink {
            // 后续游离标签只删除，避免把已经展示的回答再次搬进思考区。
            chatItems[index].content = prefix + tail
        } else {
            didReclassifyStrayThink = true
            let thinking = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
            if !thinking.isEmpty {
                if !reasoningBuffer.isEmpty, !reasoningBuffer.hasSuffix("\n") {
                    reasoningBuffer += "\n"
                }
                reasoningBuffer += thinking
            }
            chatItems[index].content = String(tail)
        }
        contentBuffer = ""
    }

    func appendReasoning(_ text: String) {
        reasoningBuffer += text
        scheduleFlush()
    }

    /// 每 50ms 合并一次流式增量，避免逐 token 修改整个数组触发重绘。
    private func scheduleFlush() {
        guard !flushScheduled else { return }
        // 首个 chunk 立即上屏；批处理只对后续 token 有意义。
        if !didFirstFlush {
            didFirstFlush = true
            flushBuffers()
            return
        }
        flushScheduled = true
        let generation = runGeneration
        Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 50_000_000)
            guard let self else { return }
            // 配置切换/清空对话后，旧任务不能再把缓冲写进新气泡。
            guard self.runGeneration == generation else {
                self.flushScheduled = false
                return
            }
            self.flushBuffers()
        }
    }

    /// 流结束时取出过滤器里尚未闭合的残留内容。
    private func finishSummaryFilter() {
        let tail = summaryFilter.finish()
        if !tail.content.isEmpty {
            if tail.content.contains("<") { streamingSawAngleBracket = true }
            contentBuffer += tail.content
            // 残留内容也可能含游离 </think>，流结束前补一次重分类。
            reclassifyStrayThinking()
        }
        if !tail.summary.isEmpty { reasoningBuffer += tail.summary }
    }

    func flushBuffers() {
        flushScheduled = false
        if !contentBuffer.isEmpty, let id = streamingID,
           let index = chatItems.firstIndex(where: { $0.id == id }) {
            let existing = chatItems[index].content
            if existing.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                // 工具调用前的中间回复可能只剩被剥掉 <tool_call> 后的空行；
                // 气泡第一个可见字符之前不应保留这些空白，否则会出现巨大的空背景框。
                chatItems[index].content = String(contentBuffer.drop(while: \.isWhitespace))
            } else {
                chatItems[index].content += contentBuffer
            }
            contentBuffer = ""
        }
        if !reasoningBuffer.isEmpty {
            reasoning += reasoningBuffer
            reasoningBuffer = ""
        }
    }

    func appendSystem(_ text: String) {
        chatItems.append(ChatItem(role: .system, content: text))
    }

    func appendLog(_ text: String) {
        let line = LogLine(text: text)
        logs.append(line)
        if logs.count > 2_000 { logs.removeFirst(logs.count - 2_000) }
    }

    /// 手动清空日志面板（日志与工具调用记录都是内存态，进程真正退出
    /// 后本就清空；此按钮用于不重启时手动清理）。
    func clearLogs() {
        logs.removeAll()
        toolEvents.removeAll()
    }

    func beginTool(name: String, args: [String: JSONValue]) {
        // 上一次流式回复到此结束；若模型在 <summary> 内被截断，先落盘并复位，
        // 避免把下一段回复的正文一直吞进思考区。
        finishSummaryFilter()
        flushBuffers()
        var arguments = JSONValue.object(args).jsonString()
        if arguments.count > 500 { arguments = String(arguments.prefix(500)) + "…" }
        let event = ToolEvent(name: name, arguments: arguments, success: nil, output: "")
        toolEvents.append(event)
        pendingToolIndices[name, default: []].append(toolEvents.count - 1)
        statusText = L("调用工具 \(name)…")
    }

    func finishTool(name: String, result: ToolResult) {
        if var indices = pendingToolIndices[name], let index = indices.first,
           index < toolEvents.count {
            toolEvents[index].success = result.success
            let body = result.success ? result.output : result.error
            toolEvents[index].output = String(body.prefix(600))
            indices.removeFirst()
            pendingToolIndices[name] = indices.isEmpty ? nil : indices
        }
    }

    // MARK: 检索即展示

    /// 把本轮 rag_search 召回的全部切片挂到当前流式回复上（不进模型上下文）。
    /// 一轮里模型可能多次检索：按到达顺序合并、按切片 id 去重。
    /// `generation` 是回调发出时快照的代际，与当前轮次不符则丢弃。
    func attachCitations(_ chunks: [RAGCitation], generation: Int) {
        guard generation == runGeneration, !chunks.isEmpty,
              let id = streamingID,
              let index = chatItems.firstIndex(where: { $0.id == id }) else { return }
        var list = chatItems[index].citations ?? []
        var seen = Set(list.map(\.id))
        for chunk in chunks where seen.insert(chunk.id).inserted {
            list.append(chunk)
        }
        chatItems[index].citations = list
    }

    /// 点击切片气泡：更新查看窗口状态（由调用方再 openWindow 聚焦窗口）。
    func openCitation(messageID: UUID, index: Int) {
        citationViewer = CitationViewerState(messageID: messageID, index: index)
    }

    func finishRun() {
        isRunning = false
        statusText = L("就绪")
        cancelFlag.set(false)
    }

    private func finalizeStreaming(with answer: String) {
        // 兜底答案同样剥掉协议标签，避免摘要回落到对话区。
        let cleaned = stripSummaryTags(answer)
        guard let id = streamingID,
              let index = chatItems.firstIndex(where: { $0.id == id }) else {
            if !cleaned.isEmpty { chatItems.append(ChatItem(role: .assistant, content: cleaned)) }
            return
        }
        // 最终答案非空时权威覆盖：内核已用 onContentReset 丢弃返工轮的流式正文，
        // 确保气泡只显示内核选定的单份最佳答案。
        // 例外：若 answer 是「任务已完成/我已经输出了…」这类元陈述，而气泡里
        // 还留着实质正文（例如内联流式尚未被 reset 清空），则保留实质正文，
        // 不让确认语顶掉真正的结果（2026-12-22 CNN 定时任务事故）。
        let existing = chatItems[index].content
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let isMeta = KernelLoop.isCompletionMetaStatement(cleaned)
        if !cleaned.isEmpty && !(isMeta && !existing.isEmpty
            && !KernelLoop.isCompletionMetaStatement(existing)) {
            chatItems[index].content = cleaned
        }
        streamingID = nil
    }

    // MARK: RAG

    /// 点击「向量去重」：先扫描并把重复数量反馈给用户，确认后再清理。
    func requestVectorDedupe() {
        guard let agent else {
            showInfoAlert(title: L("向量去重"), message: L("RAG 尚未就绪，请先在知识同步配置中应用配置。"))
            return
        }
        if agent.config.colbertReaderEnabled {
            showInfoAlert(title: L("向量去重"), message: L("极速检索模式没有向量库，无需向量去重。"))
            return
        }
        if isSyncing {
            showInfoAlert(title: L("暂不能向量去重"), message: L("知识同步正在进行，请等同步结束后再试。"))
            return
        }
        if isDeduplicating {
            showInfoAlert(title: L("向量去重进行中"), message: L("正在排查或清理重复向量，请稍候。"))
            return
        }
        if isBuildingANN {
            // 去重会 DELETE chunks/向量行，而 ANN 构建按 rowid 扫描同一批表；
            // 两者并发可能产出引用已删除切片的索引，必须串行。
            showInfoAlert(title: L("暂不能向量去重"), message: L("ANN 索引维护正在进行，请稍后再试。"))
            return
        }
        if isBuildingColbertANN {
            showInfoAlert(title: L("暂不能向量去重"), message: L("检索阅读索引正在构建，请稍后再试。"))
            return
        }
        if isModelLoading || isWarmingUp {
            showInfoAlert(title: L("暂不能向量去重"), message: L("模型正在加载或预热，请稍后再试。"))
            return
        }
        if isRunning {
            showInfoAlert(title: L("暂不能向量去重"), message: L("对话正在生成，请等本轮结束后再试。"))
            return
        }
        cancelIdleUnload()
        isDeduplicating = true
        statusText = L("正在扫描重复向量…")
        let target = ObjectIdentifier(agent)
        let task = Task.detached(priority: .utility) { [weak self] in
            // 摘要会话与向量维护共用同一个 SQLite 库；先等它退出，
            // 避免维护期间仍有摘要写入或在途模型调用。
            await self?.stopSummaryIdleSession()
            let stillValid: Bool = await MainActor.run { [weak self] in
                guard let self, self.isDeduplicating,
                      let current = self.agent,
                      ObjectIdentifier(current) == target else { return false }
                return true
            }
            guard stillValid else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isDeduplicating = false
                    if !self.isRunning, !self.isSyncing, !self.isModelLoading,
                       !self.isWarmingUp, !self.isBuildingANN {
                        self.statusText = L("就绪")
                    }
                    self.scheduleIdleUnload()
                }
                return
            }
            let result: Result<VectorDedupPreview, Error>
            do {
                result = .success(try agent.ragEngine.previewVectorDedupe())
            } catch {
                result = .failure(error)
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isDeduplicating = false
                guard let current = self.agent, ObjectIdentifier(current) == target else {
                    self.statusText = L("就绪")
                    self.scheduleIdleUnload()
                    return
                }
                switch result {
                case .failure(let error):
                    self.appendLog("RAG: 向量去重扫描失败 — \(error.localizedDescription)")
                    self.statusText = L("向量去重失败")
                    self.showInfoAlert(title: L("向量去重失败"), message: error.localizedDescription)
                    self.scheduleIdleUnload()
                case .success(let preview):
                    if preview.duplicateChunks == 0 {
                        self.appendLog("RAG: 向量库共 \(preview.totalChunks) 条切片，未发现重复向量")
                        self.statusText = L("未发现重复向量")
                        self.showInfoAlert(
                            title: L("向量去重"),
                            message: L("向量库共 \(preview.totalChunks) 条切片，未发现重复向量。"))
                        self.scheduleIdleUnload()
                        return
                    }
                    if self.confirmVectorDedupe(preview) {
                        self.performVectorDedupe(agent: agent, target: target)
                    } else {
                        self.appendLog("[rag] 已取消向量去重")
                        self.statusText = L("就绪")
                        self.scheduleIdleUnload()
                    }
                }
            }
        }
        maintenanceTasks.register(MaintenanceKey.dedupePreview, task)
    }

    /// 用户确认后执行实际删除。
    private func performVectorDedupe(agent: Agent, target: ObjectIdentifier) {
        guard !isSyncing, !isDeduplicating, !isBuildingANN,
              !isModelLoading, !isRunning, !isWarmingUp else {
            showInfoAlert(title: L("暂不能向量去重"), message: L("当前有任务正在进行，请稍后再试。"))
            // 扫描阶段已取消空闲计时；拒绝执行后要恢复，否则摘要要等下次前台活动。
            scheduleIdleUnload()
            return
        }
        cancelIdleUnload()
        isDeduplicating = true
        statusText = L("正在清理重复向量…")
        appendLog("[rag] 开始向量去重：清理重复切片，保留入库时间最早的一份")
        let task = Task.detached(priority: .utility) { [weak self] in
            // 确认弹窗期间配置可能已切换；真正删除前再等摘要会话退出并校验
            // 目标 Agent 仍然有效，避免旧引擎继续操作已关闭/已换配置的库。
            await self?.stopSummaryIdleSession()
            let stillValid: Bool = await MainActor.run { [weak self] in
                guard let self, self.isDeduplicating,
                      let current = self.agent,
                      ObjectIdentifier(current) == target else { return false }
                return true
            }
            guard stillValid else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isDeduplicating = false
                    if !self.isRunning, !self.isSyncing, !self.isModelLoading,
                       !self.isWarmingUp, !self.isBuildingANN {
                        self.statusText = L("就绪")
                    }
                    self.scheduleIdleUnload()
                }
                return
            }
            let result: Result<VectorDedupStats, Error>
            do {
                result = .success(try agent.ragEngine.deduplicateVectors())
            } catch {
                result = .failure(error)
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isDeduplicating = false
                if let current = self.agent, ObjectIdentifier(current) == target {
                    self.refreshRAGStatus()
                }
                switch result {
                case .success(let stats):
                    self.appendLog("RAG: 向量去重完成 — \(stats.summary)")
                    self.statusText = L("向量去重完成")
                    self.showInfoAlert(title: L("向量去重完成"), message: stats.summary + "。")
                case .failure(let error):
                    self.appendLog("RAG: 向量去重失败 — \(error.localizedDescription)")
                    self.statusText = L("向量去重失败")
                    self.showInfoAlert(title: L("向量去重失败"), message: error.localizedDescription)
                }
                self.scheduleIdleUnload()
            }
        }
        maintenanceTasks.register(MaintenanceKey.dedupeApply, task)
    }

    private func confirmVectorDedupe(_ preview: VectorDedupPreview) -> Bool {
        let alert = NSAlert()
        alert.messageText = L("确认清理重复向量")
        alert.informativeText = """
        向量库共 \(preview.totalChunks) 条切片，检测到 \(preview.duplicateChunks) 条重复向量，涉及 \(preview.affectedSources) 个来源。
        每个重复分组只保留入库时间最早的一份，删除后不可恢复。
        """
        alert.alertStyle = .warning
        // 默认按钮是「取消」，避免误触删除。
        alert.addButton(withTitle: L("取消"))
        alert.addButton(withTitle: L("清理"))
        NSApp.activate(ignoringOtherApps: true)
        return alert.runModal() == .alertSecondButtonReturn
    }

    // MARK: ANN 索引

    /// 点击「构建 ANN 索引」：先取一次索引状态，已有索引时确认重建，再启动构建。
    ///
    /// 构建期间 store 被构建线程独占，检索会按只读超时跳过（知识库暂时「不可检索」），
    /// 因此只允许在空闲时启动；已在跑的同步/去重/对话都要先结束。
    func requestANNIndexBuild() {
        guard let agent else {
            showInfoAlert(title: L("向量索引"), message: L("RAG 尚未就绪，请先在知识同步配置中应用配置。"))
            return
        }
        if isSyncing {
            showInfoAlert(title: L("暂不能构建向量索引"), message: L("知识同步正在进行，请等同步结束后再试。"))
            return
        }
        if isDeduplicating {
            showInfoAlert(title: L("暂不能构建向量索引"), message: L("向量去重正在进行，请稍后再试。"))
            return
        }
        if isBuildingANN {
            showInfoAlert(title: L("向量索引构建中"),
                          message: L("正在构建向量索引。可点「停止构建」中断，已写完的块会保留，下次从断点续建。"))
            return
        }
        if isBuildingColbertANN {
            showInfoAlert(title: L("暂不能构建向量索引"),
                          message: L("检索阅读索引正在构建，请等它结束后再试。"))
            return
        }
        if isModelLoading || isWarmingUp {
            showInfoAlert(title: L("暂不能构建向量索引"), message: L("模型正在加载或预热，请稍后再试。"))
            return
        }
        if isRunning {
            showInfoAlert(title: L("暂不能构建向量索引"), message: L("对话正在生成，请等本轮结束后再试。"))
            return
        }
        // 一次构建同时更新二值 ANN 与主向量 ANN（不再二选一）。
        cancelIdleUnload()
        isBuildingANN = true
        statusText = L("正在读取向量索引状态…")
        let target = ObjectIdentifier(agent)
        let task = Task.detached(priority: .utility) { [weak self] in
            // 摘要会话会周期性借用辅助模型；先让它退出，避免构建期间还有
            // 后台模型调用，也避免配置切换后旧引擎与新 Agent 同时访问库。
            await self?.stopSummaryIdleSession()
            let stillValid: Bool = await MainActor.run { [weak self] in
                guard let self, self.isBuildingANN,
                      let current = self.agent,
                      ObjectIdentifier(current) == target else { return false }
                return true
            }
            guard stillValid else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isBuildingANN = false
                    if !self.isRunning, !self.isSyncing, !self.isDeduplicating,
                       !self.isModelLoading, !self.isWarmingUp {
                        self.statusText = L("就绪")
                    }
                    self.scheduleIdleUnload()
                }
                return
            }
            // 一次构建同时更新二值 ANN 与主向量 ANN：分别读两者的状态、分别确认重建。
            let binaryStatus = agent.ragEngine.binaryANNIndexStatus()
            let denseStatus = agent.ragEngine.annIndexStatus()
            await MainActor.run { [weak self] in
                guard let self else { return }
                guard let current = self.agent, ObjectIdentifier(current) == target else {
                    self.isBuildingANN = false
                    self.statusText = L("就绪")
                    self.scheduleIdleUnload()
                    return
                }
                if let status = binaryStatus {
                    self.binaryANNStatusText = status.summary
                    if status.blocks > 0,
                       !self.confirmANNIndexRebuild(status, target: .binary) {
                        self.isBuildingANN = false
                        self.statusText = L("就绪")
                        self.appendLog("[rag] 已取消索引构建")
                        self.scheduleIdleUnload()
                        return
                    }
                }
                if let status = denseStatus {
                    self.annStatusText = status.summary
                    if status.blocks > 0,
                       !self.confirmANNIndexRebuild(status, target: .dense) {
                        self.isBuildingANN = false
                        self.statusText = L("就绪")
                        self.appendLog("[rag] 已取消索引构建")
                        self.scheduleIdleUnload()
                        return
                    }
                }
                self.performANNIndexBuild(agent: agent, target: target)
            }
        }
        maintenanceTasks.register(MaintenanceKey.annPrepare, task)
    }

    /// 用户确认后真正启动构建：进度写状态栏，逐块日志由引擎按 10s 限流输出。
    private func performANNIndexBuild(agent: Agent, target: ObjectIdentifier) {
        guard !isSyncing, !isDeduplicating, !isModelLoading, !isRunning, !isWarmingUp else {
            isBuildingANN = false
            showInfoAlert(title: L("暂不能构建索引"), message: L("当前有任务正在进行，请稍后再试。"))
            // 读取状态阶段已取消空闲计时；拒绝执行后恢复闲时摘要调度。
            scheduleIdleUnload()
            return
        }
        let label = L("二值 ANN 与主向量 ANN 索引")
        cancelIdleUnload()
        isBuildingANN = true
        statusText = L("正在构建二值 ANN 与主向量 ANN 索引…")
        appendLog("[rag] 开始构建\(label)：分块 IVF，块内 k-means + 量化；"
            + L("构建期间知识检索与状态查询不受影响"))
        let task = Task.detached(priority: .utility) { [weak self] in
            // 确认重建弹窗可能停留很久；真正开跑前再等摘要退出并校验目标
            // Agent，防止旧引擎在配置切换后继续写同一份索引。
            await self?.stopSummaryIdleSession()
            let stillValid: Bool = await MainActor.run { [weak self] in
                guard let self, self.isBuildingANN,
                      let current = self.agent,
                      ObjectIdentifier(current) == target else { return false }
                return true
            }
            guard stillValid else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isBuildingANN = false
                    if !self.isRunning, !self.isSyncing, !self.isDeduplicating,
                       !self.isModelLoading, !self.isWarmingUp {
                        self.statusText = L("就绪")
                    }
                    self.scheduleIdleUnload()
                }
                return
            }
            let result = agent.ragEngine.buildANNIndex(
                progress: { update in
                    Task { @MainActor [weak self] in
                        guard let self, self.isBuildingANN else { return }
                        self.statusText = update.message
                    }
                },
                log: { line in
                    Task { @MainActor [weak self] in self?.appendLog(line) }
                },
                targets: [.binary, .dense])
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isBuildingANN = false
                if let current = self.agent, ObjectIdentifier(current) == target {
                    self.refreshRAGStatus()
                }
                switch result {
                case .none:
                    self.appendLog("RAG: \(label)构建未执行（被拒绝或失败，详见日志）")
                    self.statusText = L("\(label)构建失败")
                    self.showInfoAlert(
                        title: L("\(label)构建失败"),
                        message: L("构建未执行或被中断，详情见日志。已写完的块会保留，可再次构建从断点续建。"))
                case .some(let build):
                    self.appendLog("RAG: \(label)构建结束 — \(build.summary)")
                    self.statusText = build.cancelled ? L("\(label)构建已停止") : L("\(label)构建完成")
                    self.showInfoAlert(
                        title: build.cancelled ? L("\(label)构建已停止") : L("\(label)构建完成"),
                        message: build.summary + (build.cancelled ? L("。已写完的块会保留，可再次构建续建。") : "。"))
                }
                self.scheduleIdleUnload()
            }
        }
        maintenanceTasks.register(MaintenanceKey.annBuild, task)
    }

    /// 停止 ANN 索引构建。已写完的块保留，下次构建从断点（rowid 水位）继续。
    func stopANNIndexBuild() {
        guard isBuildingANN else { return }
        statusText = L("正在停止 ANN 索引构建…")
        appendLog("用户请求停止 ANN 索引构建")
        // 引擎在每个块之间检查取消标志，块内不中断，保证已落盘数据一致。
        agent?.ragEngine.cancel()
    }

    // MARK: 检索阅读模式（ColBERT）

    /// 点击「构建/续建向量索引」：为检索阅读模式的 ColBERT 大分片库构建 ANN 索引。
    func requestColbertANNBuild() {
        guard let agent else {
            showInfoAlert(title: L("极速检索模式"), message: L("RAG 尚未就绪，请先应用配置。"))
            return
        }
        guard agent.ragEngine.config.colbertReaderEnabled else {
            showInfoAlert(title: L("极速检索模式"),
                          message: L("当前未启用极速检索模式。请在 RAG 模式配置中选择「极速检索模式」并应用配置后再构建索引。"))
            return
        }
        if isSyncing || isBuildingANN || isBuildingKG || isBuildingWiki || isBuildingColbertANN
            || isDeduplicating || isResolvingEntities || isRunning
            || isModelLoading || isWarmingUp {
            showInfoAlert(title: L("暂不能构建向量索引"),
                          message: L("知识同步、其它索引任务或对话正在进行，请稍后再试。"))
            return
        }
        isBuildingColbertANN = true
        colbertIndexSummary = L("构建中…")
        colbertANNCancelFlag.set(false)
        let target = ObjectIdentifier(agent)
        let cancelledCheck = { [colbertANNCancelFlag] in colbertANNCancelFlag.isCancelled }
        let task = Task.detached(priority: .utility) { [weak self] in
            let result: Result<String, Error>
            do {
                let summary = try await agent.ragEngine
                    .buildColbertANN(shouldCancel: cancelledCheck)
                result = .success(summary)
            } catch {
                result = .failure(error)
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                // agent 已被重建（构建期间用户重新应用配置）：构建结果作废，
                // 但必须复位状态，否则按钮永久禁用、摘要永远「构建中…」。
                guard let current = self.agent, ObjectIdentifier(current) == target else {
                    self.isBuildingColbertANN = false
                    self.colbertIndexSummary = ""
                    return
                }
                switch result {
                case .success(let summary):
                    self.colbertIndexSummary = summary
                case .failure(let error) where error is CancellationError:
                    // 用户主动停止：已写块保留，摘要标注可续建。
                    self.colbertIndexSummary = L("已停止（已写块保留，可续建）")
                case .failure(let error):
                    self.colbertIndexSummary = L("失败：\(error.localizedDescription)")
                }
                self.isBuildingColbertANN = false
            }
        }
        colbertANNBuildTask = task
        maintenanceTasks.register(MaintenanceKey.colbertANN, task)
    }

    /// 停止 ColBERT ANN 索引构建：块间生效，已写块保留，下次从水位续建。
    func stopColbertANNBuild() {
        guard isBuildingColbertANN else { return }
        statusText = L("正在停止检索阅读 ANN 索引构建…")
        appendLog("用户请求停止检索阅读 ANN 索引构建")
        colbertANNCancelFlag.set(true)
        colbertANNBuildTask?.cancel()
    }

    /// 同步指定知识分区（多分区）：用该分区独立的 engine 做全链路同步。
    func syncZone(zoneID: String) {
        guard let agent else { return }
        guard let engine = agent.zoneEngines[zoneID] else {
            appendLog("[rag] 知识分区同步失败：找不到分区 \(zoneID) 的引擎，请重新应用配置")
            statusText = L("分区引擎未就绪，请重新应用配置")
            return
        }
        guard !isSyncing, !isDeduplicating, !isBuildingColbertANN else { return }
        if blockForMissingModels(L("知识分区同步")) { return }
        let zoneName = agent.config.knowledgeZones.first { $0.id == zoneID }?.name ?? zoneID
        isSyncing = true
        isStoppingSync = false
        syncGeneration += 1
        let generation = syncGeneration
        statusText = L("同步知识分区「\(zoneName)」…")
        zoneSyncStatusText = L("准备同步（\(engine.knowledgeBase)）…")
        appendLog("[rag] 开始同步知识分区「\(zoneName)」，源目录：\(engine.knowledgeBase)")
        cancelIdleUnload()
        // 与主库同步一致：分区大库同步前卸载本地 LLM/OCR 权重，避免 OCR/embedding
        // 与常驻 KV 争用 MLX 统一内存导致 OOM；结束后按同步前状态恢复并预热。
        let restoreMain = mainModelLoaded || agent.llm is PreloadableLLMService
        let restoreAux = config.auxEnabled
            && (auxModelLoaded || agent.auxLLM is PreloadableLLMService)
        Task { await self.stopSummaryIdleSession() }
        suspendModelsForSync()
        zoneSyncEngineID = zoneID
        let task = Task.detached(priority: .utility) { [weak self] in
            let stats = await engine.ingest(force: false) { current, total, file in
                Task { @MainActor [weak self] in
                    guard let self, self.syncGeneration == generation else { return }
                    let text = L("分区「\(zoneName)」同步 \(current)/\(total) \(file)")
                    self.statusText = text
                    self.zoneSyncStatusText = text
                }
            } log: { line in
                Task { @MainActor [weak self] in self?.appendLog(line) }
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.zoneSyncTask = nil
                self.zoneSyncEngineID = nil
                // 即使 generation 已变（被新配置/新同步取代）也要复位 UI 状态，
                // 否则按钮会永久停在「同步中」。
                guard self.syncGeneration == generation else {
                    self.isSyncing = false
                    self.zoneSyncStatusText = ""
                    return
                }
                self.isSyncing = false
                let cancelled = stats.cancelled
                let doneText = cancelled
                    ? L("分区「\(zoneName)」同步已停止")
                    : L("分区「\(zoneName)」同步完成：\(stats.processed) 文件 / \(stats.chunks) 切片")
                self.statusText = doneText
                self.zoneSyncStatusText = doneText
                self.appendLog("[rag] 分区「\(zoneName)」\(cancelled ? "同步已停止" : "同步完成")："
                    + L("\(stats.processed) 文件，\(stats.chunks) 切片，错误 \(stats.errors.count)"))
                Task { await self.resumeModelsAfterSync(main: restoreMain, aux: restoreAux) }
                self.refreshRAGStatus()
                self.scheduleIdleUnload()
            }
        }
        zoneSyncTask = task
        maintenanceTasks.register(MaintenanceKey.zoneSync, task)
    }

    /// 一键同步所有启用的知识分区：统一卸载一次模型，串行同步各分区（避免
    /// embedding/OCR 争抢），全部完成后统一恢复一次，避免每分区都重载预热。
    /// 单分区（未配置多分区）时退回原有单库同步路径。
    func syncAllKnowledge(force: Bool) {
        let zones = config.knowledgeZones.filter { $0.enabled }
        guard zones.count > 1, let agent else {
            syncKnowledgeBase(force: force)
            return
        }
        guard !isSyncing, !isDeduplicating, !isBuildingColbertANN else { return }
        if blockForMissingModels(L("知识库同步")) { return }
        if isRunning {
            appendLog("[rag] 对话进行中，跳过本次同步")
            return
        }
        let engines = zones.compactMap { zone -> (zone: KnowledgeZone, engine: RAGEngine)? in
            guard let e = agent.zoneEngines[zone.id] else { return nil }
            return (zone, e)
        }
        guard !engines.isEmpty else {
            statusText = L("知识分区引擎未就绪，请重新应用配置")
            return
        }
        isSyncing = true
        isStoppingSync = false
        syncGeneration += 1
        let generation = syncGeneration
        cancelIdleUnload()
        let restoreMain = mainModelLoaded || agent.llm is PreloadableLLMService
        let restoreAux = config.auxEnabled
            && (auxModelLoaded || agent.auxLLM is PreloadableLLMService)
        Task { await self.stopSummaryIdleSession() }
        suspendModelsForSync()
        statusText = L("同步 \(engines.count) 个知识分区…")
        zoneSyncStatusText = L("准备同步 \(engines.count) 个知识分区…")
        appendLog("[rag] 一键同步开始：共 \(engines.count) 个知识分区（\(engines.map(\.zone.name).joined(separator: "、"))）")
        let task = Task.detached(priority: .utility) { [weak self] in
            var totalProcessed = 0
            var totalChunks = 0
            var allErrors: [String] = []
            var anyCancelled = false
            for (index, item) in engines.enumerated() {
                if Task.isCancelled { anyCancelled = true; break }
                let zoneName = item.zone.name
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.zoneSyncEngineID = item.zone.id
                    self.zoneSyncStatusText = "[\(index + 1)/\(engines.count)] 分区「\(zoneName)」准备中…"
                    self.statusText = L("同步分区 \(index + 1)/\(engines.count)：\(zoneName)")
                }
                let stats = await item.engine.ingest(force: force) { current, total, file in
                    Task { @MainActor [weak self] in
                        guard let self, self.syncGeneration == generation else { return }
                        let text = "[\(index + 1)/\(engines.count)] 分区「\(zoneName)」同步 \(current)/\(total) \(file)"
                        self.statusText = text
                        self.zoneSyncStatusText = text
                    }
                } log: { line in
                    Task { @MainActor [weak self] in self?.appendLog(line) }
                }
                totalProcessed += stats.processed
                totalChunks += stats.chunks
                allErrors += stats.errors
                if stats.cancelled { anyCancelled = true }
                AgentLog.info("[rag] 分区「\(zoneName)」同步结束：\(stats.processed) 文件 / \(stats.chunks) 切片")
                if stats.cancelled || Task.isCancelled { anyCancelled = true; break }
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.zoneSyncEngineID = nil
                self.zoneSyncTask = nil
                guard self.syncGeneration == generation else {
                    self.isSyncing = false
                    self.zoneSyncStatusText = ""
                    return
                }
                self.isSyncing = false
                let doneText = anyCancelled
                    ? L("知识分区同步已停止（\(totalProcessed) 文件 / \(totalChunks) 切片）")
                    : L("全部 \(engines.count) 个知识分区同步完成：\(totalProcessed) 文件 / \(totalChunks) 切片")
                self.statusText = doneText
                self.zoneSyncStatusText = doneText
                self.appendLog("[rag] \(doneText)；错误 \(allErrors.count)")
                Task { await self.resumeModelsAfterSync(main: restoreMain, aux: restoreAux) }
                self.refreshRAGStatus()
                self.scheduleIdleUnload()
            }
        }
        zoneSyncTask = task
        maintenanceTasks.register(MaintenanceKey.zoneSync, task)
    }

    /// 对指定源目录的知识分区做向量去重。
    func dedupeZone(source: String) {
        guard let agent, !isDeduplicating, !isSyncing else { return }
        let zone = agent.config.knowledgeZones.first { $0.source == source }
        let engine = zone.flatMap { agent.zoneEngines[$0.id] } ?? agent.ragEngine
        isDeduplicating = true
        statusText = L("知识分区向量去重中…")
        let task = Task.detached(priority: .utility) { [weak self] in
            let stats = try? engine.deduplicateVectors()
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isDeduplicating = false
                self.statusText = L("向量去重完成：清理 \(stats?.removedChunks ?? 0) 个重复切片")
                self.refreshRAGStatus()
            }
        }
        maintenanceTasks.register(MaintenanceKey.zoneDedupe, task)
    }

    /// 手动补做当前模式的向量/编码：入队缺失项并启动后台回填。
    /// 期间显示忙碌态，后台回填跑完（或超时）后刷新完备状态。
    func requestVectorBackfill() {
        guard let agent, !isBackfillingVectors, !isSyncing else { return }
        isBackfillingVectors = true
        statusText = L("正在补做向量…")
        appendLog("[backfill] 用户手动触发向量补做")
        let targetID = ObjectIdentifier(agent)
        // 主引擎 + 全部知识分区引擎一起补做：分区引擎的 pending 不会被
        // 启动/同步路径自动覆盖，只补主引擎会让分区长期缺向量。
        let engines = ([agent.ragEngine]
            + agent.zoneEngines.values.filter { $0 !== agent.ragEngine })
        let task = Task.detached(priority: .utility) { [weak self] in
            let enqueued = engines.reduce(0) { $0 + $1.requestVectorBackfill() }
            // 等后台回填告一段落（最多 ~90 秒），期间定期刷新状态文本。
            for i in 0..<30 {
                try? await Task.sleep(nanoseconds: 3_000_000_000)
                if Task.isCancelled { break }
                // 每轮回主线程刷新完备状态文本，用户能看到待补做数递减。
                if i % 2 == 0 {
                    await MainActor.run { [weak self] in self?.refreshRAGStatus() }
                }
                if engines.allSatisfy({ !$0.backfillStatus().running }) { break }
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isBackfillingVectors = false
                guard let current = self.agent, ObjectIdentifier(current) == targetID else { return }
                self.statusText = enqueued > 0
                    ? L("向量补做已启动（新入队 \(enqueued) 条），后台进行中")
                    : L("向量补做已触发，后台进行中")
                self.appendLog("[backfill] 手动补做触发完成（新入队 \(enqueued) 条）")
                self.refreshRAGStatus()
            }
        }
        maintenanceTasks.register(MaintenanceKey.backfill, task)
    }

    // MARK: 知识图谱

    /// 对主引擎与全部知识分区引擎触发后台回填（幂等）。启动/预热续做用：
    /// 只 kick 主引擎会让分区库中断遗留的 pending 永远无人处理。
    private func kickAllRAGBackfills() {
        guard let agent else { return }
        agent.ragEngine.kickBackfill()
        for engine in agent.zoneEngines.values where engine !== agent.ragEngine {
            engine.kickBackfill()
        }
    }

    private var kgBuildTask: Task<Void, Never>?
    /// 主模型兜底抽图的提示只弹一次，避免增量抽取反复打扰。
    private var kgMainFallbackAlertShown = false
    /// wiki 构建任务句柄。
    private var wikiBuildTask: Task<Void, Never>?
    /// 主模型兜底建 wiki 的提示只弹一次。
    private var wikiMainFallbackAlertShown = false

    /// 辅助模型不可用、改用主模型建 wiki 时的用户提示（每个 AppModel 生命周期一次）。
    private func showWikiMainFallbackNotice() {
        guard !wikiMainFallbackAlertShown else { return }
        wikiMainFallbackAlertShown = true
        appendLog("[wiki] 辅助模型不可用，将使用主模型 isolated 模式构建知识 Wiki")
        showInfoAlert(
            title: L("辅助模型不可用"),
            message: L("将使用主模型构建知识 Wiki，构建期间系统响应会变慢，敬请谅解。"))
    }

    /// 刷新 wiki 词条数（后台查询，供 wiki 配置块展示）。
    func refreshWikiPageCount() {
        guard let agent else { return }
        let engine = agent.ragEngine
        Task.detached(priority: .utility) { [weak self] in
            let count = engine.wikiPageCount()
            let summary = Self.wikiReportSummaryLine(wikiDirectory: engine.wikiDirectory)
            await MainActor.run { [weak self] in
                self?.wikiPageCount = count
                self?.wikiReportSummary = summary
            }
        }
    }

    /// 读取构建报告并整理成一行摘要（无报告/解析失败返回 nil）。质检辅助：
    /// 护栏计数与质检结论在设置页直接可见，不必翻日志。nonisolated：后台
    /// 刷新线程直接调用，文件 IO 不需要主线程。
    nonisolated static func wikiReportSummaryLine(wikiDirectory: String) -> String? {
        let path = (wikiDirectory as NSString).appendingPathComponent("build-report.json")
        guard let data = FileManager.default.contents(atPath: path),
              let report = try? JSONDecoder().decode(WikiBuildReport.self, from: data) else {
            return nil
        }
        var parts = ["词条 \(report.indexPages)"]
        if report.batches > 0 { parts.append("批次 \(report.batches)") }
        if report.failedBatches > 0 { parts.append("失败批 \(report.failedBatches)") }
        if report.mergesApplied > 0 { parts.append("归并 \(report.mergesApplied)") }
        if report.skippedShells > 0 { parts.append("拒写空壳 \(report.skippedShells)") }
        if report.truncatedBatches > 0 { parts.append("截断丢尾 \(report.truncatedBatches)") }
        if (report.duplicateEmissions ?? 0) > 0 {
            parts.append("拒写复写 \(report.duplicateEmissions ?? 0)")
        }
        if let v = report.verify, v.sampledPages > 0 {
            parts.append("质检 \(v.verifiedPages)/\(v.sampledPages) 页："
                + "通过 \(v.passPages)，疑点 \(v.issuePages)")
            if let repaired = v.repairedPages, repaired > 0 {
                parts.append("修复 \(repaired) 页")
            }
        }
        return parts.joined(separator: " · ")
    }

    /// 辅助模型不可用、改用主模型抽图时的用户提示（每个 Agent 生命周期一次）。
    private func showKnowledgeGraphMainFallbackNotice() {
        guard !kgMainFallbackAlertShown else { return }
        kgMainFallbackAlertShown = true
        appendLog("[kg] 辅助模型不可用，将使用主模型进行知识图谱抽取")
        showInfoAlert(
            title: L("辅助模型不可用"),
            message: L("将使用主模型进行知识图谱抽取，抽取期间系统响应会变慢，敬请谅解。"))
    }

    /// 刷新知识图谱构建状态（不加载模型，直接查 SQLite）。
    func refreshKnowledgeGraphStatus() {
        guard let agent else {
            knowledgeGraphBuilt = false
            knowledgeGraphEntityCount = 0
            knowledgeGraphRelationCount = 0
            return
        }
        let status = agent.ragEngine.knowledgeGraphStatus()
        knowledgeGraphBuilt = status.built
        knowledgeGraphEntityCount = status.entities
        knowledgeGraphRelationCount = status.relationships
    }

    /// 点击「构建知识图谱」：后台用辅助模型在已完成切片上抽取实体/关系。
    func requestKnowledgeGraphBuild() {
        guard let agent else {
            showInfoAlert(title: L("知识图谱"), message: L("RAG 尚未就绪，请先在知识同步配置中应用配置。"))
            return
        }
        if isSyncing {
            showInfoAlert(title: L("暂不能构建知识图谱"), message: L("知识同步正在进行，请等同步结束后再试。"))
            return
        }
        if isBuildingKG {
            showInfoAlert(title: L("知识图谱构建中"), message: L("正在后台构建知识图谱，请稍候。"))
            return
        }
        if isBuildingANN || isDeduplicating || isBuildingWiki {
            showInfoAlert(title: L("暂不能构建知识图谱"), message: L("向量索引/去重任务正在进行，请稍后再试。"))
            return
        }
        if isModelLoading || isWarmingUp {
            showInfoAlert(title: L("暂不能构建知识图谱"), message: L("模型正在加载或预热，请稍后再试。"))
            return
        }
        if isRunning {
            showInfoAlert(title: L("暂不能构建知识图谱"), message: L("对话正在生成，请等本轮结束后再试。"))
            return
        }
        if agent.auxLLM == nil, agent.llm is UnloadedLLMService {
            showInfoAlert(title: L("暂不能构建知识图谱"),
                          message: L("辅助模型不可用，主模型也尚未加载，请先加载主模型后再试。"))
            return
        }
        cancelIdleUnload()
        isBuildingKG = true
        statusText = L("正在构建知识图谱…")
        let target = ObjectIdentifier(agent)
        let task = Task.detached(priority: .utility) { [weak self] in
            await self?.stopSummaryIdleSession()
            let stillValid: Bool = await MainActor.run { [weak self] in
                guard let self, self.isBuildingKG, let current = self.agent,
                      ObjectIdentifier(current) == target else { return false }
                return true
            }
            guard stillValid else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isBuildingKG = false
                    if !self.isRunning, !self.isSyncing, !self.isDeduplicating,
                       !self.isBuildingANN, !self.isModelLoading, !self.isWarmingUp {
                        self.statusText = L("就绪")
                    }
                    self.scheduleIdleUnload()
                }
                return
            }
            // 聚合所有挂载分区 + 极速模式 colbert.db 的切片，统一抽取到一张图谱。
            let sourceChunks = agent.allZonesKnowledgeGraphSourceChunks()
            let stats = await agent.ragEngine.buildKnowledgeGraph(
                auxLLM: agent.auxLLM,
                progress: { current, total, message in
                    Task { @MainActor [weak self] in
                        guard let self, self.isBuildingKG else { return }
                        self.statusText = total > 0 ? "\(message) \(current)/\(total)" : message
                    }
                },
                log: { line in
                    Task { @MainActor [weak self] in self?.appendLog(line) }
                },
                extraChunkRefs: sourceChunks)
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isBuildingKG = false
                if let current = self.agent, ObjectIdentifier(current) == target {
                    self.refreshKnowledgeGraphStatus()
                    self.refreshRAGStatus()
                }
                self.appendLog("[kg] 知识图谱构建完成：实体 \(stats.entities)、关系 \(stats.relationships)"
                    + L("（处理切片 \(stats.chunksProcessed)，失败 \(stats.failedChunks)）"))
                self.statusText = L("知识图谱构建完成")
                self.scheduleIdleUnload()
            }
        }
        kgBuildTask = task
        maintenanceTasks.register(MaintenanceKey.kgBuild, task)
    }

    /// 停止知识图谱构建。
    func stopKnowledgeGraphBuild() {
        guard isBuildingKG else { return }
        statusText = L("正在停止知识图谱构建…")
        appendLog("用户请求停止知识图谱构建")
        kgBuildTask?.cancel()
    }

    /// 点击「构建知识 Wiki」：后台用辅助模型（不可用时主模型 isolated 兜底）
    /// 把已完成切片蒸馏成 markdown 词条页并重建 FTS5 索引。
    func requestWikiBuild() {
        guard let agent else {
            showInfoAlert(title: L("知识 Wiki"), message: L("RAG 尚未就绪，请先在知识同步配置中应用配置。"))
            return
        }
        if isSyncing {
            showInfoAlert(title: L("暂不能构建知识 Wiki"), message: L("知识同步正在进行，请等同步结束后再试。"))
            return
        }
        if isBuildingWiki {
            showInfoAlert(title: L("知识 Wiki 构建中"), message: L("正在后台构建知识 Wiki，请稍候。"))
            return
        }
        if isBuildingANN || isDeduplicating || isBuildingKG || isBuildingWiki {
            showInfoAlert(title: L("暂不能构建知识 Wiki"), message: L("其它维护任务正在进行，请稍后再试。"))
            return
        }
        if isModelLoading || isWarmingUp {
            showInfoAlert(title: L("暂不能构建知识 Wiki"), message: L("模型正在加载或预热，请稍后再试。"))
            return
        }
        if isRunning {
            showInfoAlert(title: L("暂不能构建知识 Wiki"), message: L("对话正在生成，请等本轮结束后再试。"))
            return
        }
        if agent.auxLLM == nil, agent.llm is UnloadedLLMService {
            showInfoAlert(title: L("暂不能构建知识 Wiki"),
                          message: L("辅助模型不可用，主模型也尚未加载，请先加载主模型后再试。"))
            return
        }
        cancelIdleUnload()
        wikiBuildIsDreaming = false
        isBuildingWiki = true
        statusText = L("正在构建知识 Wiki…")
        // 手动构建保持原语义：点了按钮立刻返回，进度经 statusText 异步刷新。
        Task { await performWikiBuild(dreaming: false) }
    }

    /// Dreaming 空闲触发的后台构建入口（协调器轮询调用）。
    /// 条件把关在 dreamingEligible；这里再兜一层 isBuildingWiki 防并发。
    /// 完成后等待构建任务退出，协调器才进入下一轮判定（避免叠加两个构建）。
    private func dreamingWikiBuild() async {
        guard !isBuildingWiki else { return }
        cancelIdleUnload()
        // Dreaming 优先：RSI 周期若在跑，请求其在最近探针边界中断让路，
        // 并等待实际停下（上限 90s ≈ 一个探针的收尾时间，超时不死等）。
        // 构建期间 isBuildingWiki 挡住 RSI 重启，结束后 RSI 从检查点自然续跑。
        rsiCoordinator?.suspendForMaintenance()
        var waited = 0
        while rsiCoordinator?.isCycleRunning == true, waited < 90 {
            try? await Task.sleep(nanoseconds: 1_000_000_000)
            waited += 1
        }
        wikiBuildIsDreaming = true
        isBuildingWiki = true
        statusText = L("Dreaming：后台构建知识 Wiki…")
        await performWikiBuild(dreaming: true)
    }

    /// Dreaming 记账键：上次构建完成时的知识源指纹（跨启动持久）。
    private static let dreamingFingerprintKey = "wiki.dreaming.lastBuiltFingerprint"
    /// 两阶段：初稿已生成、等待空闲细化（待细化指纹）。初稿先让用户用上，
    /// 细化在后续空闲轮次进行，始终以「知识源指纹」对应同一批内容。
    private static let wikiRefinePendingKey = "wiki.dreaming.refinePendingFingerprint"
    /// Dreaming 质检抽检记账键与冷却：wiki 已是最新时定期随机抽检 + 修复，
    /// 让 wiki 质量持续提升；4 小时冷却防止空闲轮询频繁唤醒模型，
    /// 同时保证一天内多轮抽检逐步覆盖全库。
    private static let qualityPassLastRunKey = "wiki.qualityPass.lastRun"
    private static let qualityPassCooldownSeconds: TimeInterval = 4 * 3_600
    /// 质检抽检是否到期（上次完成后超过冷却期）。nonisolated：Dreaming 任务
    /// 在后台上下文里判断，不能要求主 actor。
    nonisolated private static func qualityPassDue() -> Bool {
        let last = UserDefaults.standard.double(forKey: qualityPassLastRunKey)
        return last == 0 || Date().timeIntervalSince1970 - last >= qualityPassCooldownSeconds
    }
    /// Dreaming 构建整批失败后的重试冷却：避免同一个确定性错误反复唤醒模型。
    private static let dreamingFailureCooldownSeconds: TimeInterval = 3_600

    /// Dreaming 触发条件（协调器每分钟轮询一次）：开关开启且处于 wiki 模式、
    /// 全套空闲（与 RSI 同款判定）、模型可用、距上次失败超过冷却、
    /// 且知识源指纹与上次构建完成时不一致（同步没变就不重跑）。
    private func dreamingEligible() -> Bool {
        guard config.wikiDreamingEnabled, config.ragMode == "wiki" else { return false }
        // 启动错峰：预热结束后 RSI/闲时摘要/Dreaming 同时被唤醒，大库启动期
        // 本就吃紧；首次触发推迟到启动 3 分钟后，避免与预热/扫描叠加抢占资源。
        guard Date().timeIntervalSince(launchedAt) >= 180 else { return false }
        guard let agent else { return false }
        guard isRSIIdle else { return false }
        guard agent.auxLLM != nil || mainModelLoaded else { return false }
        if let fail = dreamingLastFailureAt,
           Date().timeIntervalSince(fail) < Self.dreamingFailureCooldownSeconds {
            return false
        }
        let fingerprint = agent.allZonesWikiSourceFingerprint()
        let lastBuilt = UserDefaults.standard.string(forKey: Self.dreamingFingerprintKey)
        if fingerprint != lastBuilt {
            return true // 有新内容：先跑第一阶段快速初稿
        }
        // 热点按需提取：用户查询命中过、但尚未被热点 pass 处理的文档优先——
        // 即使知识源没变也唤醒，在空闲窗口只细化这批热点文件，确保常用文档
        // 效果最好（数据量大无法全量时也先保住热点）。
        if !agent.allZonesPendingWikiHotSources(limit: 1).isEmpty {
            return true
        }
        // 初稿已出但未细化：知识源没变也唤醒一次，做第二阶段切片细化，
        // 不影响用户使用（空闲窗口 + 批次边界可抢占）。
        if UserDefaults.standard.string(forKey: Self.wikiRefinePendingKey) == fingerprint {
            return true
        }
        // wiki 已是最新且已细化：质检抽检到期（随机抽样回验 + 修复）也唤醒。
        return agent.ragEngine.wikiPageCount() > 0 && Self.qualityPassDue()
    }

    /// 用户交互抢占 Dreaming 构建（手动构建不受影响）：立即取消，
    /// 构建循环在最近批次边界落盘退出，已完成部分保留。
    private func cancelDreamingWikiBuild() {
        guard wikiBuildIsDreaming, isBuildingWiki else { return }
        appendLog("[wiki] Dreaming 构建被用户交互抢占")
        wikiBuildTask?.cancel()
    }

    /// 按配置启用/停用 Dreaming 空闲后台构建（与 syncRSICoordinator 同节奏调用）。
    private func syncDreamingCoordinator() {
        let enabled = config.wikiDreamingEnabled && config.ragMode == "wiki"
        if enabled, dreamingCoordinator == nil {
            dreamingCoordinator = WikiDreamingCoordinator(
                isEligible: { [weak self] in await self?.dreamingEligible() ?? false },
                runBuild: { [weak self] in await self?.dreamingWikiBuild() },
                log: { [weak self] line in
                    Task { @MainActor [weak self] in self?.appendLog(line) }
                })
        }
        dreamingCoordinator?.sync(enabled: enabled)
    }

    /// 构建主体：requestWikiBuild（手动）与 Dreaming（空闲自动）共用。
    /// `dreaming` = 空闲后台触发：主模型兜底只记日志不弹窗（无人值守），
    /// 进度回调在批次边界检测用户活动/维护任务并抢占；结束后按结果记账
    /// （成功记指纹、整批失败记冷却、被抢占不记）；手动构建行为不变。
    private func performWikiBuild(dreaming: Bool) async {
        guard let agent else { return }
        let fingerprint = agent.allZonesWikiSourceFingerprint()
        let target = ObjectIdentifier(agent)
        let task = Task.detached(priority: .utility) { [weak self] in
            await self?.stopSummaryIdleSession()
            let stillValid: Bool = await MainActor.run { [weak self] in
                guard let self, self.isBuildingWiki, let current = self.agent,
                      ObjectIdentifier(current) == target else { return false }
                return true
            }
            guard stillValid else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isBuildingWiki = false
                    self.wikiBuildIsDreaming = false
                    if !self.isRunning, !self.isSyncing, !self.isDeduplicating,
                       !self.isBuildingANN, !self.isModelLoading, !self.isWarmingUp {
                        self.statusText = L("就绪")
                    }
                    self.scheduleIdleUnload()
                }
                return
            }
            // 主模型兜底提示：手动构建弹窗提醒一次；Dreaming 静默记日志（无人值守）。
            // 该闭包由引擎在构建协程（后台线程）回调，任何 @Published 写都必须
            // 显式 hop 回主线程，否则 objectWillChange 与 SwiftUI syncMain 互等死锁。
            await MainActor.run { [weak self] in
                self?.agent?.ragEngine.onMainModelFallback = { [weak self] in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        if dreaming {
                            self.appendLog("[wiki] Dreaming：辅助模型不可用，本次用主模型 isolated 兜底")
                        } else {
                            self.showWikiMainFallbackNotice()
                        }
                    }
                }
            }
            // wiki 已最新且无待细化项时：不重跑构建，改为定期质检抽检——
            // 随机抽样回验 + 疑点页修复，让 wiki 在无人值守下持续提升质量。
            // 有「初稿待细化」时不走这里，留给下方第二阶段切片细化。
            let pendingHot = dreaming ? agent.allZonesPendingWikiHotSources(limit: 64) : []
            if fingerprint == UserDefaults.standard.string(forKey: Self.dreamingFingerprintKey),
               UserDefaults.standard.string(forKey: Self.wikiRefinePendingKey) != fingerprint,
               pendingHot.isEmpty {
                let due = Self.qualityPassDue()
                if due {
                    await MainActor.run { [weak self] in
                        self?.statusText = L("Dreaming：质检抽检中…")
                    }
                }
                var summary: WikiVerifySummary?
                if due {
                    // 切片与构建同源：多分区时补上其它分区的切片，否则来源原文
                    // 取不到、整批页面会被判「无法回验」。
                    summary = await agent.ragEngine.wikiQualityPass(
                        shouldCancel: { Task.isCancelled },
                        log: { line in
                            Task { @MainActor [weak self] in self?.appendLog(line) }
                        },
                        extraChunkRefs: agent.allZonesKnowledgeGraphSourceChunks())
                }
                let wasCancelled = Task.isCancelled
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isBuildingWiki = false
                    self.wikiBuildIsDreaming = false
                    if wasCancelled {
                        self.appendLog("[wiki] Dreaming 质检抽检被抢占，下次空闲继续")
                        self.statusText = L("Dreaming 质检抽检已中断")
                    } else if let summary {
                        // 只要这轮抽检真正跑过就记冷却：抽到 0 页（页面无来源、
                        // 切片为空）也必须记账，否则 dreamingNeeded 永远为真，
                        // 每次空闲轮询都会重新唤醒模型空转。
                        UserDefaults.standard.set(Date().timeIntervalSince1970,
                                                  forKey: Self.qualityPassLastRunKey)
                        if summary.sampledPages > 0 {
                            self.appendLog("[wiki] Dreaming 质检抽检完成："
                                + "\(summary.verifiedPages)/\(summary.sampledPages) 页"
                                + "（通过 \(summary.passPages)，疑点 \(summary.issuePages)，"
                                + "修复 \(summary.repairedPages ?? 0)）")
                            self.statusText = L("Dreaming 质检抽检完成")
                        } else {
                            self.appendLog("[wiki] Dreaming 质检抽检：没有可抽验的页面"
                                + "（词条缺少来源或无切片），本轮已记账，4h 后再试")
                            self.statusText = L("Dreaming 质检抽检无可抽验页面")
                        }
                    }
                    self.refreshWikiPageCount()
                    self.scheduleIdleUnload()
                }
                return
            }
            // 单次阶段构建：抽取成闭包，供手动两阶段（draft→refined）串行复用。
            // 聚合所有挂载分区 + 极速模式 colbert.db 的切片/摘要由各阶段自行取。
            let runStage: (WikiBuildStage, [String], String) async -> WikiBuildStats = { stage, hotSources, ckKey in
                let sourceChunks = stage == .refined ? agent.allZonesKnowledgeGraphSourceChunks() : []
                let draftChunks = stage == .draft ? agent.allZonesWikiDraftChunks() : []
                return await agent.ragEngine.buildKnowledgeWiki(
                    auxLLM: agent.auxLLM,
                    progress: { current, total, message in
                        Task { @MainActor [weak self] in
                            guard let self, self.isBuildingWiki else { return }
                            // Dreaming 抢占（批次边界）：检测到用户活动/维护任务
                            // 启动即取消；已完成批次已落盘，下次空闲重跑。手动
                            // 构建不抢占（用户主动等待），但仍尊重停止按钮取消。
                            if dreaming, self.isRunning || self.isSyncing || self.isDeduplicating
                                || self.isBuildingANN || self.isBuildingKG || self.isResolvingEntities
                                || self.isBuildingColbertANN || self.isModelLoading || self.isWarmingUp {
                                self.appendLog("[wiki] Dreaming：检测到用户活动/维护任务，批次边界停止构建")
                                self.wikiBuildTask?.cancel()
                                return
                            }
                            self.statusText = total > 0 ? "\(message) \(current)/\(total)" : message
                        }
                    },
                    log: { line in
                        Task { @MainActor [weak self] in self?.appendLog(line) }
                    },
                    extraChunkRefs: sourceChunks,
                    extraDocOutlines: agent.allZonesWikiDocOutlines(),
                    stage: stage,
                    extraDraftChunks: draftChunks,
                    sourceFingerprint: fingerprint,
                    hotSources: hotSources,
                    checkpointKey: ckKey)
            }

            // 两阶段执行 + 热点按需提取：
            // - 手动构建：先初稿再全切片细化，两步都在本次任务内完成。
            // - Dreaming：每轮只做一件事，优先级=新内容初稿 > 热点按需细化
            //   > 全量细化 > 质检；热点 pass 用独立检查点，只处理命中文档，
            //   快速且不干扰全量构建的断点。
            let stats: WikiBuildStats
            let stage: WikiBuildStage
            var isHotPass = false
            if dreaming {
                let lastBuilt = UserDefaults.standard.string(forKey: Self.dreamingFingerprintKey)
                let refinePending = UserDefaults.standard.string(forKey: Self.wikiRefinePendingKey)
                if fingerprint != lastBuilt {
                    stage = .draft
                    stats = await runStage(stage, [], "")
                } else if !pendingHot.isEmpty {
                    // 热点按需提取：只细化这批命中文档，独立 checkpoint。
                    await MainActor.run { [weak self] in
                        self?.statusText = L("Dreaming：优先细化 \(pendingHot.count) 个热点文档…")
                    }
                    isHotPass = true
                    stage = .refined
                    let hotStats = await runStage(stage, pendingHot, "hot")
                    // 未取消、且没有「整批失败」就记账：
                    // - 有批次且部分成功 → 本轮确实细化了热点；
                    // - batches==0（检查点命中，说明该热点集此前已成功处理完）
                    //   也要 mark，否则 pendingHot 永不清除、dreaming 反复空唤醒。
                    // 只有「整批全败」才保留 pending 供下次重试。
                    let allFailed = hotStats.batches > 0 && hotStats.failedBatches >= hotStats.batches
                    if !Task.isCancelled, !allFailed {
                        agent.markWikiHotExtracted(pendingHot)
                    }
                    stats = hotStats
                } else {
                    stage = .refined  // refinePending 或兜底
                    stats = await runStage(stage, [], "")
                }
            } else {
                await MainActor.run { [weak self] in
                    self?.appendLog("[wiki] 第一阶段：按文档摘要快速生成 wiki 初稿…")
                    self?.statusText = L("知识 Wiki 第一阶段：生成初稿…")
                }
                let draftStats = await runStage(.draft, [], "")
                await MainActor.run { [weak self] in
                    self?.appendLog("[wiki] 第一阶段完成：初稿 \(draftStats.pagesWritten) 词条"
                        + "（\(draftStats.batches) 批），开始第二阶段全切片细化…")
                    self?.statusText = L("知识 Wiki 第二阶段：全切片细化…")
                }
                // 第一阶段被取消则不进入细化（用户点了停止）。
                if Task.isCancelled {
                    stats = draftStats
                    stage = .draft
                } else {
                    let refinedStats = await runStage(.refined, [], "")
                    // 汇报以细化为准；初稿页数并入日志单独说明。
                    stats = refinedStats
                    stage = .refined
                }
            }
            // 被抢占与否在 detached 任务内部自检：Task.isCancelled 即本任务。
            let wasCancelled = Task.isCancelled
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isBuildingWiki = false
                self.wikiBuildIsDreaming = false
                if let current = self.agent, ObjectIdentifier(current) == target {
                    self.refreshRAGStatus()
                    self.refreshWikiPageCount()
                }
                if dreaming {
                    if wasCancelled {
                        self.appendLog("[wiki] Dreaming 构建已中断（已完成部分保留），下次空闲继续")
                        self.statusText = L("Dreaming 构建已中断")
                    } else if stats.batches == 0, stats.failedBatches > 0 {
                        self.dreamingLastFailureAt = Date()
                        self.appendLog("[wiki] Dreaming 构建全部批次失败，冷却 1 小时内不再自动重试")
                        self.statusText = L("Dreaming 构建失败")
                    } else if isHotPass {
                        // 热点 pass 是局部增量：只记日志，不动全局指纹/阶段记账。
                        self.appendLog("[wiki] Dreaming 热点提取完成："
                            + "细化 \(stats.pagesWritten) 个词条（\(stats.batches) 批，"
                            + "失败批 \(stats.failedBatches)）")
                        self.statusText = L("Dreaming 热点文档已细化")
                    } else {
                        UserDefaults.standard.set(fingerprint,
                                                  forKey: Self.dreamingFingerprintKey)
                        if stage == .draft {
                            // 初稿完成：记账待细化，下次空闲用全切片提升质量。
                            UserDefaults.standard.set(fingerprint,
                                                      forKey: Self.wikiRefinePendingKey)
                            if stats.batches == 0 {
                                // 还没有章节/全书摘要，初稿无输入：下次空闲直接
                                // 走全切片细化，保证用户仍有可用 wiki。
                                self.appendLog("[wiki] Dreaming 第一阶段跳过：尚无文档摘要，"
                                    + "下次空闲直接用全部切片细化")
                                self.statusText = L("Dreaming wiki 待细化")
                            } else {
                                self.appendLog("[wiki] Dreaming 第一阶段完成：wiki 初稿已可"
                                    + "使用（\(stats.pagesWritten) 词条 / \(stats.batches) 批），"
                                    + "将在空闲时按全部切片细化")
                                self.statusText = L("Dreaming wiki 初稿已就绪")
                            }
                        } else {
                            // 细化完成：清掉待细化标记，后续走质检抽检持续提升。
                            UserDefaults.standard.removeObject(forKey: Self.wikiRefinePendingKey)
                            self.appendLog("[wiki] Dreaming 第二阶段完成：全切片细化"
                                + "写入 \(stats.pagesWritten) 个词条"
                                + "（\(stats.batches) 批，失败批 \(stats.failedBatches)，"
                                + (stats.usedMainModelFallback ? "主模型兜底）" : "辅助模型）"))
                            self.statusText = L("Dreaming wiki 细化完成")
                        }
                    }
                } else if wasCancelled {
                    self.appendLog("[wiki] 知识 Wiki 构建已中断（已完成部分保留）")
                    self.statusText = L("知识 Wiki 构建已中断")
                } else {
                    // 手动两阶段全部完成：记账指纹并清掉待细化标记，避免下次
                    // 空闲 Dreaming 又对同一批内容重复细化。
                    UserDefaults.standard.set(fingerprint,
                                              forKey: Self.dreamingFingerprintKey)
                    UserDefaults.standard.removeObject(forKey: Self.wikiRefinePendingKey)
                    self.appendLog("[wiki] 知识 Wiki 构建完成（初稿 + 细化两阶段）："
                        + "写入 \(stats.pagesWritten) 个词条"
                        + "（\(stats.batches) 批，失败批 \(stats.failedBatches)，"
                        + (stats.usedMainModelFallback ? "主模型兜底）" : "辅助模型）"))
                    self.statusText = L("知识 Wiki 构建完成")
                }
                self.scheduleIdleUnload()
            }
        }
        wikiBuildTask = task
        maintenanceTasks.register(MaintenanceKey.wikiBuild, task)
        if dreaming {
            await task.value
        }
    }

    /// 停止知识 Wiki 构建。
    func stopWikiBuild() {
        guard isBuildingWiki else { return }
        statusText = L("正在停止知识 Wiki 构建…")
        appendLog("用户请求停止知识 Wiki 构建")
        wikiBuildIsDreaming = false
        wikiBuildTask?.cancel()
    }

    /// 点击「实体消歧」：用向量语义相似度对图谱内同指实体做进一步合并。
    /// 抽取/构建阶段只用字符全匹配，此方法用于事后收敛重复实体。
    func requestEntityResolution() {
        guard let agent else {
            showInfoAlert(title: L("实体消歧"), message: L("RAG 尚未就绪，请先在知识同步配置中应用配置。"))
            return
        }
        if isSyncing || isBuildingKG || isBuildingWiki || isDeduplicating || isBuildingANN {
            showInfoAlert(title: L("暂不能实体消歧"),
                          message: L("知识同步/图谱构建/去重/索引任务正在进行，请稍后再试。"))
            return
        }
        if isResolvingEntities {
            showInfoAlert(title: L("实体消歧进行中"), message: L("正在对图谱做向量语义合并，请稍候。"))
            return
        }
        guard agent.ragEngine.knowledgeGraphStatus().built else {
            showInfoAlert(title: L("暂不能实体消歧"),
                          message: L("请先构建知识图谱（抽取/构建阶段仅做字符全匹配）。"))
            return
        }
        cancelIdleUnload()
        isResolvingEntities = true
        statusText = L("正在对知识图谱做实体消歧…")
        let target = ObjectIdentifier(agent)
        let task = Task.detached(priority: .utility) { [weak self] in
            await self?.stopSummaryIdleSession()
            let stillValid: Bool = await MainActor.run { [weak self] in
                guard let self, self.isResolvingEntities,
                      let current = self.agent,
                      ObjectIdentifier(current) == target else { return false }
                return true
            }
            guard stillValid else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isResolvingEntities = false
                    self.scheduleIdleUnload()
                }
                return
            }
            do {
                let stats = try await agent.ragEngine
                    .resolveKnowledgeGraphDuplicates(threshold: 0.90)
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isResolvingEntities = false
                    self.refreshKnowledgeGraphStatus()
                    self.appendLog("[kg] 实体消歧完成：合并 \(stats.mergedGroups) 组、"
                        + L("删除 \(stats.removedEntities) 个实体（现存 \(stats.entities) 实体")
                        + L(" / \(stats.relationships) 关系）"))
                    self.statusText = L("实体消歧完成")
                    self.scheduleIdleUnload()
                }
            } catch {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isResolvingEntities = false
                    self.appendLog("[kg] 实体消歧失败: \(error.localizedDescription)")
                    self.showInfoAlert(title: L("实体消歧失败"), message: error.localizedDescription)
                    self.statusText = L("就绪")
                    self.scheduleIdleUnload()
                }
            }
        }
        maintenanceTasks.register(MaintenanceKey.entityResolution, task)
    }

    private func confirmANNIndexRebuild(_ status: ANNIndexStatus,
                                        target: RAGEngine.ANNIndexTarget) -> Bool {
        let label = target == .binary ? L("二值 ANN 索引") : L("ANN 索引")
        let alert = NSAlert()
        alert.messageText = L("确认重建\(label)")
        alert.informativeText = """
        当前索引：\(status.summary)。
        重建会先删除现有索引（含 \(status.indexedRows) 个已索引切片），再整库重新聚类写入；
        大库上这一步可能耗时数十分钟，期间知识检索仍可正常使用。
        """
        alert.alertStyle = .warning
        // 默认按钮是「取消」，避免误触长时间占用。
        alert.addButton(withTitle: L("取消"))
        alert.addButton(withTitle: L("重建"))
        NSApp.activate(ignoringOtherApps: true)
        return alert.runModal() == .alertSecondButtonReturn
    }

    /// 删除现有 ANN 索引，回到精确检索（不重跑构建）。
    func requestDropANNIndex() {
        guard let agent else {
            showInfoAlert(title: L("向量索引"), message: L("RAG 尚未就绪，请先在知识同步配置中应用配置。"))
            return
        }
        guard !isSyncing, !isBuildingANN, !isBuildingColbertANN, !isDeduplicating,
              !isRunning, !isModelLoading, !isWarmingUp else {
            showInfoAlert(title: L("暂不能删除索引"), message: L("当前有任务正在进行，请稍后再试。"))
            return
        }
        let target = ObjectIdentifier(agent)
        cancelIdleUnload()
        isBuildingANN = true
        statusText = L("正在删除向量索引…")
        appendLog("[rag] 开始删除 ANN 与二值 ANN 索引（删除后检索回退精确扫描）")
        let task = Task.detached(priority: .utility) { [weak self] in
            // 与构建/去重路径保持一致：先等摘要会话退出，再校验目标 Agent。
            await self?.stopSummaryIdleSession()
            let stillValid: Bool = await MainActor.run { [weak self] in
                guard let self, self.isBuildingANN,
                      let current = self.agent,
                      ObjectIdentifier(current) == target else { return false }
                return true
            }
            guard stillValid else {
                await MainActor.run { [weak self] in
                    guard let self else { return }
                    self.isBuildingANN = false
                    if !self.isRunning, !self.isSyncing, !self.isDeduplicating,
                       !self.isModelLoading, !self.isWarmingUp {
                        self.statusText = L("就绪")
                    }
                    self.scheduleIdleUnload()
                }
                return
            }
            let result: Result<Void, Error>
            do {
                try agent.ragEngine.dropANNIndex()
                result = .success(())
            } catch {
                result = .failure(error)
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.isBuildingANN = false
                if let current = self.agent, ObjectIdentifier(current) == target {
                    self.refreshRAGStatus()
                }
                switch result {
                case .success:
                    self.appendLog("RAG: ANN 与二值 ANN 索引已删除")
                    self.statusText = L("向量索引已删除")
                case .failure(let error):
                    self.appendLog("RAG: 删除向量索引失败 — \(error.localizedDescription)")
                    self.statusText = L("删除向量索引失败")
                    self.showInfoAlert(title: L("删除向量索引失败"),
                                       message: error.localizedDescription)
                }
                self.scheduleIdleUnload()
            }
        }
        maintenanceTasks.register(MaintenanceKey.annDrop, task)
    }

    private func showInfoAlert(title: String, message: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: L("好"))
        NSApp.activate(ignoringOtherApps: true)
        alert.runModal()
    }

    // MARK: 向量库重建

    /// 点击「重建向量库」：按当前元素类型/Matryoshka 配置重建向量表，
    /// 清空旧切片与 ANN 索引后立即全量重新同步。
    func requestVectorRebuild() {
        guard let agent else {
            showInfoAlert(title: L("重建向量库"),
                          message: L("RAG 尚未就绪，请先在知识同步配置中应用配置。"))
            return
        }
        if isSyncing {
            showInfoAlert(title: L("暂不能重建向量库"),
                          message: L("知识同步/重建正在进行，请等结束后再试。"))
            return
        }
        if isDeduplicating || isBuildingANN {
            showInfoAlert(title: L("暂不能重建向量库"),
                          message: L("向量去重或 ANN 索引维护正在进行，请稍后再试。"))
            return
        }
        if isModelLoading || isWarmingUp {
            showInfoAlert(title: L("暂不能重建向量库"), message: L("模型正在加载或预热，请稍后再试。"))
            return
        }
        if isRunning {
            showInfoAlert(title: L("暂不能重建向量库"), message: L("对话正在生成，请等本轮结束后再试。"))
            return
        }
        guard confirmVectorRebuild() else { return }
        cancelIdleUnload()
        isSyncing = true
        isStoppingSync = false
        syncGeneration += 1
        statusText = L("正在重建向量库…")
        appendLog("[rag] 用户确认重建向量库：元素类型 \(config.ragVectorElementType.rawValue)"
            + L("，Matryoshka \(config.ragMatryoshka.rawValue) \(config.ragMatryoshkaDim) 维"))
        startIngest(agent: agent, force: true, restore: nil,
                    generation: syncGeneration, rebuildVector: true)
    }

    private func confirmVectorRebuild() -> Bool {
        let type = config.ragVectorElementType
        let mrl = config.ragMatryoshka == .off
            ? L("关闭")
            : L("\(config.ragMatryoshkaDim) 维（\(config.ragMatryoshka.rawValue)）")
        let alert = NSAlert()
        alert.messageText = L("确认重建向量库")
        alert.informativeText = """
        将按当前配置重建向量表：元素类型 \(type.rawValue)，Matryoshka \(mrl)。
        旧切片、全文索引、文档缓存与 ANN 索引会被清空，随后全量重新解析并 embedding；
        千万级切片的大库可能耗时数小时，可随时点「停止同步」中断，下次从头继续。
        知识库原始文件不会被删除。
        """
        alert.alertStyle = .warning
        // 默认按钮是「取消」，避免误触长时间占用。
        alert.addButton(withTitle: L("取消"))
        alert.addButton(withTitle: L("重建"))
        NSApp.activate(ignoringOtherApps: true)
        return alert.runModal() == .alertSecondButtonReturn
    }

    func syncKnowledgeBase(force: Bool) {
        let restore = pendingSyncRestore
        pendingSyncRestore = nil
        guard let agent, !isSyncing, !isDeduplicating, !isBuildingANN,
              !isBuildingColbertANN else { return }
        if blockForMissingModels(L("知识库同步")) { return }
        cancelIdleUnload()
        if isRunning {
            appendLog("[rag] 对话进行中，跳过本次同步")
            if let restore, restore.main || restore.aux {
                Task { await resumeModelsAfterSync(main: restore.main, aux: restore.aux) }
            }
            return
        }
        // 同步已被接受：立即进入同步态，按钮马上锁定（「同步知识」变灰、
        // 「停止同步」可用），不存在模型加载等待/卸载期间的空窗。
        isSyncing = true
        isStoppingSync = false
        syncGeneration += 1
        statusText = force ? L("强制同步知识库…") : L("同步知识库…")

        // 启动加载/预热是短暂状态：等它结束再按「先卸载、后同步」执行。
        // 不要直接丢弃用户点击。最多等 5 分钟，避免异常卡死时无限挂起。
        if isModelLoading || isWarmingUp {
            appendLog("[rag] 模型正在加载/预热，完成后自动开始同步")
            pendingSyncRestore = restore
            let generation = syncGeneration
            Task { @MainActor [weak self] in
                for _ in 0..<3_000 {
                    guard let self else { return }
                    if !self.isModelLoading && !self.isWarmingUp { break }
                    // 等待期间用户点了「停止同步」：放弃本次同步。
                    if self.isStoppingSync { break }
                    try? await Task.sleep(nanoseconds: 100_000_000)
                }
                guard let self else { return }
                self.pendingSyncRestore = nil
                guard self.syncGeneration == generation else { return }
                guard !self.isStoppingSync else {
                    self.appendLog("[rag] 同步已在模型就绪前被停止")
                    self.isSyncing = false
                    self.isStoppingSync = false
                    self.syncTask = nil
                    if let restore, restore.main || restore.aux {
                        Task { await self.resumeModelsAfterSync(main: restore.main, aux: restore.aux) }
                    }
                    // 本次同步在开始前就被取消，模型可能无需恢复；仍要重新
                    // 计时，否则闲时摘要要等到下一次前台活动才会恢复。
                    self.scheduleIdleUnload()
                    return
                }
                if self.isModelLoading || self.isWarmingUp {
                    self.appendLog("[rag] 模型加载/预热仍未结束，取消本次同步")
                    self.isSyncing = false
                    self.isStoppingSync = false
                    self.syncTask = nil
                    if let restore, restore.main || restore.aux {
                        Task { await self.resumeModelsAfterSync(main: restore.main, aux: restore.aux) }
                    }
                    // 同上：同步未真正开始也不能让空闲计时永久停摆。
                    self.scheduleIdleUnload()
                    return
                }
                self.startIngest(agent: agent, force: force,
                                 restore: restore, generation: generation)
            }
            return
        }
        startIngest(agent: agent, force: force, restore: restore, generation: syncGeneration)
    }

    /// 已处于同步态（isSyncing == true）：卸载本地模型并启动 ingest 任务。
    /// `rebuildVector` 为 true 时先按当前配置重建向量表，再执行全量同步。
    private func startIngest(agent: Agent, force: Bool,
                             restore: (main: Bool, aux: Bool)?, generation: Int,
                             rebuildVector: Bool = false) {
        // applyConfig 后的同步：模型尚未加载，按应用配置前的状态在同步结束后恢复。
        let wasMain = restore?.main ?? mainModelLoaded
        // 同步结束后的恢复也必须看当前开关：关闭时即使旧状态是已加载也不恢复。
        let wasAux = (restore?.aux ?? auxModelLoaded) && config.auxEnabled
        let modelNote = config.auxEnabled ? L("主/辅助模型") : L("主模型（辅助模型未启用）")
        if rebuildVector {
            appendLog("[rag] 重建向量库：先卸载\(modelNote)，按当前元素类型/Matryoshka 配置重建后全量同步")
        } else {
            appendLog("[rag] 同步开始：先卸载\(modelNote)，结束后重新加载并预热主模型")
        }
        statusText = rebuildVector ? L("正在重建向量库…") : (force ? L("强制同步知识库…") : L("同步知识库…"))
        let syncGen = generation
        let task = Task.detached(priority: .userInitiated) { [weak self, weak agent] in
            guard let agent else {
                await MainActor.run { [weak self] in
                    guard let self, self.syncGeneration == syncGen else { return }
                    self.isSyncing = false
                    self.isStoppingSync = false
                    self.syncTask = nil
                }
                return
            }
            // 先等闲时摘要会话退出并释放辅助模型，再卸载本地模型：
            // 避免「同步卸载」与摘要的在途生成并发释放同一份权重。
            await self?.stopSummaryIdleSession()
            await MainActor.run { [weak self] in
                self?.suspendModelsForSync()
            }
            // 给 MLX/GGUF 的异步卸载一点收尾时间，避免刚释放的权重与
            // RAG 的 embedding 模型抢内存。GGUF 是同步释放，这里几乎无感知。
            try? await Task.sleep(nanoseconds: 200_000_000)
            let stats: IngestStats
            var rebuildSummary: String?
            if rebuildVector {
                let result = await agent.ragEngine.rebuildVectorIndex { current, total, file in
                    Task { @MainActor [weak self] in
                        guard let self, self.syncGeneration == syncGen else { return }
                        self.statusText = L("重建后同步 \(current)/\(total) \(file)")
                    }
                } log: { line in
                    Task { @MainActor [weak self] in self?.appendLog(line) }
                }
                if let result {
                    rebuildSummary = result.summary
                    stats = result.ingest ?? IngestStats()
                } else {
                    var failed = IngestStats()
                    failed.errors.append(L("向量库重建未执行或被中断，详情见日志"))
                    stats = failed
                }
            } else {
                stats = await agent.ragEngine.ingest(force: force) { current, total, file in
                    Task { @MainActor [weak self] in
                        guard let self, self.syncGeneration == syncGen else { return }
                        self.statusText = L("同步 \(current)/\(total) \(file)")
                    }
                } log: { line in
                    Task { @MainActor [weak self] in self?.appendLog(line) }
                }
            }
            // 只重载实际执行同步的引擎：配置切换后 self.agent 可能已经是新实例，
            // 绝不能把旧同步的结果作用到新 agent 上。
            agent.reloadRAG()
            // 先复制到不可变局部变量：下面的 MainActor 闭包是 Sendable，
            // 直接捕获 var 在 Swift 6 语言模式下会报错。
            let finishedRebuildSummary = rebuildSummary
            await MainActor.run { [weak self] in
                guard let self, self.syncGeneration == syncGen else { return }
                self.isSyncing = false
                self.isStoppingSync = false
                self.syncTask = nil
                if let finishedRebuildSummary {
                    self.appendLog("RAG: \(finishedRebuildSummary)")
                }
                self.appendLog("RAG: \(stats.summary)")
                for error in stats.errors.prefix(20) {
                    self.appendLog("RAG 错误: \(error)")
                }
                if self.agent === agent {
                    self.refreshRAGStatus()
                    // 同步可能让旧图谱失效（stale），刷新后 UI 自动回落到 naive。
                    self.refreshKnowledgeGraphStatus()
                } else {
                    self.statusText = L("就绪")
                }
                self.scheduleIdleUnload()
            }
            // 同步结束（成功/失败/取消）后按同步前状态恢复模型。
            let shouldRestore = await MainActor.run(body: { [weak self] in
                guard let self else { return false }
                return self.syncGeneration == syncGen && self.agent === agent
            })
            if shouldRestore {
                // 同步 Task 可能刚被「停止同步」取消；恢复必须放到新 Task，
                // 否则 warmup 中的 Task.checkCancellation 会立即抛错显示「预热失败」。
                let restoreTask = Task.detached { [weak self] in
                    guard let self else { return }
                    await self.resumeModelsAfterSync(main: wasMain, aux: wasAux)
                }
                self?.maintenanceTasks.register(MaintenanceKey.modelRestore, restoreTask)
            }
        }
        syncTask = task
        maintenanceTasks.register(MaintenanceKey.knowledgeSync, task)
    }

    /// 知识同步前卸载主/辅模型，释放权重、KV cache 与 MLX 缓冲。
    private func suspendModelsForSync() {
        // 只卸载本地可预加载模型；API 模式的 OpenAI 客户端不占本地权重，保持原样。
        let hasMain = mainModelLoaded || agent?.llm is PreloadableLLMService
        // 辅助模型关闭时视为没有可卸载的辅助模型，避免同步路径误触。
        let hasAux = config.auxEnabled
            && (auxModelLoaded || agent?.auxLLM is PreloadableLLMService)
        guard hasMain || hasAux else {
            appendLog("[model] 知识同步前模型未加载，无需卸载")
            return
        }
        if hasMain {
            agent?.switchLLM(UnloadedLLMService())
            appendLog("[model] 已卸载主模型，释放权重与 KV cache")
        }
        if hasAux {
            agent?.unloadAuxLLM()
            appendLog("[model] 已卸载辅助模型，释放权重与 KV cache")
        }
        LocalModelFactory.shared.unloadLLMCaches()
        mainModelLoaded = false
        auxModelLoaded = false
        appendLog("[model] 主/辅助模型卸载完成，开始知识同步")
    }

    /// 同步结束后恢复同步前已加载的模型；主模型会重新预热。
    private func resumeModelsAfterSync(main: Bool, aux: Bool) async {
        // 恢复前再次确认开关：同步期间被关闭（或旧状态带 aux）时都不能误加载。
        let shouldLoadAux = aux && config.auxEnabled
        guard main || shouldLoadAux, let agent else { return }
        var parts: [String] = []
        if main { parts.append(L("主模型")) }
        if shouldLoadAux { parts.append(L("辅助模型")) }
        appendLog("[model] 知识同步结束：重新加载\(parts.joined(separator: "与"))"
            + (main ? L("，主模型加载后自动预热") : ""))
        statusText = L("同步结束，重新加载模型…")
        if main, agent.llm is UnloadedLLMService {
            agent.switchLLM(LocalModelFactory.shared.makeLLM(config: config))
            // 同步恢复的模型实例也要交给 RSI，防止探针继续持有卸载占位服务。
            syncRSICoordinator()
            syncDreamingCoordinator()
        }
        if shouldLoadAux, agent.auxLLM == nil {
            agent.auxLLM = LocalModelFactory.shared.makeAuxLLM(config: config)
        }
        await preloadModels(main: main, aux: shouldLoadAux)
    }

    func stopSync() {
        guard isSyncing, !isStoppingSync else { return }
        isStoppingSync = true
        statusText = L("正在停止同步…")
        zoneSyncStatusText = L("正在停止同步…")
        appendLog("用户请求停止知识库同步")
        // 内部标志让 RAG 在文件/embedding 批次边界退出；Task 取消让
        // SemanticChunker 等支持 Task.isCancelled 的步骤立即返回。
        agent?.ragEngine.cancel()
        // 多分区同步：中断目标分区 engine（它有自己的 cancel 标志）。
        if let zoneID = zoneSyncEngineID, let zoneEngine = agent?.zoneEngines[zoneID] {
            zoneEngine.cancel()
            zoneEngine.requestStopBackfill()
        }
        zoneSyncTask?.cancel()
        // 同步期间 kick 的后台向量/编码回填也要停：它是独立 Task，syncTask.cancel 传不到。
        agent?.ragEngine.requestStopBackfill()
        syncTask?.cancel()
        // 检索阅读模式：同步触发的模型下载（几百 MB）也一并取消，
        // 不再让下载在后台「静默」跑完。
        agent?.ragEngine.cancelColbertLoading()
    }

    /// 缓存 RAG 统计，避免 SwiftUI body 每次重绘都查库。
    /// 查库可能触发建库 + COUNT/DISTINCT，必须放到后台，不能卡主线程。
    func refreshRAGStatus() {
        guard let agent else {
            ragStatusText = L("RAG 未就绪")
            return
        }
        guard !ragStatusRefreshing else { return }
        ragStatusRefreshing = true
        // 用 ObjectIdentifier 判新旧实例，避免在并发闭包里捕获会变化的 agent 引用。
        let targetID = ObjectIdentifier(agent)
        let engine = agent.ragEngine
        // 多分区：对每个挂载分区都在后台调一次 status() 写入各自的 statusSnapshot。
        // 关键：Agent.dynamicContextPrompt() 只输出有快照的分区——若这里只用
        // cachedStatus()，未刷新过的分区会被静默丢弃，模型只看得到默认库，
        // 于是把「跟主库不匹配」误判为「知识库没覆盖」，跳过 RAG 直接走 web。
        let zoneEngines = agent.config.mountedZones.compactMap { zone -> (name: String, engine: RAGEngine)? in
            guard let ze = agent.zoneEngines[zone.id], ze !== engine else { return nil }
            return (zone.name, ze)
        }
        // 附加参考索引也计入状态栏规模；用 ref: 前缀与用户分区区分。
        let referenceEngines = agent.referenceRegistry.snapshot().map {
            ($0.zone.name, $0.engine)
        }
        Task.detached(priority: .utility) { [weak self] in
            // 填充各分区快照（status 内部有缓存，重复调用不会反复查库）。
            let zoneSummaries = (zoneEngines + referenceEngines).compactMap { item -> (chunks: Int, sources: Int)? in
                let st = item.engine.status()
                return (st["chunks_stored"]?.intValue ?? 0,
                        st["source_count"]?.intValue ?? 0)
            }
            let status = engine.status()
            let chunks = status["chunks_stored"]?.intValue ?? 0
            let backend = status["vector_backend"]?.stringValue ?? "sqlite"
            let sources = status["source_count"]?.intValue
                ?? status["sources"]?.arrayValue?.count ?? 0
            let totalChunks = chunks + zoneSummaries.reduce(0) { $0 + $1.chunks }
            let totalSources = sources + zoneSummaries.reduce(0) { $0 + $1.sources }
            let zoneSuffix: String
            if zoneSummaries.isEmpty {
                zoneSuffix = ""
            } else if referenceEngines.isEmpty {
                zoneSuffix = L("（含 \(zoneSummaries.count) 个其它分区）")
            } else {
                zoneSuffix = L("（含 \(zoneSummaries.count) 个其它分区，"
                    + "其中 \(referenceEngines.count) 个附加参考）")
            }
            let ann = status["ann_index"]?.stringValue ?? ""
            let binaryANN = status["binary_ann_index"]?.stringValue ?? ""
            let colbertANN = engine.colbertANNStatus()
            let rebuildRequired = status["vector_rebuild_required"]?.boolValue ?? false
            let rebuildReason = status["rebuild_reason"]?.stringValue ?? ""
            // 当前模式向量/编码完备状态（决策模式不用向量，返回空文案由 UI 隐藏）。
            let completeness = engine.vectorCompleteness()
            let completenessText: String
            let isComplete: Bool
            if engine.config.isDecisionMode {
                completenessText = ""
                isComplete = true
            } else if completeness.total < 0 {
                // 库打不开/查询失败：明确提示不可用，不能显示「完备」误导用户。
                let label = engine.config.colbertReaderEnabled ? L("ColBERT 编码") : L("向量")
                completenessText = L("\(label)库：状态不可用（索引未就绪或模型加载失败）")
                isComplete = false
            } else {
                let label = engine.config.colbertReaderEnabled ? L("ColBERT 编码") : L("向量")
                if completeness.pending > 0 {
                    completenessText = L("\(label)库：\(completeness.filled)/\(completeness.total) 已就绪，")
                        + L("\(completeness.pending) 待补做")
                } else {
                    completenessText = L("\(label)库：\(completeness.filled)/\(completeness.total) 已就绪")
                }
                isComplete = completeness.complete
            }
            // 超时/不可用时 status 带 error：状态栏给可读提示，不显示误导性的 0 切片。
            let text: String
            if let reason = status["error"]?.stringValue {
                text = L("知识库\(reason)（上次统计：\(chunks) 切片 · \(sources) 文件）")
            } else if zoneSummaries.isEmpty {
                text = L("\(chunks) 切片 · \(sources) 文件 · \(backend)")
            } else {
                text = L("\(totalChunks) 切片 · \(totalSources) 文件 · \(backend)\(zoneSuffix)")
            }
            await MainActor.run { [weak self] in
                guard let self else { return }
                self.ragStatusRefreshing = false
                if let current = self.agent,
                   ObjectIdentifier(current) == targetID {
                    self.ragStatusText = text
                    if !ann.isEmpty { self.annStatusText = ann }
                    if !binaryANN.isEmpty { self.binaryANNStatusText = binaryANN }
                    // 检索阅读模式：启动/刷新时回填索引状态（构建中不覆盖）。
                    // annStatus 只读内存态不触发模型加载；忙碌（nil，长任务持
                    // opLock）时跳过本次覆盖，避免状态栏刷新停摆。
                    // 检索阅读模式：构建中不覆盖；关闭模式或「未启用」时清空旧摘要。
                    if !self.config.colbertReaderEnabled {
                        self.colbertIndexSummary = ""
                    } else if !self.isBuildingColbertANN {
                        let text = colbertANN ?? ""
                        // 后端返回的是裸状态串，不能与本地化后的文本比较。
                        self.colbertIndexSummary = text == "未启用" ? "" : text
                    }
                    self.vectorRebuildRequired = rebuildRequired
                    self.vectorRebuildReason = rebuildReason
                    self.vectorCompletenessText = completenessText
                    self.vectorIsComplete = isComplete
                } else {
                    // agent 已切换：丢弃旧结果，重新为新实例取一次状态。
                    self.refreshRAGStatus()
                }
            }
        }
    }
}
