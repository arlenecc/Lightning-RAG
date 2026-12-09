import Foundation

// MARK: - RSI 数据工作区
// 全部 RSI 状态放在应用级 Application Support 下，不污染用户工作区。
// 布局（对应设计文档《RSI 方案 v3》§8）：
//   <AppSupport>/Lightning-RAG/RSI/
//   ├── components/    # 8 组件当前生效版本（git 风格版本目录）
//   ├── probes_fixed/  # 30 冻结探针 + fixtures（受 FrozenAnchorGuard 保护）
//   ├── checkers/      # 安装后只读的 Swift 检查器源码
//   ├── ledger/        # L1 原始轨迹（探针轨迹 JSONL + 全量工具调用日志）
//   ├── signatures/    # L2 失败签名
//   ├── evidence/      # L3 证据包
//   ├── proposals/     # 候选提案与 compose 决策记录（审计）
//   ├── library/       # 经验库（EXPERIENCE.md + index.json）
//   ├── lineage/       # 只追加版本谱系
//   ├── reports/       # 周期报告
//   ├── sandboxes/     # 探针副本沙盒（每次执行后清理）
//   └── config.yaml    # 周期配置（受冻结锚保护）

public enum RSIWorkspace {

    // MARK: 路径

    /// Application Support 根：<AppSupport>/Lightning-RAG/RSI。
    public static var root: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory,
                                            in: .userDomainMask)[0]
        return base.appendingPathComponent("Lightning-RAG/RSI", isDirectory: true)
    }

    public static func directory(_ name: String) -> URL {
        root.appendingPathComponent(name, isDirectory: true)
    }

    /// 组件版本目录：components/v<hash>。
    public static func componentsVersion(_ version: String) -> URL {
        directory("components").appendingPathComponent("v\(version)", isDirectory: true)
    }

    /// 当前生效组件树目录：components/current（符号链接由 Lineage 维护）。
    public static var currentComponents: URL {
        directory("components").appendingPathComponent("current", isDirectory: true)
    }

    public static var probesFixed: URL { directory("probes_fixed") }
    public static var checkers: URL { directory("checkers") }
    public static var ledger: URL { directory("ledger") }
    public static var signatures: URL { directory("signatures") }
    public static var evidence: URL { directory("evidence") }
    public static var proposals: URL { directory("proposals") }
    public static var library: URL { directory("library") }
    public static var lineageDir: URL { directory("lineage") }
    public static var reports: URL { directory("reports") }
    public static var sandboxes: URL { directory("sandboxes") }
    public static var configFile: URL { root.appendingPathComponent("config.json") }

    /// 全量工具调用日志（每日一个 JSONL）。
    public static func toolCallLog(_ day: String) -> URL {
        ledger.appendingPathComponent("toolcalls/\(day).jsonl")
    }

    /// 探针轨迹日志（每日一个 JSONL）。
    public static func trajectoryLog(_ day: String) -> URL {
        ledger.appendingPathComponent("trajectories/\(day).jsonl")
    }

    // MARK: 初始化

    /// 创建全部目录（幂等）。
    public static func bootstrap() throws {
        let fm = FileManager.default
        for name in ["components", "probes_fixed", "checkers", "ledger/toolcalls",
                     "ledger/trajectories", "signatures", "evidence", "proposals",
                     "library", "lineage", "reports", "sandboxes"] {
            try fm.createDirectory(at: directory(name),
                                   withIntermediateDirectories: true)
        }
    }

    /// RSI 是否已初始化（至少存在根目录）。
    public static var isBootstrapped: Bool {
        FileManager.default.fileExists(atPath: root.path)
    }

    // MARK: 探针沙盒

    /// 为一次探针执行创建独立副本沙盒：fixture 文件复制进来，绝不触碰真实工作区。
    /// 返回沙盒根目录；执行结束后调用 `discardSandbox` 清理。
    /// `sandboxesRoot` 默认指向应用级 sandboxes/；测试可注入临时目录隔离。
    public static func makeSandbox(probeId: String, fixtureDir: URL? = nil,
                                   sandboxesRoot: URL = RSIWorkspace.sandboxes) throws -> URL {
        let fm = FileManager.default
        let box = sandboxesRoot
            .appendingPathComponent("\(probeId)-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try fm.createDirectory(at: box, withIntermediateDirectories: true)
        try fm.createDirectory(at: box.appendingPathComponent("workspace"),
                               withIntermediateDirectories: true)
        try fm.createDirectory(at: box.appendingPathComponent("output"),
                               withIntermediateDirectories: true)
        if let fixture = fixtureDir, fm.fileExists(atPath: fixture.path) {
            let dest = box.appendingPathComponent("workspace", isDirectory: true)
            for item in (try? fm.contentsOfDirectory(at: fixture,
                                                     includingPropertiesForKeys: nil)) ?? [] {
                let target = dest.appendingPathComponent(item.lastPathComponent)
                try? fm.copyItem(at: item, to: target)
            }
        }
        return box
    }

    /// 丢弃沙盒（尽力而为；失败不抛出）。
    public static func discardSandbox(_ box: URL) {
        try? FileManager.default.removeItem(at: box)
    }

    /// 清理超期沙盒（残留的异常退出沙盒）；retentionSeconds 默认 1 天。
    public static func purgeStaleSandboxes(retentionSeconds: TimeInterval = 86_400) {
        purgeStaleSandboxes(at: sandboxes, retentionSeconds: retentionSeconds)
    }

    /// 可注入沙盒根目录的清理入口（供编排器在周期开始/结束时调用）。
    public static func purgeStaleSandboxes(at root: URL,
                                           retentionSeconds: TimeInterval = 86_400) {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: root,
                                                      includingPropertiesForKeys: [.creationDateKey]) else {
            return
        }
        let cutoff = Date().addingTimeInterval(-retentionSeconds)
        for item in items {
            let date = (try? item.resourceValues(forKeys: [.creationDateKey]))?.creationDate
                ?? Date.distantPast
            if date < cutoff {
                try? fm.removeItem(at: item)
            }
        }
    }
}

// MARK: - RSI 运行时上下文（@TaskLocal 旁路观测）
// 与 AgentTrace 同构：探针执行期间打上 probeId / harnessVersion / 会话种类标签，
// 供 ToolCallLog 与轨迹记录自动归属，主循环零感知。

public struct RSIRunContext: Sendable, Equatable {
    /// user = 真实用户会话；probe = 探针执行。
    public enum SessionKind: String, Sendable, Equatable {
        case user
        case probe
    }

    public var kind: SessionKind
    public var probeId: String?
    public var harnessVersion: String?
    public var rep: Int

    public init(kind: SessionKind = .user, probeId: String? = nil,
                harnessVersion: String? = nil, rep: Int = 1) {
        self.kind = kind
        self.probeId = probeId
        self.harnessVersion = harnessVersion
        self.rep = rep
    }
}

public enum RSIRun {
    @TaskLocal public static var context: RSIRunContext?
}
