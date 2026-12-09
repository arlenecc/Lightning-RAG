import Foundation

// MARK: - 产品 Agent 的 harness 挂载
//
// 探针 Agent 在 RealLoopRunner 里按 orchestrator 指定的 harnessVersion 挂载组件树；
// 产品 Agent 走同一条路径，但版本必须是「当前生效版本」（components/current），
// 否则 RSI 合并出的新组件对真实用户会话毫无影响 —— 改进只进了探针。
//
// 抽成纯函数而不是写在 AppModel 里：AppModel 在 BaseAgentApp（可执行 target，
// 无单测），这里可在 BaseAgentCoreTests 直接断言挂载/不挂载与版本标记。

public enum ProductHarnessMount {

    /// 挂载结果：最终 system prompt 与实际挂载的 harness 版本（nil = 未挂载）。
    public struct Result: Sendable, Equatable {
        public let systemPrompt: String
        public let mountedVersion: String?

        public var isMounted: Bool { mountedVersion != nil }

        public init(systemPrompt: String, mountedVersion: String?) {
            self.systemPrompt = systemPrompt
            self.mountedVersion = mountedVersion
        }
    }

    /// 产品 Agent 的 system prompt：RSI 关闭时逐字返回 base（不追加、不读盘）；
    /// RSI 开启且 components/current 可读时追加当前版本组件树。
    ///
    /// 读盘全部走只读路径（`readableCurrentVersion`）：只是打开开关的用户
    /// 不会因此在 Application Support 里被创建出一棵组件树。
    public static func systemPrompt(base: String,
                                    rsiEnabled: Bool,
                                    components: HarnessComponents,
                                    budget: HarnessMount.Budget = .default) -> Result {
        guard rsiEnabled else {
            return Result(systemPrompt: base, mountedVersion: nil)
        }
        guard let version = components.readableCurrentVersion() else {
            return Result(systemPrompt: base, mountedVersion: nil)
        }
        let mounted = HarnessMount.prompt(version: version, components: components,
                                          budget: budget)
        guard !mounted.isEmpty else {
            return Result(systemPrompt: base, mountedVersion: nil)
        }
        return Result(systemPrompt: base + mounted, mountedVersion: version)
    }
}
