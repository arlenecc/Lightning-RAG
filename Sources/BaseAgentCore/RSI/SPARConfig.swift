import Foundation

// MARK: - SPAR 周期配置
// 纯 Swift 无外部依赖：配置以 JSON 落盘（RSI 根目录 config.json，受冻结锚保护）。
// 默认值对齐设计文档《RSI 方案 v3》§12 的空闲预算分级。

public struct SPARConfig: Codable, Sendable, Equatable {

    // MARK: 角色温度（同一模型，温度区分）

    public struct RoleTemperatures: Codable, Sendable, Equatable {
        public var probeDesigner: Double
        public var checkerWriter: Double
        public var miner: Double
        public var proposer: Double
        public var reflector: Double

        public init(probeDesigner: Double = 0.7, checkerWriter: Double = 0.2,
                    miner: Double = 0.3, proposer: Double = 0.7,
                    reflector: Double = 0.3) {
            self.probeDesigner = probeDesigner
            self.checkerWriter = checkerWriter
            self.miner = miner
            self.proposer = proposer
            self.reflector = reflector
        }
    }

    // MARK: 空闲调度

    public struct Idle: Codable, Sendable, Equatable {
        /// 会话结束且无交互满该分钟数后才允许启动周期。
        public var triggerIdleMinutes: Int
        /// 周期之间的最小间隔（分钟），防止高频空转。
        public var minCycleIntervalMinutes: Int
        /// 每周期探针运行次数上限（成本闸门）。
        public var maxProbeRunsPerCycle: Int
        /// 每周期 token 消耗上限（0 = 不限制）。
        public var maxTokensPerCycle: Int
        /// 并行探针执行数。
        public var parallelProbeRuns: Int

        public init(triggerIdleMinutes: Int = 5, minCycleIntervalMinutes: Int = 60,
                    maxProbeRunsPerCycle: Int = 60, maxTokensPerCycle: Int = 0,
                    parallelProbeRuns: Int = 4) {
            self.triggerIdleMinutes = triggerIdleMinutes
            self.minCycleIntervalMinutes = minCycleIntervalMinutes
            self.maxProbeRunsPerCycle = maxProbeRunsPerCycle
            self.maxTokensPerCycle = maxTokensPerCycle
            self.parallelProbeRuns = parallelProbeRuns
        }
    }

    // MARK: 探针

    public struct Probes: Codable, Sendable, Equatable {
        public var targetedPerCycle: Int
        public var novelPerCycle: Int
        /// 新颖探针中划入 held-out 的比例。
        public var novelHoldoutRatio: Double
        /// 连续该周期数 100% 通过 ⇒ 定向探针退役。
        public var saturationCycles: Int
        /// 探针预算缩放（1.0 = 原始预算；钳制 0.5…5.0）。
        /// 本机模型较慢时调大，避免大量超时把基线压成恒 0、改进无法体现。
        public var budgetScale: Double

        enum CodingKeys: String, CodingKey {
            case targetedPerCycle, novelPerCycle, novelHoldoutRatio,
                 saturationCycles, budgetScale
        }

        public init(targetedPerCycle: Int = 8, novelPerCycle: Int = 4,
                    novelHoldoutRatio: Double = 0.5, saturationCycles: Int = 3,
                    budgetScale: Double = 2.0) {
            self.targetedPerCycle = targetedPerCycle
            self.novelPerCycle = novelPerCycle
            self.novelHoldoutRatio = novelHoldoutRatio
            self.saturationCycles = saturationCycles
            self.budgetScale = budgetScale
        }

        /// 旧配置无 budgetScale 时回落到默认缩放，避免解码失败。
        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            targetedPerCycle = try c.decodeIfPresent(Int.self,
                                                     forKey: .targetedPerCycle) ?? 8
            novelPerCycle = try c.decodeIfPresent(Int.self,
                                                  forKey: .novelPerCycle) ?? 4
            novelHoldoutRatio = try c.decodeIfPresent(Double.self,
                                                      forKey: .novelHoldoutRatio) ?? 0.5
            saturationCycles = try c.decodeIfPresent(Int.self,
                                                     forKey: .saturationCycles) ?? 3
            let scale = try c.decodeIfPresent(Double.self,
                                              forKey: .budgetScale) ?? 2.0
            budgetScale = min(5.0, max(0.5, scale))
        }
    }

    // MARK: 提案与评测

    public struct Proposals: Codable, Sendable, Equatable {
        /// 每周期提案数（INV/DOM 各半）。
        public var k: Int
        /// 每个探针的重复执行次数（区分编辑效果与执行波动）。
        public var reps: Int

        public init(k: Int = 4, reps: Int = 2) {
            self.k = k
            self.reps = reps
        }
    }

    public struct Acceptance: Codable, Sendable, Equatable {
        /// 最小提升阈值（held-in / held-out 均值差均须 ≥ 该值）。
        public var minDelta: Double
        /// 显著性检验 p 阈值；p<阈值且方向为负 ⇒ 回归。
        public var pThreshold: Double

        public init(minDelta: Double = 0.0, pThreshold: Double = 0.05) {
            self.minDelta = minDelta
            self.pThreshold = pThreshold
        }
    }

    // MARK: 经验库

    public struct Library: Codable, Sendable, Equatable {
        /// 超过该天数未触发且 netGain ≤ 0 的条目被 GC。
        public var gcUnusedDays: Int
        /// INV 类净收益 ≥ 该阈值 ⇒ 晋升进基座。
        public var promoteToBaseThreshold: Double

        public init(gcUnusedDays: Int = 30, promoteToBaseThreshold: Double = 0.02) {
            self.gcUnusedDays = gcUnusedDays
            self.promoteToBaseThreshold = promoteToBaseThreshold
        }
    }

    // MARK: 字段

    public var roleTemperatures: RoleTemperatures
    public var idle: Idle
    public var probes: Probes
    public var proposals: Proposals
    public var acceptance: Acceptance
    public var library: Library
    /// 回验回滚开关。
    public var rollbackEnabled: Bool
    /// dry-run：只记录不落库（灰度/调试用）。
    public var dryRun: Bool
    /// 是否允许把验收通过的提案落到 current 链接/谱系（canary stage ≥2）。
    public var mergeEnabled: Bool
    /// 是否允许经验晋升进基座（canary stage ≥3）。
    public var promotionEnabled: Bool
    /// 分阶段灰度快照（0 观察 / 1 提案 dryRun / 2 允许 merge / 3 允许晋升）。
    /// 由 RSIAppCoordinator 用 AgentConfig.rsiCanaryStage 覆盖；
    /// 直接调用编排器时可用于单独配置。
    public var canaryStage: Int
    /// 每探针执行预算（默认值；探针规格可覆盖）。
    public var defaultProbeBudget: ProbeBudget

    public init(roleTemperatures: RoleTemperatures = RoleTemperatures(),
                idle: Idle = Idle(),
                probes: Probes = Probes(),
                proposals: Proposals = Proposals(),
                acceptance: Acceptance = Acceptance(),
                library: Library = Library(),
                rollbackEnabled: Bool = true,
                dryRun: Bool = false,
                mergeEnabled: Bool = true,
                promotionEnabled: Bool = true,
                canaryStage: Int = 0,
                defaultProbeBudget: ProbeBudget = ProbeBudget()) {
        self.roleTemperatures = roleTemperatures
        self.idle = idle
        self.probes = probes
        self.proposals = proposals
        self.acceptance = acceptance
        self.library = library
        self.rollbackEnabled = rollbackEnabled
        self.dryRun = dryRun
        self.mergeEnabled = mergeEnabled
        self.promotionEnabled = promotionEnabled
        self.canaryStage = min(3, max(0, canaryStage))
        self.defaultProbeBudget = defaultProbeBudget
    }

    /// 旧配置缺少灰度字段时按「允许的既有行为」解码（默认 stage=0 但
    /// merge/promotion 仍启用，保证已落配置的周期语义不被静默改变）。
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        roleTemperatures = try c.decode(RoleTemperatures.self, forKey: .roleTemperatures)
        idle = try c.decode(Idle.self, forKey: .idle)
        probes = try c.decode(Probes.self, forKey: .probes)
        proposals = try c.decode(Proposals.self, forKey: .proposals)
        acceptance = try c.decode(Acceptance.self, forKey: .acceptance)
        library = try c.decode(Library.self, forKey: .library)
        rollbackEnabled = try c.decodeIfPresent(Bool.self, forKey: .rollbackEnabled) ?? true
        dryRun = try c.decodeIfPresent(Bool.self, forKey: .dryRun) ?? false
        mergeEnabled = try c.decodeIfPresent(Bool.self, forKey: .mergeEnabled) ?? true
        promotionEnabled = try c.decodeIfPresent(Bool.self, forKey: .promotionEnabled) ?? true
        canaryStage = min(3, max(0, try c.decodeIfPresent(Int.self, forKey: .canaryStage) ?? 0))
        defaultProbeBudget = try c.decodeIfPresent(ProbeBudget.self,
                                                   forKey: .defaultProbeBudget) ?? ProbeBudget()
    }

    public static let `default` = SPARConfig()

    // MARK: 加载/保存

    /// 加载配置；不存在时写入默认配置（由调用方保证 RSIWorkspace 已 bootstrap）。
    public static func load() throws -> SPARConfig {
        try load(from: RSIWorkspace.configFile)
    }

    /// 从指定路径加载（测试隔离用）；不存在时返回默认配置并落盘。
    public static func load(from url: URL) throws -> SPARConfig {
        let fm = FileManager.default
        if fm.fileExists(atPath: url.path) {
            let data = try Data(contentsOf: url)
            return try JSONDecoder().decode(SPARConfig.self, from: data)
        }
        let config = SPARConfig.default
        try config.save(to: url)
        return config
    }

    public func save() throws {
        try save(to: RSIWorkspace.configFile)
    }

    /// 保存到指定路径（测试隔离用）。配置管理器是 config.json 的受信任所有者：
    /// 只放行规范化后的 config.json，其余冻结锚路径仍由守卫硬拒绝。
    public func save(to url: URL) throws {
        let targetDir = url.deletingLastPathComponent()
        let guardObject = FrozenAnchorGuard(root: targetDir)
        try guardObject.assertSanctionedWrite(url.lastPathComponent,
                                              sanctioned: ["config.json"])
        let fm = FileManager.default
        try fm.createDirectory(at: targetDir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(self)
        try data.write(to: url, options: .atomic)
    }
}
