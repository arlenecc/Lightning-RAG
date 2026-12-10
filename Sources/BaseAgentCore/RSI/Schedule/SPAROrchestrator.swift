import CryptoKit
import Foundation

// MARK: - SPAR 编排器（九阶段周期引擎）
// 单模型 · 空闲后台 · 自探测改进 harness 的周期编排：
//   ① 探针设计（A + B）→ 评测集执行（探针边界检查点/用户交互抢占）
//   ② 失败挖掘（D）→ ③ 提案（E）→ ④ 确定性门
//   ⑤ 候选评测 + 非回归门 → ⑥ 上周期回验/回滚 → ⑦ 合并
//   ⑧ 反思（F）+ 经验库（upsert/GC/晋升）→ ⑨ 退役记账 + 周期报告
// 空闲调度由 IdleScheduler 驱动：周期执行期间发生用户交互 ⇒ 在最近一个
// 探针边界存检查点并中断，下次空闲续跑（跳过已完成探针，从挖掘阶段继续）。

/// 周期审计数据（落 reports/cycle_NNNN/），CycleReport 仍只作摘要。
public struct CycleAudit: Codable, Sendable {
    public struct ProbeScore: Codable, Sendable {
        public var probeId: String
        public var split: String
        public var base: Double
        public var candidates: [String: Double]
        public var deltas: [String: Double]
    }

    public struct FixtureFingerprint: Codable, Sendable {
        public var probeId: String
        public var files: [String]
        public var sha256Prefix: String
    }

    public struct LLMOutputSummary: Codable, Sendable {
        public var role: String
        public var characters: Int
        public var sha256Prefix: String
        public var excerpt: String
    }

    public var createdAt: String
    public var baseSuite: SuiteResult
    public var candSuites: [String: SuiteResult]
    public var perProbe: [ProbeScore]
    public var decisions: [String: AcceptanceDecision]
    /// proposalId → 逐 split 符号检验（含 p 值）。
    public var signTests: [String: [SignTestResult]]
    public var backcheck: [BackcheckResult]
    public var config: SPARConfig
    public var fixtures: [FixtureFingerprint]
    public var llmOutputs: [LLMOutputSummary]
}

/// 旁路记录每轮角色会话的原始输出摘要（不进模型上下文，只落审计报告）。
private final class LLMOutputRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var records: [CycleAudit.LLMOutputSummary] = []

    func record(system: String, raw: String) {
        let role = ["角色 A", "角色 B", "角色 C", "角色 D", "角色 E", "角色 F"]
            .first { system.contains($0) } ?? "未知角色"
        let digest = SHA256.hash(data: Data(raw.utf8))
        let hash = digest.map { String(format: "%02x", $0) }.joined()
        let summary = CycleAudit.LLMOutputSummary(
            role: role, characters: raw.count,
            sha256Prefix: String(hash.prefix(16)),
            excerpt: String(raw.prefix(1200)))
        lock.lock()
        records.append(summary)
        lock.unlock()
    }

    func snapshot() -> [CycleAudit.LLMOutputSummary] {
        lock.lock(); defer { lock.unlock() }
        return records
    }
}

private final class RecordingLLM: RSILLM, @unchecked Sendable {
    private let wrapped: RSILLM
    private let recorder: LLMOutputRecorder

    init(wrapped: RSILLM, recorder: LLMOutputRecorder) {
        self.wrapped = wrapped
        self.recorder = recorder
    }

    func complete(system: String, user: String, temperature: Double) async throws -> String {
        let raw = try await wrapped.complete(system: system, user: user,
                                             temperature: temperature)
        recorder.record(system: system, raw: raw)
        return raw
    }
}

public final class SPAROrchestrator: Sendable {

    /// 一次周期运行的完整结果。
    public struct CycleOutcome: Sendable {
        public var report: CycleReport
        public var acceptedProposals: [Proposal]
        public var acceptedDecisions: [String: AcceptanceDecision]
        public var verdicts: [Verdict]
        public var backcheck: [BackcheckResult]
        public var audit: CycleAudit?

        public init(report: CycleReport, acceptedProposals: [Proposal],
                    acceptedDecisions: [String: AcceptanceDecision],
                    verdicts: [Verdict], backcheck: [BackcheckResult] = [],
                    audit: CycleAudit? = nil) {
            self.report = report
            self.acceptedProposals = acceptedProposals
            self.acceptedDecisions = acceptedDecisions
            self.verdicts = verdicts
            self.backcheck = backcheck
            self.audit = audit
        }
    }

    private let config: SPARConfig
    private let llm: RSILLM
    private let runner: HeadlessAgentRunner
    private let components: HarnessComponents
    private let lineage: Lineage
    private let registry: ProbeRegistry
    private let root: URL
    private let scheduler: IdleScheduler
    private let fixedProbes: [FixedProbe]
    private let domainBrief: String
    private let smokeProbe: FixedProbe
    private let sandboxesRoot: URL
    private let outputRecorder: LLMOutputRecorder

    public init(config: SPARConfig, llm: RSILLM, runner: HeadlessAgentRunner,
                components: HarnessComponents, lineage: Lineage,
                registry: ProbeRegistry, scheduler: IdleScheduler,
                root: URL = RSIWorkspace.root,
                fixedProbes: [FixedProbe] = FixedProbeBank.all,
                domainBrief: String = "",
                smokeProbe: FixedProbe? = nil,
                sandboxesRoot: URL = RSIWorkspace.sandboxes) {
        let recorder = LLMOutputRecorder()
        self.outputRecorder = recorder
        self.config = config
        self.llm = RecordingLLM(wrapped: llm, recorder: recorder)
        self.runner = runner
        self.components = components
        self.lineage = lineage
        self.registry = registry
        self.root = root
        self.scheduler = scheduler
        self.fixedProbes = fixedProbes
        self.domainBrief = domainBrief
        self.smokeProbe = smokeProbe ?? Self.fallbackSmoke
        self.sandboxesRoot = sandboxesRoot
    }

    /// 冒烟探针兜底（固定探针库为空时保证确定性门可用）。
    private static let fallbackSmoke = FixedProbe(
        spec: ProbeSpec(probeId: "smoke-default", tier: .fixed, domain: "冒烟",
                        taskSpec: "在交付目录创建 ok.txt，内容为单词 ok。",
                        successCriteria: ["ok.txt 存在"],
                        expectedArtifacts: ["ok.txt"]),
        fixtureFiles: [:],
        checker: { ctx in ProbeCheck().bind(ctx).artifactExists("ok.txt").result() })

    // MARK: 周期入口

    public func runCycle(_ cycle: Int,
                         extraTrajectories: [Trajectory] = []) async throws -> CycleOutcome {
        // 周期开始清理上次异常退出残留的探针沙盒（注入目录同样生效）。
        RSIWorkspace.purgeStaleSandboxes(at: sandboxesRoot)
        try ensureBootstrapped()
        let startInteraction = scheduler.lastInteractionAt
        var violations: [String] = []
        var trajectories: [Trajectory] = []
        var completed = Set<String>()

        // 恢复检查点：同周期中断续跑（已跑轨迹与已完成探针复用）。
        let checkpoint = try CycleCheckpointStore.load(cycle: cycle, root: root)
        if let checkpoint {
            // 被抢占取消的轨迹不是 harness 失败证据（是「我们打断了它」）：
            // 直接剔除，并让这些探针下一轮重跑，否则坏证据会被检查点固化进
            // 基线套件与失败挖掘（9 轮实测里大量 cancelled 轨迹就是这样混进去的）。
            trajectories = checkpoint.trajectories.filter { !Self.isCancelled($0) }
            let usable = Set(trajectories.map(\.probeId))
            completed = Set(checkpoint.completedProbeIds).intersection(usable)
        }

        // ① 探针设计（仅新周期；续跑时从账本加载）+ 基线评测（探针边界抢占检查）。
        let designed: [FixedProbe]
        if checkpoint != nil {
            designed = try Self.loadCycleProbes(cycle: cycle, root: root)
        } else {
            designed = try await designProbes(cycle: cycle, violations: &violations,
                                              extraTrajectories: extraTrajectories)
        }
        let baseProbes = Self.evalOrder(fixed: fixedProbes, designed: designed,
                                        cycle: cycle)
        // 探针预算按机器速度缩放：本机模型较慢时若沿用 90~200s 的原始预算，
        // 大量探针会因超时记 0 分，基线恒为 0，任何改进都无法体现在非回归门。
        let evalProbes = Self.scaledProbes(baseProbes,
                                           factor: config.probes.budgetScale)
        let current = try components.currentVersion()
        let executor = ProbeExecutor(runner: runner)
        let reps = max(config.proposals.reps, 1)
        var runs = trajectories.count
        var preempted = false

        outer: for probe in evalProbes where !completed.contains(probe.spec.probeId) {
            guard scheduler.lastInteractionAt == startInteraction else {
                preempted = true
                break outer
            }
            guard runs < config.idle.maxProbeRunsPerCycle else {
                violations.append("探针预算闸门：已达 maxProbeRunsPerCycle=\(config.idle.maxProbeRunsPerCycle)，剩余探针跳过")
                break outer
            }
            let fixtureDir = try CandidateEvaluator.materializeFixtures(probe.fixtureFiles)
            defer { fixtureDir.map { try? FileManager.default.removeItem(at: $0) } }
            for rep in 1...reps {
                guard scheduler.lastInteractionAt == startInteraction else {
                    preempted = true
                    break outer
                }
                guard runs < config.idle.maxProbeRunsPerCycle else { break }
                do {
                    let t = try await executor.run(spec: probe.spec,
                                                   harnessVersion: current, rep: rep,
                                                   fixtureDir: fixtureDir,
                                                   sandboxesRoot: sandboxesRoot,
                                                   checker: probe.checker)
                    trajectories.append(t)
                    TrajectoryLog.append(t)
                    runs += 1
                } catch {
                    violations.append("探针 \(probe.spec.probeId) rep\(rep) 异常: \(error)")
                }
            }
            // 只有留下至少一条可用（非取消）轨迹才算完成；全被抢占的探针留待续跑重跑。
            if trajectories.contains(where: {
                $0.probeId == probe.spec.probeId && !Self.isCancelled($0)
            }) {
                completed.insert(probe.spec.probeId)
            }
            // 探针边界检查点：整体落账，续跑从挖掘阶段继续。
            try saveCheckpoint(cycle: cycle, trajectories: trajectories,
                               completed: completed)
        }

        // 循环结束后的收尾抢占检查：交互可能发生在最后一个探针执行期间。
        if !preempted && scheduler.lastInteractionAt != startInteraction {
            preempted = true
        }

        // 被抢占取消的轨迹不进基线套件、不进失败挖掘、不计入探针次数：
        // 取消是「我们打断了它」，与 harness 好坏无关。
        let cancelledCount = trajectories.filter { Self.isCancelled($0) }.count
        if cancelledCount > 0 {
            trajectories = trajectories.filter { !Self.isCancelled($0) }
            violations.append("剔除被抢占取消的轨迹 \(cancelledCount) 条（不作为失败证据）")
        }

        // 探针异常（exit=crashed）此前只写进单条轨迹，没有任何周期级信号：
        // 环境坏掉（模型加载失败 / 沙盒异常）时基线会被静默压低，看起来像
        // 「harness 变差」，甚至让候选版本靠「比坏掉的基线好」通过非回归门。
        let crashedRuns = trajectories.filter { $0.terminalState.exit == "crashed" }
        if !crashedRuns.isEmpty {
            let sample = crashedRuns.prefix(5)
                .map { "\($0.probeId)#\($0.rep)" }.joined(separator: ",")
            violations.append("探针异常：\(crashedRuns.count)/\(trajectories.count) 次 crashed"
                + "（\(sample)）；基线可能被环境故障压低")
        }
        // 全部崩 ⇒ 本周期降级：不做挖掘/提案/评测/合并，只落报告。
        // 用坏掉的基线去判定候选，等于给自改进装上随机数发生器。
        let allCrashed = !trajectories.isEmpty && crashedRuns.count == trajectories.count
        if allCrashed {
            try saveCheckpoint(cycle: cycle, trajectories: trajectories,
                               completed: completed)
            scheduler.markCycleEnded()
            scheduler.persist()
            let report = CycleReport(cycle: cycle, probesRun: trajectories.count,
                                     hBefore: current, hAfter: current,
                                     violations: violations, interrupted: false)
            try persistReport(report)
            return CycleOutcome(report: report, acceptedProposals: [],
                                acceptedDecisions: [:], verdicts: [])
        }

        if preempted {
            try saveCheckpoint(cycle: cycle, trajectories: trajectories,
                               completed: completed)
            scheduler.markCycleEnded()
            scheduler.persist()
            let report = CycleReport(cycle: cycle, probesRun: trajectories.count,
                                     hBefore: current, hAfter: current,
                                     violations: violations, interrupted: true)
            try persistReport(report)
            return CycleOutcome(report: report, acceptedProposals: [],
                                acceptedDecisions: [:], verdicts: [])
        }

        // 基线套件 = 本周期已跑轨迹（当前 harness 版本的完整/局部评测）。
        let evaluatedIds = Set(trajectories.map(\.probeId))
        let evaluatedProbes = evalProbes.filter { evaluatedIds.contains($0.spec.probeId) }
        let baseSuite = Self.suite(from: trajectories, version: current,
                                   probes: evaluatedProbes, reps: reps)

        // ② 失败挖掘 + 证据包。
        // extraTrajectories（真实用户会话轨迹）只参与挖掘，不进基线套件：
        // 用户会话没有探针检查器，不能用于版本比较。
        let miner = FailureMiner(session: session(.miner), root: root)
        // crashed 是环境故障（模型加载失败/沙盒异常），不是 harness 行为证据：
        // 送进挖掘只会产出「环境坏了」的伪签名，提案者再据此改 harness。
        let minable = trajectories.filter { $0.terminalState.exit != "crashed" }
        let signatures = try await miner.mine(minable + extraTrajectories,
                                              cycle: cycle)
        let bundle = miner.buildEvidenceBundle(signatures: signatures,
                                               harnessVersion: current)

        // ③ 提案（INV/DOM 双会话）。经验库命中按 cue 形状注入提案者上下文；
        // library_hits 已纳入提案者可见白名单，不含阈值/held-out/分数。
        let library = ExperienceLibrary(root: root, config: config,
                                        components: components, lineage: lineage)
        let cueTexts = Self.libraryCues(signatures: signatures,
                                        passingBehaviors: bundle.passingBehaviors)
        var libraryHits: [ExperienceEntry] = []
        var hitIds: Set<String> = []
        for cue in cueTexts {
            for entry in (try? library.query(cue: cue, topK: 2)) ?? [] where hitIds.insert(entry.entryId).inserted {
                libraryHits.append(entry)
            }
        }
        libraryHits = Array(libraryHits.prefix(5))

        let proposer = HarnessProposer(invSession: session(.proposer),
                                       domSession: session(.proposer))
        let editHistory = try Self.buildEditHistory(upToCycle: cycle, root: root)
        // 提案者必须拿到「活跃且非 held-out」的探针 ID：predicted_fixes 只能引用
        // 这些 ID（清单为空时填空数组），否则预测无法被回验证伪。
        let visibleProbeIDs = (try? registry.visible().map(\.probeId)) ?? []
        // 提示词里的自检清单只列可见探针的字面量（held-out 探针的产物名不外泄，
        // 那些由泛化守卫在确定性门兜底拒绝）。
        let promptLiterals = GeneralizationGuard
            .literals(probes: baseProbes.filter { !$0.spec.holdout }).sorted()
        let proposals = try await proposer.propose(bundle: bundle,
                                                   surface: .phaseOne,
                                                   history: editHistory,
                                                   k: max(config.proposals.k, 0),
                                                   libraryHits: libraryHits,
                                                   visibleProbeIDs: visibleProbeIDs,
                                                   forbiddenLiterals: promptLiterals)
        try persistProposals(proposals, cycle: cycle)

        // 提案产出后、确定性门前接两道确定性防线：
        // ① 泛化守卫：为单个探针打特例补丁的提案直接拒绝（合并后会逐字进入
        //    真实用户会话的系统提示，既泄漏探针答案又污染产品 harness）；
        // ② ManifestValidator：held-out 引用硬拒绝；无法定位的预测归一化剔除，
        //    并在 predicted_fixes 为空时回退到「绑定同一签名且本周期已评测的
        //    held-in 探针」——否则回验永远 undetermined，采纳与否都无从证伪。
        let forbiddenLiterals = GeneralizationGuard.literals(probes: baseProbes)
        var probesBySignature: [String: [String]] = [:]
        for probe in evaluatedProbes where !probe.spec.holdout {
            guard let sig = probe.spec.targetSignature else { continue }
            probesBySignature[sig, default: []].append(probe.spec.probeId)
        }
        var validatedProposals: [Proposal] = []
        for var p in proposals {
            if let reason = GeneralizationGuard.violation(of: p,
                                                          forbidden: forbiddenLiterals) {
                violations.append("提案 \(p.proposalId) 未过泛化守卫：\(reason)")
                continue
            }
            do {
                let validation = try ManifestValidator.validate(p.manifest, registry: registry)
                guard validation.ok else {
                    violations.append("提案 \(p.proposalId) manifest 校验失败：\(validation.reason)")
                    continue
                }
                if !validation.dropped.isEmpty {
                    violations.append("提案 \(p.proposalId) manifest 预测已归一化："
                                      + validation.reason)
                }
                var manifest = validation.normalized ?? p.manifest
                if manifest.predictedFixes.isEmpty,
                   let derived = probesBySignature[p.targetSignature], !derived.isEmpty {
                    let ids = derived.sorted()
                    manifest.predictedFixes = ids
                    violations.append("提案 \(p.proposalId) predicted_fixes 为空，"
                                      + "回退为签名 \(p.targetSignature) 绑定的已评测探针 "
                                      + ids.joined(separator: ","))
                }
                p.manifest = manifest
                validatedProposals.append(p)
            } catch {
                violations.append("提案 \(p.proposalId) manifest 校验异常：\(error)")
            }
        }

        // ④ 确定性门：每个提案应用为候选版本并过滤。
        let gate = ValidityGate(components: components, runner: runner,
                                smokeProbe: smokeProbe, sandboxesRoot: sandboxesRoot)
        var candidates: [(proposal: Proposal, version: String)] = []
        for p in validatedProposals {
            do {
                let v = try components.applyEdits(p.edits, from: current,
                                                  surface: .phaseOne)
                let (ok, reason) = await gate.check(candidateVersion: v)
                if ok {
                    candidates.append((p, v))
                } else {
                    violations.append("提案 \(p.proposalId) 未过确定性门：\(reason)")
                }
            } catch {
                violations.append("提案 \(p.proposalId) 应用失败：\(error)")
            }
        }

        // ⑤ 候选评测 + 非回归门。
        let evaluator = CandidateEvaluator(executor: executor, registry: registry,
                                           sandboxesRoot: sandboxesRoot)
        let nrGate = NonRegressionGate(minDelta: config.acceptance.minDelta,
                                       pThreshold: config.acceptance.pThreshold)
        // 固定探针全 held-out 等场景没有 held-in：只有双方确实缺 held-in 时，
        // 才以显式模式按 held-out 单独判定（判定理由会写入 decision.reason）。
        let nrGateHeldOutOnly = NonRegressionGate(
            minDelta: config.acceptance.minDelta,
            pThreshold: config.acceptance.pThreshold,
            allowMissingHeldIn: true)
        var accepted: [Proposal] = []
        var decisions: [String: AcceptanceDecision] = [:]
        var candSuites: [String: SuiteResult] = [:]
        var signTests: [String: [SignTestResult]] = [:]
        for item in candidates {
            let suite = try await evaluator.evaluate(harnessVersion: item.version,
                                                     probes: evaluatedProbes,
                                                     reps: reps,
                                                     maxParallel: config.idle.parallelProbeRuns)
            candSuites[item.proposal.proposalId] = suite
            signTests[item.proposal.proposalId] = nrGate.signTests(base: baseSuite.report,
                                                                   cand: suite.report)
            let heldOutOnly = baseSuite.report.mean(.heldIn) == nil
                && suite.report.mean(.heldIn) == nil
            let decision = heldOutOnly
                ? nrGateHeldOutOnly.decide(base: baseSuite.report, cand: suite.report)
                : nrGate.decide(base: baseSuite.report, cand: suite.report)
            if heldOutOnly {
                violations.append("提案 \(item.proposal.proposalId) 非回归门显式降级：\(decision.reason)")
            }
            if decision.accepted {
                accepted.append(item.proposal)
                decisions[item.proposal.proposalId] = decision
            }
        }

        // ⑥ 上一周期合并的回验与回滚。
        let backchecker = PredictionBackchecker(components: components,
                                                rollbackEnabled: config.rollbackEnabled)
        var rolledBackCount = 0
        var backcheckResults: [BackcheckResult] = []
        if let record = try Self.loadMergeRecord(cycle: cycle - 1, root: root) {
            // 逐提案 manifest 优先；旧记录无该字段时回退到并集（读兼容）。
            let manifests = record.proposalIds.map { id in
                (proposalId: id, manifest: record.manifestsByProposal[id] ?? record.manifest)
            }
            let results = backchecker.backcheck(manifests, current: baseSuite)
            backcheckResults = results
            let undetermined = results.filter { $0.action == "undetermined" }.map(\.proposalId)
            if !undetermined.isEmpty {
                violations.append("回验证据不足：提案 \(undetermined.joined(separator: ",")) "
                    + "本周期无可回验的 predictedFixes（undetermined，不自动 keep）")
            }
            let rollbackIds = results.filter { $0.action == "rollback" }.map(\.proposalId)
            if !rollbackIds.isEmpty,
               try backchecker.rollback(proposalIds: rollbackIds, cycle: cycle,
                                        lineage: lineage) != nil {
                rolledBackCount = rollbackIds.count
                violations.append("回验回滚：提案 \(rollbackIds.joined(separator: ",")) 预测未兑现")
            }
        }

        // ⑦ 合并验收通过的提案（灰度 mergeEnabled=false 时只评测不落库）。
        if !accepted.isEmpty {
            if !config.mergeEnabled {
                violations.append("合并被灰度配置禁用（canaryStage=\(config.canaryStage)）")
            } else {
                let merger = ProposalMerger(components: components, lineage: lineage,
                                            root: root)
                do {
                    _ = try merger.merge(accepted, decisions: decisions, cycle: cycle,
                                         surface: .phaseOne, dryRun: config.dryRun)
                } catch {
                    violations.append("合并失败：\(error)")
                }
            }
        }

        // ⑧ 反思 + 经验库（库实例在阶段③已创建，用于 cue 命中注入）。
        var verdicts: [Verdict] = []
        if !accepted.isEmpty {
            let reflector = ExperienceReflector(session: session(.reflector),
                                                components: components)
            do {
                let prior = try Self.loadVerdicts(cycle: cycle - 1, root: root)
                let outcome = try await reflector.reflect(
                    baseVersion: current, accepted: accepted,
                    baseSuite: baseSuite, candSuites: candSuites,
                    priorVerdicts: prior, cycle: cycle)
                verdicts = outcome.verdicts
                try persistVerdicts(verdicts, cycle: cycle)
                if let entry = outcome.experience {
                    try library.upsert(entry)
                }
                // 下一周期 cue 命中回写：本周期签名/通过行为/逐编辑归因
                // 命中库中的经验 cue 时记一次触发，净收益取本周期验收均值。
                let cues = Self.libraryCues(signatures: signatures,
                                            passingBehaviors: bundle.passingBehaviors,
                                            verdicts: verdicts)
                let gains = decisions.values.map { ($0.deltaIn + $0.deltaOut) / 2 }
                let netGain = (gains.isEmpty ? 0 : gains.reduce(0, +) / Double(gains.count))
                    - Double(rolledBackCount) * 0.05
                var triggered: Set<String> = []
                for cue in cues {
                    for entry in (try? library.query(cue: cue, topK: 2)) ?? []
                    where triggered.insert(entry.entryId).inserted {
                        try? library.recordTrigger(entryId: entry.entryId,
                                                   cycle: cycle, gain: netGain)
                    }
                }
                try library.gc(currentCycle: cycle)
                if config.promotionEnabled, let entry = outcome.experience {
                    // 用回写后的净收益晋升，避免 netGain 恒 0 导致晋升空转。
                    let refreshed = (try library.all()).first { $0.entryId == entry.entryId } ?? entry
                    try library.promoteToBase(refreshed,
                                              threshold: config.library.promoteToBaseThreshold,
                                              cycle: cycle)
                }
            } catch {
                violations.append("反思异常：\(error)")
            }
        } else {
            // 无验收提案也要让 cue 命中生效（历史经验被再次触发）。
            let cues = Self.libraryCues(signatures: signatures,
                                        passingBehaviors: bundle.passingBehaviors)
            for cue in cues {
                for entry in (try? library.query(cue: cue, topK: 2)) ?? [] {
                    try? library.recordTrigger(entryId: entry.entryId,
                                               cycle: cycle, gain: 0)
                }
            }
            try? library.gc(currentCycle: cycle)
        }

        // ⑨ 退役记账 + 收尾。
        for probe in evaluatedProbes {
            _ = try? registry.recordOutcome(probeId: probe.spec.probeId,
                                            passed: baseSuite.probePassed(probe.spec.probeId),
                                            saturationCycles: config.probes.saturationCycles)
        }
        CycleCheckpointStore.remove(cycle: cycle, root: root)
        scheduler.markCycleEnded()
        scheduler.persist()
        let hAfter = try components.currentVersion()
        let report = CycleReport(
            cycle: cycle,
            probesRun: trajectories.count,
            signaturesMined: signatures.count,
            proposals: proposals.count,
            passedValidity: candidates.count,
            accepted: accepted.count,
            rolledBack: rolledBackCount,
            hBefore: current,
            hAfter: hAfter,
            librarySize: (try? library.all().count) ?? 0,
            novelFindings: designed.filter { $0.spec.tier == .novel }.map { $0.spec.probeId },
            violations: violations)
        let audit = CycleAudit(
            createdAt: Self.timestamp(),
            baseSuite: baseSuite,
            candSuites: candSuites,
            perProbe: Self.perProbeScores(base: baseSuite, candidates: candSuites),
            decisions: decisions,
            signTests: signTests,
            backcheck: backcheckResults,
            config: config,
            fixtures: Self.fixtureFingerprints(probes: evaluatedProbes),
            llmOutputs: outputRecorder.snapshot())
        try persistReport(report, audit: audit)
        return CycleOutcome(report: report, acceptedProposals: accepted,
                            acceptedDecisions: decisions, verdicts: verdicts,
                            backcheck: backcheckResults, audit: audit)
    }

    // MARK: 引导

    private func ensureBootstrapped() throws {
        try RSIWorkspace.bootstrap()
        let version = try components.ensureDefaultTree()
        // 固定探针注册（幂等；holdout 与探针规格一致）。
        for fp in fixedProbes {
            if try registry.status(of: fp.spec.probeId) == nil {
                try registry.register(ProbeStatus(probeId: fp.spec.probeId,
                                                  tier: .fixed,
                                                  holdout: fp.spec.holdout))
            }
        }
        // lineage append 与 current 链接更新分两步落盘：启动时先校验一致性，
        // 再让组件 current 链接与谱系当前节点对齐。
        try lineage.validateIntegrity()
        if try lineage.current() == nil {
            try lineage.append(LineageNode(version: version, parent: nil, cycle: 0,
                                           appliedProposals: [], deltaIn: 0, deltaOut: 0,
                                           decision: "initial",
                                           timestamp: Self.timestamp()))
        }
        try components.reconcileCurrentLink(with: lineage)
    }

    private func session(_ role: SessionRole) -> RoleSession {
        RoleSession(role: role, llm: llm, temperature: role.temperature(in: config))
    }

    // MARK: ① 探针设计（A + B）

    private func designProbes(cycle: Int,
                              violations: inout [String],
                              extraTrajectories: [Trajectory]) async throws -> [FixedProbe] {
        let nTargeted = max(config.probes.targetedPerCycle, 0)
        let nNovel = max(config.probes.novelPerCycle, 0)
        guard nTargeted + nNovel > 0 else { return [] }
        let priorSignatures = (try? Self.loadSignatures(cycle: cycle - 1, root: root)) ?? []
        // 新颖探针选题锚点：用户真实历史主题（素材为空时模板回落领域简报）。
        let themes = UserTrajectorySource.themeSamples(from: extraTrajectories)
        let designer = ProbeDesigner(session: session(.probeDesigner))
        let specs: [ProbeSpec]
        do {
            specs = try await designer.design(
                signatures: priorSignatures,
                existing: try registry.all(),
                domainBrief: domainBrief,
                nTargeted: nTargeted, nNovel: nNovel,
                budget: config.defaultProbeBudget, cycle: cycle,
                novelHoldoutRatio: config.probes.novelHoldoutRatio,
                historyThemes: themes)
        } catch {
            violations.append("探针设计异常：\(error)")
            return []
        }
        if specs.isEmpty {
            violations.append("探针设计产出 0 个有效探针"
                              + "（请求 定向 \(nTargeted) + 新颖 \(nNovel)，全部被确定性校验丢弃）")
        }
        let checkerWriter = CheckerWriter(session: session(.checkerWriter))
        var out: [FixedProbe] = []
        for spec in specs {
            do {
                let checkerSpec = try await checkerWriter.write(spec: spec)
                try persistProbeArtifacts(spec: spec, checker: checkerSpec, cycle: cycle)
                try registry.register(spec)
                out.append(FixedProbe(spec: spec, fixtureFiles: [:],
                                      checker: DeclarativeChecker.makeChecker(checkerSpec)))
            } catch {
                violations.append("探针 \(spec.probeId) 检查器编写/落账异常：\(error)")
            }
        }
        return out
    }

    /// 本周期评测顺序：定向探针（复现已知弱点，held-in 改进信号）→ 其余新设计探针
    /// → 固定探针（held-out 回归哨兵）。
    ///
    /// 顺序决定价值：预算闸门按顺序截断，而 30 个固定探针 × reps 恰好等于默认
    /// 预算 60 —— 旧顺序（固定在前）下定向/新颖探针**从未被执行过**，held-in
    /// 分集恒空、非回归门长期降级、提案者只能引用从未跑过的探针做预测。
    /// 固定探针按周期轮转起点，避免闸门总是截掉同一批尾部哨兵（哨兵长期不评测
    /// = 回归检测形同虚设）。
    static func evalOrder(fixed: [FixedProbe], designed: [FixedProbe],
                          cycle: Int) -> [FixedProbe] {
        let targeted = designed.filter { $0.spec.tier == .targeted }
        let others = designed.filter { $0.spec.tier != .targeted }
        guard !fixed.isEmpty else { return targeted + others }
        let offset = ((cycle % fixed.count) + fixed.count) % fixed.count
        let rotated = Array(fixed[offset...] + fixed[..<offset])
        return targeted + others + rotated
    }

    /// 被抢占取消的轨迹（用户交互打断），不构成 harness 好坏证据。
    static func isCancelled(_ trajectory: Trajectory) -> Bool {
        trajectory.terminalState.exit == "cancelled"
    }

    /// 按倍率缩放探针预算（clamp 0.5…5.0；单项秒数上限 900s，防止极端配置）。
    /// 缩放只影响执行预算，不改变任务规格与检查器。
    static func scaledProbes(_ probes: [FixedProbe], factor: Double) -> [FixedProbe] {
        let f = min(5.0, max(0.5, factor))
        guard abs(f - 1.0) > 0.001 else { return probes }
        return probes.map { probe in
            var spec = probe.spec
            spec.budget = ProbeBudget(
                maxTurns: max(1, Int(Double(spec.budget.maxTurns) * f)),
                maxSeconds: min(900, max(30, Int(Double(spec.budget.maxSeconds) * f))),
                maxToolCalls: max(1, Int(Double(spec.budget.maxToolCalls) * f)))
            return FixedProbe(spec: spec, fixtureFiles: probe.fixtureFiles,
                              checker: probe.checker)
        }
    }

    // MARK: 检查点

    private func saveCheckpoint(cycle: Int, trajectories: [Trajectory],
                                completed: Set<String>) throws {
        try CycleCheckpointStore.save(
            CycleCheckpoint(cycle: cycle, trajectories: trajectories,
                            completedProbeIds: completed.sorted(),
                            savedAt: Self.timestamp()),
            root: root)
    }

    // MARK: 经验 cue / 审计明细

    /// 下一周期用于命中经验库的 cue 文本：签名机制 + 终端原因 + 行为状态
    /// + 需保留行为 + 逐编辑归因。全部来自观测证据，不含验收阈值/held-out。
    static func libraryCues(signatures: [FailureSignature],
                            passingBehaviors: [String],
                            verdicts: [Verdict] = []) -> [String] {
        var out: [String] = []
        var seen: Set<String> = []
        func append(_ text: String) {
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed).inserted else { return }
            out.append(trimmed)
        }
        for sig in signatures {
            append(sig.m)
            append(sig.c)
            append(sig.q)
        }
        passingBehaviors.forEach(append)
        for verdict in verdicts {
            append(verdict.change)
            append(verdict.observed)
        }
        return out
    }

    static func perProbeScores(base: SuiteResult,
                               candidates: [String: SuiteResult]) -> [CycleAudit.ProbeScore] {
        var rows: [CycleAudit.ProbeScore] = []
        for (splitRaw, scores) in base.report.splitScores {
            guard let split = Split(rawValue: splitRaw) else { continue }
            for (probeId, baseScore) in scores {
                var cand: [String: Double] = [:]
                for (proposalId, suite) in candidates {
                    guard let value = suite.report.probeScore(probeId, split: split) else { continue }
                    cand[proposalId] = value
                }
                rows.append(CycleAudit.ProbeScore(
                    probeId: probeId, split: splitRaw, base: baseScore,
                    candidates: cand,
                    deltas: cand.mapValues { $0 - baseScore }))
            }
        }
        return rows.sorted { ($0.split, $0.probeId) < ($1.split, $1.probeId) }
    }

    static func fixtureFingerprints(probes: [FixedProbe]) -> [CycleAudit.FixtureFingerprint] {
        probes.map { probe in
            let files = probe.fixtureFiles.keys.sorted()
            var payload = ""
            for name in files {
                payload += name + "\u{0}" + (probe.fixtureFiles[name] ?? "") + "\u{1}"
            }
            let digest = SHA256.hash(data: Data(payload.utf8))
            return CycleAudit.FixtureFingerprint(
                probeId: probe.spec.probeId, files: files,
                sha256Prefix: digest.map { String(format: "%02x", $0) }.joined())
        }
    }

    // MARK: 套件聚合

    /// 从一组轨迹聚合出 SuiteResult（基线套件；与 CandidateEvaluator 的
    /// EvalReport 结构一致，供非回归门与反思直接比较）。
    static func suite(from trajectories: [Trajectory], version: String,
                      probes: [FixedProbe], reps: Int) -> SuiteResult {
        let holdoutByProbe = Dictionary(uniqueKeysWithValues:
            probes.map { ($0.spec.probeId, $0.spec.holdout) })
        var splitScores: [String: [String: Double]] = [:]
        for probeId in Set(trajectories.map(\.probeId)) {
            let scores = trajectories.filter { $0.probeId == probeId }.map(\.check.score)
            guard !scores.isEmpty else { continue }
            let mean = scores.reduce(0, +) / Double(scores.count)
            let split = (holdoutByProbe[probeId] ?? false) ? Split.heldOut : Split.heldIn
            var map = splitScores[split.rawValue] ?? [:]
            map[probeId] = mean
            splitScores[split.rawValue] = map
        }
        var aggregate: [String: Double] = [:]
        for split in Split.allCases {
            guard let scores = splitScores[split.rawValue], !scores.isEmpty else { continue }
            aggregate[split.rawValue] = scores.values.reduce(0, +) / Double(scores.count)
        }
        let report = EvalReport(harnessVersion: version, splitScores: splitScores,
                                aggregate: aggregate, reps: reps)
        return SuiteResult(report: report, trajectories: trajectories)
    }

    // MARK: 账本持久化

    private func probesLedgerDir(cycle: Int) -> URL {
        root.appendingPathComponent(String(format: "ledger/probes/cycle_%04d", cycle),
                                    isDirectory: true)
    }

    private func persistProbeArtifacts(spec: ProbeSpec, checker: CheckerSpec,
                                       cycle: Int) throws {
        let dir = probesLedgerDir(cycle: cycle)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(spec).write(to: dir.appendingPathComponent("\(spec.probeId).spec.json"),
                                       options: .atomic)
        try encoder.encode(checker).write(to: dir.appendingPathComponent("\(spec.probeId).checker.json"),
                                          options: .atomic)
    }

    /// 从账本加载本周期设计的探针（中断续跑路径）。
    static func loadCycleProbes(cycle: Int, root: URL) throws -> [FixedProbe] {
        let dir = root.appendingPathComponent(
            String(format: "ledger/probes/cycle_%04d", cycle), isDirectory: true)
        let fm = FileManager.default
        guard fm.fileExists(atPath: dir.path),
              let items = try? fm.contentsOfDirectory(at: dir,
                                                      includingPropertiesForKeys: nil) else {
            return []
        }
        let decoder = JSONDecoder()
        var out: [FixedProbe] = []
        for item in items where item.pathExtension == "json"
            && item.lastPathComponent.hasSuffix(".spec.json") {
            guard let spec = try? decoder.decode(ProbeSpec.self, from: Data(contentsOf: item)) else {
                continue
            }
            let checkerURL = item.deletingPathExtension()
                .appendingPathExtension("checker.json")
            guard let checker = try? decoder.decode(CheckerSpec.self,
                                                    from: Data(contentsOf: checkerURL)) else {
                continue
            }
            out.append(FixedProbe(spec: spec, fixtureFiles: [:],
                                  checker: DeclarativeChecker.makeChecker(checker)))
        }
        return out
    }

    private static func loadSignatures(cycle: Int, root: URL) throws -> [FailureSignature] {
        let url = root.appendingPathComponent(
            String(format: "signatures/signatures_cycle_%04d.json", cycle))
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url) else { return [] }
        return (try? JSONDecoder().decode([FailureSignature].self, from: data)) ?? []
    }

    private func persistProposals(_ proposals: [Proposal], cycle: Int) throws {
        let dir = root.appendingPathComponent("ledger", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(proposals).write(to:
            dir.appendingPathComponent(String(format: "proposals_cycle_%04d.json", cycle)),
            options: .atomic)
    }

    private static func loadMergeRecord(cycle: Int,
                                        root: URL) throws -> ProposalMerger.MergeRecord? {
        let url = root.appendingPathComponent(
            String(format: "proposals/merge_cycle_%04d.json", cycle))
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(ProposalMerger.MergeRecord.self, from: data)
    }

    /// 从历史提案账本 + 合并记录重建编辑历史（供提案者避免重蹈覆辙）。
    static func buildEditHistory(upToCycle cycle: Int, root: URL) throws -> EditHistory {
        let fm = FileManager.default
        let ledgerDir = root.appendingPathComponent("ledger", isDirectory: true)
        var acceptedIds = Set<String>()
        let proposalFiles = (try? fm.contentsOfDirectory(at: ledgerDir,
                                                         includingPropertiesForKeys: nil)) ?? []
        for file in proposalFiles {
            let name = file.lastPathComponent
            guard name.hasPrefix("proposals_cycle_"), name.hasSuffix(".json") else { continue }
            let fileCycle = Int(name
                .replacingOccurrences(of: "proposals_cycle_", with: "")
                .replacingOccurrences(of: ".json", with: "")) ?? 0
            guard fileCycle < cycle else { continue }
            let proposals = (try? JSONDecoder().decode([Proposal].self,
                                                       from: Data(contentsOf: file))) ?? []
            for p in proposals {
                if let record = try? loadMergeRecord(cycle: fileCycle, root: root),
                   record.proposalIds.contains(p.proposalId) {
                    acceptedIds.insert(p.proposalId)
                }
            }
        }
        // 逐提案展开为编辑历史条目。
        var entries: [EditHistoryEntry] = []
        for file in proposalFiles {
            let name = file.lastPathComponent
            guard name.hasPrefix("proposals_cycle_"), name.hasSuffix(".json") else { continue }
            let fileCycle = Int(name
                .replacingOccurrences(of: "proposals_cycle_", with: "")
                .replacingOccurrences(of: ".json", with: "")) ?? 0
            guard fileCycle < cycle else { continue }
            let proposals = (try? JSONDecoder().decode([Proposal].self,
                                                       from: Data(contentsOf: file))) ?? []
            for p in proposals {
                let outcome = acceptedIds.contains(p.proposalId) ? "accepted" : "rejected"
                for e in p.edits {
                    entries.append(EditHistoryEntry(proposalId: p.proposalId,
                                                    component: e.component,
                                                    filePath: e.filePath, op: e.op,
                                                    outcome: outcome,
                                                    cycle: fileCycle))
                }
            }
        }
        return EditHistory(entries: entries)
    }

    private static func loadVerdicts(cycle: Int, root: URL) throws -> [Verdict] {
        let url = root.appendingPathComponent(
            String(format: "ledger/verdicts_cycle_%04d.json", cycle))
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url) else { return [] }
        return (try? JSONDecoder().decode([Verdict].self, from: data)) ?? []
    }

    private func persistVerdicts(_ verdicts: [Verdict], cycle: Int) throws {
        let dir = root.appendingPathComponent("ledger", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(verdicts).write(to:
            dir.appendingPathComponent(String(format: "verdicts_cycle_%04d.json", cycle)),
            options: .atomic)
    }

    /// CycleReport 仍是摘要（reports/cycle_NNNN.json，nextCycleNumber 依赖该命名）；
    /// 可重放明细放 reports/cycle_NNNN/：套件、逐 probe 分数/差值、p 值、
    /// 回验结果、配置快照、fixture 哈希与 LLM 原始输出摘要。
    private func persistReport(_ report: CycleReport, audit: CycleAudit? = nil) throws {
        let reportsDir = root.appendingPathComponent("reports", isDirectory: true)
        try FileManager.default.createDirectory(at: reportsDir, withIntermediateDirectories: true)
        try Self.writeJSON(report, to: reportsDir.appendingPathComponent(
            String(format: "cycle_%04d.json", report.cycle)))
        guard let audit else { return }
        let detailDir = reportsDir.appendingPathComponent(
            String(format: "cycle_%04d", report.cycle), isDirectory: true)
        try FileManager.default.createDirectory(at: detailDir, withIntermediateDirectories: true)
        try Self.writeJSON(report, to: detailDir.appendingPathComponent("report.json"))
        try Self.writeJSON(audit.baseSuite, to: detailDir.appendingPathComponent("base_suite.json"))
        try Self.writeJSON(audit.candSuites, to: detailDir.appendingPathComponent("cand_suites.json"))
        try Self.writeJSON(audit.perProbe, to: detailDir.appendingPathComponent("per_probe.json"))
        try Self.writeJSON(audit.signTests, to: detailDir.appendingPathComponent("sign_tests.json"))
        try Self.writeJSON(audit.decisions, to: detailDir.appendingPathComponent("decisions.json"))
        try Self.writeJSON(audit.backcheck, to: detailDir.appendingPathComponent("backcheck.json"))
        try Self.writeJSON(audit.config, to: detailDir.appendingPathComponent("config.json"))
        try Self.writeJSON(audit.fixtures, to: detailDir.appendingPathComponent("fixtures.json"))
        try Self.writeJSON(audit.llmOutputs, to: detailDir.appendingPathComponent("llm_outputs.json"))
        try Self.writeJSON(audit, to: detailDir.appendingPathComponent("audit.json"))
    }

    private static func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(value).write(to: url, options: .atomic)
    }

    private static func timestamp() -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: Date())
    }
}
