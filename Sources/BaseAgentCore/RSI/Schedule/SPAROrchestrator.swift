import Foundation

// MARK: - SPAR 编排器（九阶段周期引擎）
// 单模型 · 空闲后台 · 自探测改进 harness 的周期编排：
//   ① 探针设计（A + B）→ 评测集执行（探针边界检查点/用户交互抢占）
//   ② 失败挖掘（D）→ ③ 提案（E）→ ④ 确定性门
//   ⑤ 候选评测 + 非回归门 → ⑥ 上周期回验/回滚 → ⑦ 合并
//   ⑧ 反思（F）+ 经验库（upsert/GC/晋升）→ ⑨ 退役记账 + 周期报告
// 空闲调度由 IdleScheduler 驱动：周期执行期间发生用户交互 ⇒ 在最近一个
// 探针边界存检查点并中断，下次空闲续跑（跳过已完成探针，从挖掘阶段继续）。

public final class SPAROrchestrator: Sendable {

    /// 一次周期运行的完整结果。
    public struct CycleOutcome: Sendable {
        public var report: CycleReport
        public var acceptedProposals: [Proposal]
        public var acceptedDecisions: [String: AcceptanceDecision]
        public var verdicts: [Verdict]

        public init(report: CycleReport, acceptedProposals: [Proposal],
                    acceptedDecisions: [String: AcceptanceDecision],
                    verdicts: [Verdict]) {
            self.report = report
            self.acceptedProposals = acceptedProposals
            self.acceptedDecisions = acceptedDecisions
            self.verdicts = verdicts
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

    public init(config: SPARConfig, llm: RSILLM, runner: HeadlessAgentRunner,
                components: HarnessComponents, lineage: Lineage,
                registry: ProbeRegistry, scheduler: IdleScheduler,
                root: URL = RSIWorkspace.root,
                fixedProbes: [FixedProbe] = FixedProbeBank.all,
                domainBrief: String = "",
                smokeProbe: FixedProbe? = nil,
                sandboxesRoot: URL = RSIWorkspace.sandboxes) {
        self.config = config
        self.llm = llm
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
        try ensureBootstrapped()
        let startInteraction = scheduler.lastInteractionAt
        var violations: [String] = []
        var trajectories: [Trajectory] = []
        var completed = Set<String>()

        // 恢复检查点：同周期中断续跑（已跑轨迹与已完成探针复用）。
        let checkpoint = try CycleCheckpointStore.load(cycle: cycle, root: root)
        if let checkpoint {
            trajectories = checkpoint.trajectories
            completed = Set(checkpoint.completedProbeIds)
        }

        // ① 探针设计（仅新周期；续跑时从账本加载）+ 基线评测（探针边界抢占检查）。
        let designed: [FixedProbe]
        if checkpoint != nil {
            designed = try Self.loadCycleProbes(cycle: cycle, root: root)
        } else {
            designed = try await designProbes(cycle: cycle, violations: &violations,
                                              extraTrajectories: extraTrajectories)
        }
        let evalProbes = Self.activeProbes(fixed: fixedProbes, designed: designed)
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
            var repsDone = 0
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
                    repsDone += 1
                } catch {
                    violations.append("探针 \(probe.spec.probeId) rep\(rep) 异常: \(error)")
                }
            }
            if repsDone > 0 { completed.insert(probe.spec.probeId) }
            // 探针边界检查点：整体落账，续跑从挖掘阶段继续。
            try saveCheckpoint(cycle: cycle, trajectories: trajectories,
                               completed: completed)
        }

        // 循环结束后的收尾抢占检查：交互可能发生在最后一个探针执行期间。
        if !preempted && scheduler.lastInteractionAt != startInteraction {
            preempted = true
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
        let signatures = try await miner.mine(trajectories + extraTrajectories,
                                              cycle: cycle)
        let bundle = miner.buildEvidenceBundle(signatures: signatures,
                                               harnessVersion: current)

        // ③ 提案（INV/DOM 双会话）。
        let proposer = HarnessProposer(invSession: session(.proposer),
                                       domSession: session(.proposer))
        let editHistory = try Self.buildEditHistory(upToCycle: cycle, root: root)
        let proposals = try await proposer.propose(bundle: bundle,
                                                   surface: .phaseOne,
                                                   history: editHistory,
                                                   k: max(config.proposals.k, 0))
        try persistProposals(proposals, cycle: cycle)

        // ④ 确定性门：每个提案应用为候选版本并过滤。
        let gate = ValidityGate(components: components, runner: runner,
                                smokeProbe: smokeProbe, sandboxesRoot: sandboxesRoot)
        var candidates: [(proposal: Proposal, version: String)] = []
        for p in proposals {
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
        var accepted: [Proposal] = []
        var decisions: [String: AcceptanceDecision] = [:]
        var candSuites: [String: SuiteResult] = [:]
        for item in candidates {
            let suite = try await evaluator.evaluate(harnessVersion: item.version,
                                                     probes: evaluatedProbes,
                                                     reps: reps)
            candSuites[item.proposal.proposalId] = suite
            let decision = nrGate.decide(base: baseSuite.report, cand: suite.report)
            if decision.accepted {
                accepted.append(item.proposal)
                decisions[item.proposal.proposalId] = decision
            }
        }

        // ⑥ 上一周期合并的回验与回滚。
        let backchecker = PredictionBackchecker(components: components,
                                                rollbackEnabled: config.rollbackEnabled)
        var rolledBackCount = 0
        if let record = try Self.loadMergeRecord(cycle: cycle - 1, root: root) {
            let manifests = record.proposalIds.map {
                (proposalId: $0, manifest: record.manifest)
            }
            let results = backchecker.backcheck(manifests, current: baseSuite)
            let rollbackIds = results.filter { $0.action == "rollback" }.map(\.proposalId)
            if !rollbackIds.isEmpty,
               try backchecker.rollback(proposalIds: rollbackIds, cycle: cycle,
                                        lineage: lineage) != nil {
                rolledBackCount = rollbackIds.count
                violations.append("回验回滚：提案 \(rollbackIds.joined(separator: ",")) 预测未兑现")
            }
        }

        // ⑦ 合并验收通过的提案。
        if !accepted.isEmpty {
            let merger = ProposalMerger(components: components, lineage: lineage,
                                        root: root)
            do {
                _ = try merger.merge(accepted, decisions: decisions, cycle: cycle,
                                     surface: .phaseOne, dryRun: config.dryRun)
            } catch {
                violations.append("合并失败：\(error)")
            }
        }

        // ⑧ 反思 + 经验库。
        let library = ExperienceLibrary(root: root, config: config,
                                        components: components, lineage: lineage)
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
                    try library.gc(currentCycle: cycle)
                    try library.promoteToBase(entry,
                                              threshold: config.library.promoteToBaseThreshold,
                                              cycle: cycle)
                }
            } catch {
                violations.append("反思异常：\(error)")
            }
        } else {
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
        let report = CycleReport(
            cycle: cycle,
            probesRun: trajectories.count,
            signaturesMined: signatures.count,
            proposals: proposals.count,
            passedValidity: candidates.count,
            accepted: accepted.count,
            rolledBack: rolledBackCount,
            hBefore: current,
            hAfter: try components.currentVersion(),
            librarySize: (try? library.all().count) ?? 0,
            novelFindings: designed.filter { $0.spec.tier == .novel }.map { $0.spec.probeId },
            violations: violations)
        try persistReport(report)
        return CycleOutcome(report: report, acceptedProposals: accepted,
                            acceptedDecisions: decisions, verdicts: verdicts)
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
        if try lineage.current() == nil {
            try lineage.append(LineageNode(version: version, parent: nil, cycle: 0,
                                           appliedProposals: [], deltaIn: 0, deltaOut: 0,
                                           decision: "initial",
                                           timestamp: Self.timestamp()))
        }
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

    private static func activeProbes(fixed: [FixedProbe],
                                     designed: [FixedProbe]) -> [FixedProbe] {
        fixed + designed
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

    private func persistReport(_ report: CycleReport) throws {
        let dir = root.appendingPathComponent("reports", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(report).write(to:
            dir.appendingPathComponent(String(format: "cycle_%04d.json", report.cycle)),
            options: .atomic)
    }

    private static func timestamp() -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: Date())
    }
}
