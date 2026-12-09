import Foundation

// MARK: - 候选评测器（SPAR §8 evaluation/evaluator.py，九阶段⑤前半）
// 对指定 harness 版本在全部活跃探针（held-in + held-out）上各跑 reps 次重复，
// 逐探针聚合平均分产出 EvalReport；同时返回全部轨迹供回验/归因。
// 探针执行单元复用 FixedProbe 形态（spec + fixture + checker），
// targeted / novel 探针由上层以同样形态注入。退役探针自动跳过。

public final class CandidateEvaluator: Sendable {
    private let executor: ProbeExecutor
    private let registry: ProbeRegistry
    private let sandboxesRoot: URL

    public init(executor: ProbeExecutor, registry: ProbeRegistry,
                sandboxesRoot: URL = RSIWorkspace.sandboxes) {
        self.executor = executor
        self.registry = registry
        self.sandboxesRoot = sandboxesRoot
    }

    /// 全量评测：分集按 spec.holdout 划分；同探针的 reps 次重复并行执行（独立沙盒）。
    /// 单次 run 抛错（沙盒/环境异常）记入 violations 并按 0 分处理，不中断整体。
    /// `maxParallel` 限制同时在跑的 rep 数（<=0 = 不限，保持旧行为）：同一模型实例上
    /// 堆并发会互相拖慢并放大显存压力，串行化到配置值才能让评测时间可预期。
    public func evaluate(harnessVersion: String, probes: [FixedProbe],
                         reps: Int, maxParallel: Int = 0) async throws -> SuiteResult {
        // 退役探针不参与评测（上层选择探针集时已过滤；此处再查注册表兜底）。
        var active: [FixedProbe] = []
        for probe in probes {
            if try registry.status(of: probe.spec.probeId)?.retired == true { continue }
            active.append(probe)
        }

        var splitScores: [String: [String: Double]] = [:]
        var trajectories: [Trajectory] = []
        var violations: [String] = []

        for probe in active {
            let fixtureDir = try Self.materializeFixtures(probe.fixtureFiles)
            defer { fixtureDir.map { try? FileManager.default.removeItem(at: $0) } }

            var repScores: [Double] = []
            var repTrajectories: [Trajectory] = []
            try await withThrowingTaskGroup(of: (Trajectory?, String?).self) { group in
                // 并发上限：先塞满窗口，每完成一个再补一个（保持「独立沙盒并行」，
                // 只是不再一次性把所有 rep 压到同一个模型实例上）。
                let limit = maxParallel > 0 ? maxParallel : Int.max
                var pending = Array(1...max(reps, 1))
                func addNext(_ group: inout ThrowingTaskGroup<(Trajectory?, String?), Error>) {
                    guard let rep = pending.first else { return }
                    pending.removeFirst()
                    group.addTask {
                        do {
                            let t = try await self.executor.run(
                                spec: probe.spec, harnessVersion: harnessVersion,
                                rep: rep, fixtureDir: fixtureDir,
                                sandboxesRoot: self.sandboxesRoot,
                                checker: probe.checker)
                            return (t, nil)
                        } catch {
                            return (nil, "探针 \(probe.spec.probeId) rep\(rep) 异常: \(error)")
                        }
                    }
                }
                for _ in 0..<min(limit, pending.count) {
                    addNext(&group)
                }
                for try await (trajectory, error) in group {
                    if let error {
                        violations.append(error)
                        repScores.append(0)
                    } else {
                        repTrajectories.append(trajectory!)
                        TrajectoryLog.append(trajectory!)
                        repScores.append(trajectory!.check.score)
                    }
                    addNext(&group)
                }
            }
            trajectories.append(contentsOf: repTrajectories)

            let split: Split = probe.spec.holdout ? .heldOut : .heldIn
            let mean = repScores.isEmpty ? 0 : repScores.reduce(0, +) / Double(repScores.count)
            var scores = splitScores[split.rawValue] ?? [:]
            scores[probe.spec.probeId] = mean
            splitScores[split.rawValue] = scores
        }

        var aggregate: [String: Double] = [:]
        for split in Split.allCases {
            let scores = splitScores[split.rawValue] ?? [:]
            guard !scores.isEmpty else { continue }
            aggregate[split.rawValue] = scores.values.reduce(0, +) / Double(scores.count)
        }

        let report = EvalReport(harnessVersion: harnessVersion,
                                splitScores: splitScores, aggregate: aggregate,
                                reps: max(reps, 1))
        return SuiteResult(report: report, trajectories: trajectories,
                           violations: violations)
    }

    /// fixture 文件树物化为临时目录（与 ValidityGate 同构；空 fixture 返回 nil）。
    static func materializeFixtures(_ files: [String: String]) throws -> URL? {
        guard !files.isEmpty else { return nil }
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-eval-\(UUID().uuidString.prefix(8))",
                                    isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for (relativePath, content) in files {
            let target = dir.appendingPathComponent(relativePath)
            try FileManager.default.createDirectory(at: target.deletingLastPathComponent(),
                                                    withIntermediateDirectories: true)
            try content.data(using: .utf8)!.write(to: target, options: .atomic)
        }
        return dir
    }
}
