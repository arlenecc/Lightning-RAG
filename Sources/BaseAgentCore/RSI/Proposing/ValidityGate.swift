import Foundation

// MARK: - 确定性门（SPAR §7 proposing/validity_gate.py，九阶段④）
// 在昂贵评测之前以确定性手段过滤候选：
// ① compile_all：候选树结构校验（路径/形态/模板花括号，与 HarnessComponents 同构）；
// ② load_harness：版本目录可加载（列文件成功）；
// ③ smoke_run：用脚本化/真实 runner 跑一个轻量 smoke 探针，检查器必须通过。
// 任一失败即拒（返回原因），候选不进入评测。

public final class ValidityGate: Sendable {
    private let components: HarnessComponents
    private let runner: HeadlessAgentRunner
    private let smokeProbe: FixedProbe
    private let sandboxesRoot: URL

    public init(components: HarnessComponents,
                runner: HeadlessAgentRunner,
                smokeProbe: FixedProbe,
                sandboxesRoot: URL = RSIWorkspace.sandboxes) {
        self.components = components
        self.runner = runner
        self.smokeProbe = smokeProbe
        self.sandboxesRoot = sandboxesRoot
    }

    /// 对候选版本执行确定性门。返回 (通过?, 原因)。
    public func check(candidateVersion: String) async -> (ok: Bool, reason: String) {
        // ① 树校验：结构、路径逃逸、组件形态、always-on 模板花括号。
        do {
            try components.validateTree(version: candidateVersion)
        } catch {
            return (false, "组件树校验失败: \(error)")
        }
        // ② 版本可加载：列文件成功即视为 harness 可装载。
        do {
            _ = try components.listFiles(version: candidateVersion)
        } catch {
            return (false, "harness 加载失败: \(error)")
        }
        // ③ smoke 探针：候选 harness 下必须通过最简任务（防「树合法但完全不可用」）。
        do {
            let fixtureDir = try materializeFixtures(smokeProbe.fixtureFiles)
            defer { fixtureDir.map { try? FileManager.default.removeItem(at: $0) } }
            let executor = ProbeExecutor(runner: runner)
            let trajectory = try await executor.run(
                spec: smokeProbe.spec,
                harnessVersion: candidateVersion,
                rep: 1,
                fixtureDir: fixtureDir,
                sandboxesRoot: sandboxesRoot,
                checker: smokeProbe.checker)
            guard trajectory.passed else {
                return (false, "smoke 探针 \(smokeProbe.spec.probeId) 失败: "
                        + trajectory.check.reasons.joined(separator: "; "))
            }
        } catch {
            return (false, "smoke 执行异常: \(error)")
        }
        return (true, "树校验通过 + smoke 探针 \(smokeProbe.spec.probeId) 通过")
    }

    /// 把 fixture 文件树物化为临时目录（探针沙盒复制其顶层项到 workspace）。
    private func materializeFixtures(_ files: [String: String]) throws -> URL? {
        guard !files.isEmpty else { return nil }
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("rsi-gate-\(UUID().uuidString.prefix(8))",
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
