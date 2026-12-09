import Foundation

// MARK: - 非回归门（SPAR §8 evaluation/acceptance.py，九阶段⑤后半）
// 决定候选版本是否被接受：
//   di  = mean(cand.held_in)  − mean(base.held_in)
//   dho = mean(cand.held_out) − mean(base.held_out)
//   accept ⇔ di ≥ minDelta ∧ dho ≥ minDelta ∧ max(di, dho) > minDelta
//            ∧ ¬显著回归
// 显著性检验：逐探针配对符号检验（纯 Swift 二项分布，无外部依赖）——
// 共同探针的分数差（cand − base）剔除零差后，负差个数占比显著
// （双侧二项 p < pThreshold）且均值方向为负 ⇒ 回归。

/// 单个分集的逐探针配对符号检验明细（落周期审计用）。
public struct SignTestResult: Codable, Sendable, Equatable {
    public var split: String
    public var pairs: Int
    public var negative: Int
    public var p: Double
    public var meanDelta: Double

    public init(split: String, pairs: Int, negative: Int, p: Double, meanDelta: Double) {
        self.split = split
        self.pairs = pairs
        self.negative = negative
        self.p = p
        self.meanDelta = meanDelta
    }
}

public final class NonRegressionGate: Sendable {
    private let minDelta: Double
    private let pThreshold: Double
    /// 显式放宽：仅当双方都缺 held-in、且都具备 held-out 时，
    /// 才允许按 held-out 单独判定；默认 false 保持原有双分集语义。
    private let allowMissingHeldIn: Bool

    public init(minDelta: Double = 0.0, pThreshold: Double = 0.05,
                allowMissingHeldIn: Bool = false) {
        self.minDelta = minDelta
        self.pThreshold = pThreshold
        self.allowMissingHeldIn = allowMissingHeldIn
    }

    public func decide(base: EvalReport, cand: EvalReport) -> AcceptanceDecision {
        let baseOut = base.mean(.heldOut)
        let candOut = cand.mean(.heldOut)
        let baseIn = base.mean(.heldIn)
        let candIn = cand.mean(.heldIn)
        let heldOutOnly = allowMissingHeldIn
            && baseIn == nil && candIn == nil
            && baseOut != nil && candOut != nil
        guard heldOutOnly || (baseIn != nil && candIn != nil && baseOut != nil && candOut != nil) else {
            return AcceptanceDecision(accepted: false, deltaIn: 0, deltaOut: 0,
                                      significantRegression: false,
                                      reason: "分集数据缺失：held-in/held-out 聚合分必须齐全"
                                        + (allowMissingHeldIn
                                           ? "（无 held-in 显式模式要求双方均无 held-in 且 held-out 齐全）"
                                           : ""))
        }
        let di = heldOutOnly ? 0 : (candIn! - baseIn!)
        let dho = candOut! - baseOut!
        let prefix = heldOutOnly
            ? "无 held-in，按 held-out 单独判定（显式模式）；" : ""

        if significantRegression(base: base, cand: cand) {
            return AcceptanceDecision(
                accepted: false, deltaIn: di, deltaOut: dho,
                significantRegression: true,
                reason: prefix + String(format: "显著负向回归（逐探针符号检验 p < %.3f）", pThreshold))
        }
        guard heldOutOnly ? dho >= minDelta : (di >= minDelta && dho >= minDelta) else {
            return AcceptanceDecision(
                accepted: false, deltaIn: di, deltaOut: dho,
                significantRegression: false,
                reason: prefix + String(format: "聚合分差不足：di=%.3f, dho=%.3f，需均 ≥ %.3f",
                                        di, dho, minDelta))
        }
        guard dho > minDelta || (!heldOutOnly && di > minDelta) else {
            return AcceptanceDecision(accepted: false, deltaIn: di, deltaOut: dho,
                                      significantRegression: false,
                                      reason: prefix + "无净提升（max(di, dho) 未超过阈值）")
        }
        return AcceptanceDecision(accepted: true, deltaIn: di, deltaOut: dho,
                                  significantRegression: false,
                                  reason: prefix + String(format: "通过：di=%.3f, dho=%.3f", di, dho))
    }

    /// 逐探针配对符号检验（held-in 与 held-out 各自独立判定，任一显著即回归）。
    /// 「方向为负」= 显著一侧是负差占多数（k > n−k）；正差占多数的显著尾是
    /// 改进而非回归。聚合均值是否下降由 decide 的 di/dho 条件另行把关。
    public func significantRegression(base: EvalReport, cand: EvalReport) -> Bool {
        signTests(base: base, cand: cand).contains { test in
            test.p < pThreshold && test.negative > test.pairs - test.negative
        }
    }

    /// 符号检验明细（审计落盘 + 回归判定共用同一份计算）。
    public func signTests(base: EvalReport, cand: EvalReport) -> [SignTestResult] {
        var out: [SignTestResult] = []
        for split in Split.allCases {
            guard let baseScores = base.splitScores[split.rawValue],
                  let candScores = cand.splitScores[split.rawValue] else { continue }
            var deltas: [Double] = []
            for (probeId, baseScore) in baseScores {
                guard let candScore = candScores[probeId] else { continue }
                let d = candScore - baseScore
                if d != 0 { deltas.append(d) }   // 符号检验剔除零差
            }
            guard !deltas.isEmpty else { continue }
            let n = deltas.count
            let k = deltas.filter { $0 < 0 }.count
            out.append(SignTestResult(split: split.rawValue, pairs: n, negative: k,
                                      p: Self.twoSidedBinomialP(n: n, k: k),
                                      meanDelta: deltas.reduce(0, +) / Double(n)))
        }
        return out
    }

    // MARK: 二项符号检验（纯 Swift）

    /// 双侧 p 值 = 2 × 更极端一侧的尾概率，封顶 1。
    static func twoSidedBinomialP(n: Int, k: Int) -> Double {
        guard n > 0 else { return 1 }
        return min(2 * binomialTail(n: n, k: max(k, n - k)), 1)
    }

    /// P(X ≥ k | X ~ Bin(n, 0.5))，逐项求和（探针数小，精度足够）。
    static func binomialTail(n: Int, k: Int) -> Double {
        guard n > 0 else { return 1 }
        guard k <= n else { return 0 }
        var pmf = pow(0.5, Double(n))     // pmf(0)
        var tail = 0.0
        for i in 0...n {
            if i >= k { tail += pmf }
            if i < n { pmf *= Double(n - i) / Double(i + 1) }   // pmf(i) → pmf(i+1)
        }
        return tail
    }
}
