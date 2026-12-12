import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXLLM

// MiniCPM5-15B-A2.5B（`model_type = minicpm5_moe`）的自定义 MLX 实现，编入
// BaseAgentCore；`MLXLLMService` 在加载容器前调用 `MiniCPM5MoEModel.register()`
// 把该架构注册进 `LLMTypeRegistry`。
//
// mlx-swift-lm 内置表里只有 `minicpm`（MiniCPM v1/v2/v4 稠密），没有这个
// MoE + gated attention 架构。实现严格对齐 transformers 的
// `modeling_minicpm5_moe.py`（唯一权威参考）：
//   - `q_proj` 输出 2×heads×head_dim，按 [q0, gate0, q1, gate1, ...] 交错排布；
//   - router 先 sigmoid，再加 `e_score_correction_bias` 选专家；路由权重取**未修正**
//     分数，按 `norm_topk_prob` 归一化后乘 `routed_scaling_factor`；
//   - 1 个共享专家与路由专家输出直接相加（没有 shared_expert_gate）；
//   - 前 `first_k_dense_replace` 层是稠密 MLP，其余是 MoE。

// MARK: - Configuration

/// 对照 `MiniCPM5MoEConfig`。缺失字段按 HF 默认值补齐，因此同一实现也能兼容
/// 后续小改动的同架构权重。
public struct MiniCPM5MoEConfiguration: Codable, Sendable {
    var hiddenSize: Int
    var hiddenLayers: Int
    var intermediateSize: Int
    var moeIntermediateSize: Int
    var attentionHeads: Int
    var kvHeads: Int
    var headDim: Int
    var vocabularySize: Int
    var rmsNormEps: Float
    var ropeTheta: Float
    var maxPositionEmbeddings: Int
    /// 路由专家数（HF 里的 `n_routed_experts` / `num_local_experts`）。
    var routedExperts: Int
    /// 共享专家个数；其 MLP 中间维 = `moe_intermediate_size * n_shared_experts`。
    var sharedExperts: Int
    var expertsPerToken: Int
    var firstKDenseReplace: Int
    var routedScalingFactor: Float
    var normTopkProb: Bool
    var tieWordEmbeddings: Bool
    var attentionBias: Bool
    var useGatedAttention: Bool
    var nGroup: Int
    var topkGroup: Int

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabularySize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case maxPositionEmbeddings = "max_position_embeddings"
        case routedExperts = "n_routed_experts"
        case sharedExperts = "n_shared_experts"
        case expertsPerToken = "num_experts_per_tok"
        case firstKDenseReplace = "first_k_dense_replace"
        case routedScalingFactor = "routed_scaling_factor"
        case normTopkProb = "norm_topk_prob"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case useGatedAttention = "use_gated_attention"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1_000_000
        maxPositionEmbeddings =
            try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32_768
        routedExperts = try c.decodeIfPresent(Int.self, forKey: .routedExperts) ?? 0
        sharedExperts = try c.decodeIfPresent(Int.self, forKey: .sharedExperts) ?? 1
        expertsPerToken = try c.decodeIfPresent(Int.self, forKey: .expertsPerToken) ?? 1
        firstKDenseReplace = try c.decodeIfPresent(Int.self, forKey: .firstKDenseReplace) ?? 1
        routedScalingFactor =
            try c.decodeIfPresent(Float.self, forKey: .routedScalingFactor) ?? 1.0
        normTopkProb = try c.decodeIfPresent(Bool.self, forKey: .normTopkProb) ?? true
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        useGatedAttention =
            try c.decodeIfPresent(Bool.self, forKey: .useGatedAttention) ?? true
        nGroup = try c.decodeIfPresent(Int.self, forKey: .nGroup) ?? 1
        topkGroup = try c.decodeIfPresent(Int.self, forKey: .topkGroup) ?? 1
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
            ?? (hiddenSize / attentionHeads)
    }
}

// MARK: - MLP

final class MiniCPM5MoEMLP: Module, UnaryLayer {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(dimensions: Int, hiddenDimensions: Int, bias: Bool = false) {
        _gateProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: bias)
        _upProj.wrappedValue = Linear(dimensions, hiddenDimensions, bias: bias)
        _downProj.wrappedValue = Linear(hiddenDimensions, dimensions, bias: bias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(silu(gateProj(x)) * upProj(x))
    }
}

// MARK: - Router

/// DeepSeek-V3 风格路由器：sigmoid 打分 + 选专家时加 `e_score_correction_bias`。
///
/// 属性名必须是 snake_case：MLX Swift 按属性名匹配 checkpoint 键，
/// `mlp.gate.e_score_correction_bias` 才能落到这个缓冲上（与内置 DeepseekV3 一致）。
final class MiniCPM5MoERouter: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var e_score_correction_bias: MLXArray

    private let config: MiniCPM5MoEConfiguration
    private let topK: Int

    init(config: MiniCPM5MoEConfiguration) {
        self.config = config
        self.topK = min(max(config.expertsPerToken, 1), max(config.routedExperts, 1))
        _weight.wrappedValue = zeros(
            [max(config.routedExperts, 1), config.hiddenSize], dtype: .float32)
        _e_score_correction_bias.wrappedValue = zeros(
            [max(config.routedExperts, 1)], dtype: .float32)
        super.init()
    }

    /// 返回 (专家下标 [B, L, k], 归一化但未缩放的路由权重 [B, L, k])。
    /// `routed_scaling_factor` 由 MoE block 在专家求和之后统一乘，和参考实现一致。
    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let batch = x.dim(0)
        let length = x.dim(1)
        let experts = max(config.routedExperts, 1)

        // router logits 必须保持 float32：correction bias 的数值接近 200，
        // bfloat16 无法分辨各专家之间很小的增量。
        let logits = x.asType(.float32).matmul(weight.asType(.float32).T)
        let scores = MLX.sigmoid(logits)
        var ranking = scores + e_score_correction_bias.asType(.float32)

        // HF 的 n_group / topk_group 组受限路由；1/1 时等价于全局 top-k。
        if config.topkGroup < config.nGroup, config.nGroup > 0 {
            let groups = config.nGroup
            let perGroup = experts / groups
            if perGroup > 0 {
                let grouped = ranking.reshaped(batch, length, groups, perGroup)
                let groupScores = MLX.top(grouped, k: 2, axis: -1).sum(axis: -1)
                let kept = MLX.argPartition(
                    -groupScores, kth: config.topkGroup - 1, axis: -1
                )[.ellipsis, ..<config.topkGroup]
                let mask = MLX.putAlong(
                    MLXArray.zeros(groupScores.shape, dtype: .bool),
                    MLX.stopGradient(kept),
                    values: MLXArray(true),
                    axis: -1
                )
                ranking = MLX.where(
                    mask.expandedDimensions(axis: -1), grouped, MLXArray(-Float.infinity)
                ).reshaped(batch, length, experts)
            }
        }

        let indices = MLX.stopGradient(
            MLX.argPartition(-ranking, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        var weights = MLX.takeAlong(scores, indices, axis: -1)
        if topK > 1, config.normTopkProb {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-20)
        }
        return (indices, weights)
    }
}

// MARK: - MoE 块

final class MiniCPM5MoEBlock: Module, UnaryLayer {
    @ModuleInfo(key: "gate") var gate: MiniCPM5MoERouter
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: MiniCPM5MoEMLP
    let routedScalingFactor: Float

    init(config: MiniCPM5MoEConfiguration) {
        let experts = max(config.routedExperts, 1)
        _gate.wrappedValue = MiniCPM5MoERouter(config: config)
        self.routedScalingFactor = config.routedScalingFactor
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: experts
        )
        _sharedExperts.wrappedValue = MiniCPM5MoEMLP(
            dimensions: config.hiddenSize,
            hiddenDimensions: config.moeIntermediateSize * max(config.sharedExperts, 1)
        )
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = gate(x)
        let routed = switchMLP(x, indices)
        var y = weightedExpertSum(routed, weights)
        y = (y * routedScalingFactor).asType(routed.dtype)
        return y + sharedExperts(x)
    }
}

// MARK: - Attention

final class MiniCPM5MoEAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let useGatedAttention: Bool

    /// 同时产出 query 与 attention 输出门（参考实现里叫 `q_gate_proj`，
    /// MLX 权重沿用 `q_proj` 命名）。
    @ModuleInfo(key: "q_proj") var qGateProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let rope: RoPE

    init(_ config: MiniCPM5MoEConfiguration) {
        self.heads = config.attentionHeads
        self.kvHeads = config.kvHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self.useGatedAttention = config.useGatedAttention

        _qGateProj.wrappedValue = Linear(
            config.hiddenSize,
            config.attentionHeads * config.headDim * (config.useGatedAttention ? 2 : 1),
            bias: config.attentionBias)
        _kProj.wrappedValue = Linear(
            config.hiddenSize, config.kvHeads * config.headDim, bias: config.attentionBias)
        _vProj.wrappedValue = Linear(
            config.hiddenSize, config.kvHeads * config.headDim, bias: config.attentionBias)
        _oProj.wrappedValue = Linear(
            config.attentionHeads * config.headDim, config.hiddenSize,
            bias: config.attentionBias)

        // rope_scaling 为 null，走默认 RoPE（整头维度旋转，rotate_half 语义）。
        self.rope = RoPE(
            dimensions: config.headDim, traditional: false, base: config.ropeTheta)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)

        var queries: MLXArray
        var gate: MLXArray?
        if useGatedAttention {
            // checkpoint 的 q_proj 按 [q0, gate0, q1, gate1, ...] 交错排布，
            // 不是「前半 query、后半 gate」。参考实现按此切片，输出才正确。
            let queryGate = qGateProj(x).reshaped(B, L, heads, 2 * headDim)
            queries = queryGate[.ellipsis, 0..<headDim]
            gate = queryGate[.ellipsis, headDim..<(2 * headDim)]
        } else {
            queries = qGateProj(x).reshaped(B, L, heads, headDim)
        }

        let keys = kProj(x).reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        // q/k 必须先从 [B,L,heads,head_dim] 转成 [B,heads,L,head_dim]：
        // attentionWithCacheUpdate 按这个布局返回，随后 transpose 回来才能和
        // gate 的 [B,L,heads,head_dim] 相乘。head 数 == L 时旧代码碰巧能过。
        let q = applyRotaryPosition(
            rope, to: queries.transposed(0, 2, 1, 3), offset: offset)
        let k = applyRotaryPosition(rope, to: keys, offset: offset)

        let out = attentionWithCacheUpdate(
            queries: q, keys: k, values: values,
            cache: cache, scale: scale, mask: mask)

        var output = out.transposed(0, 2, 1, 3)
        if let gate {
            output = output * sigmoid(gate)
        }
        let merged = output.reshaped(B, L, -1)
        return oProj(merged)
    }
}

// MARK: - Decoder layer

final class MiniCPM5MoEDecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: MiniCPM5MoEAttention
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    let mlp: UnaryLayer

    init(_ config: MiniCPM5MoEConfiguration, layerIndex: Int) {
        _selfAttn.wrappedValue = MiniCPM5MoEAttention(config)
        _inputLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: config.hiddenSize, eps: config.rmsNormEps)

        if config.routedExperts > 0, layerIndex >= config.firstKDenseReplace {
            self.mlp = MiniCPM5MoEBlock(config: config)
        } else {
            // HF 的 MiniCPM5MoeMLP 三个投影都是 bias=False（与 attention_bias 无关）。
            self.mlp = MiniCPM5MoEMLP(
                dimensions: config.hiddenSize,
                hiddenDimensions: config.intermediateSize,
                bias: false)
        }
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), mask: mask, cache: cache)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

// MARK: - Inner model

final class MiniCPM5MoEModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [MiniCPM5MoEDecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ config: MiniCPM5MoEConfiguration) {
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        _layers.wrappedValue = (0 ..< config.hiddenLayers).map {
            MiniCPM5MoEDecoderLayer(config, layerIndex: $0)
        }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var hidden = embedTokens(inputs)
        let mask = createAttentionMask(h: hidden, cache: cache?.first)
        for (i, layer) in layers.enumerated() {
            hidden = layer(hidden, mask: mask, cache: cache?[i])
        }
        return norm(hidden)
    }
}

// MARK: - Top-level model

public class MiniCPM5MoEModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let configuration: MiniCPM5MoEConfiguration

    @ModuleInfo(key: "model") var model: MiniCPM5MoEModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ config: MiniCPM5MoEConfiguration) {
        self.configuration = config
        self.vocabularySize = config.vocabularySize
        self.kvHeads = (0 ..< config.hiddenLayers).map { _ in config.kvHeads }
        _model.wrappedValue = MiniCPM5MoEModelInner(config)
        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let hidden = model(inputs, cache: cache)
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    /// checkpoint 把量化 scales/biases 存成 float32。若不转换，4bit matmul
    /// 与后续 decode 链会跟随 float32，内存和耗时都会显著变差；官方 MLX
    /// loader 同样把它们转成 bfloat16。`e_score_correction_bias` 必须保留
    /// float32，否则接近 200 的 bias 上微小差异会被抹平，改变专家选择。
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)
        for (key, value) in weights {
            if key.contains("e_score_correction_bias") {
                sanitized[key] = value
            } else if value.dtype == .float32 {
                sanitized[key] = value.asType(.bfloat16)
            } else {
                sanitized[key] = value
            }
        }
        return sanitized
    }

    /// 模型级 prefill：只跑 transformer 主体，跳过 130k 词表的 lm_head；
    /// 1024-token 分块压低 MoE gather 峰值内存，同时避免 128 分块带来的
    /// chunk 数量过多、prefill 过慢。上限由 `maximumStepSize` 卡住，
    /// 即使 GenerateParameters 给了 2048 stepSize 也不会变成单个大块。
    public func prepare(
        _ input: LMInput, cache: [KVCache], state _: LMOutput.State? = nil,
        prefill: PrefillParameters = .init()
    ) throws -> PrepareResult {
        let text = input.text
        guard text.tokens.size > 0 else { return .tokens(text) }
        let chunkLimit = MLXLLMService.miniCPM5PrefillChunkLimit
        let processed = try prefill.forEachChunk(
            total: text.tokens.size,
            defaultStepSize: chunkLimit,
            maximumStepSize: chunkLimit
        ) { range in
            _ = model(text[.newAxis, range].tokens, cache: cache)
            asyncEval(cache)
        }
        return .tokens(text[processed...])
    }

    /// 分段预热专用：只跑 transformer 主体、跳过 lm_head。
    ///
    /// prefill chunk 的 logits 从不被使用；大词表投影会给每个 chunk 增加
    /// 一次无用的 `[tokens, vocab]` 分配，在 16GB 机器上正是 GPU Timeout
    /// 的内存压力来源。缓存更新与位置编码仍需走同一套前向。
    public func prefillHidden(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        model(inputs, cache: cache)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try (0 ..< configuration.hiddenLayers).map { _ in
            try makeAttentionKVCache(parameters: parameters)
        }
    }

    public var loraLayers: [Module] { model.layers }

    public var toolCallFormat: ToolCallFormat? { .miniCPM5 }
}

// MARK: - Registration

extension MiniCPM5MoEModel {
    /// 把 `minicpm5_moe` 注册进共享模型表；重复调用幂等，不影响其它架构。
    public static func register() async {
        await LLMTypeRegistry.shared.registerModelType("minicpm5_moe") { data in
            let config = try JSONDecoder().decode(MiniCPM5MoEConfiguration.self, from: data)
            return MiniCPM5MoEModel(config)
        }
    }
}
