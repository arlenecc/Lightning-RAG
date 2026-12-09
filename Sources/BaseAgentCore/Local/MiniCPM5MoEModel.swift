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
//   - `q_proj` 输出 2×heads×head_dim，前一半是 query，后一半是 attention 输出门；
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
    var weight: MLXArray
    var e_score_correction_bias: MLXArray

    private let topK: Int
    private let routedScalingFactor: Float
    private let normTopkProb: Bool
    private let numExperts: Int

    init(config: MiniCPM5MoEConfiguration) {
        self.numExperts = max(config.routedExperts, 1)
        self.topK = min(max(config.expertsPerToken, 1), numExperts)
        self.routedScalingFactor = config.routedScalingFactor
        self.normTopkProb = config.normTopkProb
        self.weight = zeros([numExperts, config.hiddenSize], dtype: .float32)
        self.e_score_correction_bias = zeros([numExperts], dtype: .float32)
    }

    /// 返回 (专家下标 [B, L, k], 路由权重 [B, L, k])。
    ///
    /// 未实现 HF 的 `n_group` / `topk_group` 组受限路由：该权重未提供这两个
    /// 字段，默认 1/1 即「不限制」，与这里的全局 top-k 完全等价。
    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        // 参考实现把 hidden 与 weight 都转 fp32 再算 logits：bf16 下 sigmoid 分数
        // 与 correction bias 相加会塌缩成少数几个可取值，改变专家选择。
        let logits = x.asType(.float32).matmul(weight.asType(.float32).T)
        let scores = sigmoid(logits)
        let scoresForChoice = scores + e_score_correction_bias.asType(.float32)

        let inds = argPartition(-scoresForChoice, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        var weights = takeAlong(scores, inds, axis: -1)
        if topK > 1, normTopkProb {
            weights = weights / (weights.sum(axis: -1, keepDims: true) + 1e-20)
        }
        weights = weights * routedScalingFactor
        // 权重回到激活 dtype，专家求和保持原精度。
        return (inds, weights.asType(x.dtype))
    }
}

// MARK: - MoE 块

final class MiniCPM5MoEBlock: Module, UnaryLayer {
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: MiniCPM5MoEMLP
    var gate: MiniCPM5MoERouter

    init(config: MiniCPM5MoEConfiguration) {
        let experts = max(config.routedExperts, 1)
        _switchMLP.wrappedValue = SwitchGLU(
            inputDims: config.hiddenSize,
            hiddenDims: config.moeIntermediateSize,
            numExperts: experts
        )
        gate = MiniCPM5MoERouter(config: config)
        _sharedExperts.wrappedValue = MiniCPM5MoEMLP(
            dimensions: config.hiddenSize,
            hiddenDimensions: config.moeIntermediateSize * max(config.sharedExperts, 1)
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (indices, weights) = gate(x)
        var routed = switchMLP(x, indices)
        routed = weightedExpertSum(routed, weights).asType(routed.dtype)
        return routed + sharedExperts(x)
    }
}

// MARK: - Attention

final class MiniCPM5MoEAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float

    /// 同时产出 query 与 attention 输出门（参考实现里叫 `q_gate_proj`，
    /// MLX 权重沿用 `q_proj` 命名）。
    @ModuleInfo(key: "q_proj") var qGateProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    let rope: RoPELayer

    init(_ config: MiniCPM5MoEConfiguration) {
        self.heads = config.attentionHeads
        self.kvHeads = config.kvHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)

        _qGateProj.wrappedValue = Linear(
            config.hiddenSize, config.attentionHeads * config.headDim * 2,
            bias: config.attentionBias)
        _kProj.wrappedValue = Linear(
            config.hiddenSize, config.kvHeads * config.headDim, bias: config.attentionBias)
        _vProj.wrappedValue = Linear(
            config.hiddenSize, config.kvHeads * config.headDim, bias: config.attentionBias)
        _oProj.wrappedValue = Linear(
            config.attentionHeads * config.headDim, config.hiddenSize,
            bias: config.attentionBias)

        // rope_scaling 为 null，走默认 RoPE（整头维度旋转，rotate_half 语义）。
        self.rope = initializeRope(
            dims: config.headDim,
            base: config.ropeTheta,
            traditional: false,
            scalingConfig: nil,
            maxPositionEmbeddings: config.maxPositionEmbeddings)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)

        let qg = qGateProj(x).reshaped(B, L, heads, 2 * headDim)
        let split = qg.split(parts: 2, axis: -1)
        let queries = split[0].transposed(0, 2, 1, 3)
        let gate = split[1].reshaped(B, L, -1)

        let keys = kProj(x).reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(B, L, kvHeads, headDim).transposed(0, 2, 1, 3)

        let offset = cache?.ropeOffset
        let q = applyRotaryPosition(rope, to: queries, offset: offset)
        let k = applyRotaryPosition(rope, to: keys, offset: offset)

        let out = attentionWithCacheUpdate(
            queries: q, keys: k, values: values,
            cache: cache, scale: scale, mask: mask)

        let merged = out.transposed(0, 2, 1, 3).reshaped(B, L, -1)
        // 门控：attn 输出乘 sigmoid(gate)，再做 o_proj。
        return oProj(merged * sigmoid(gate))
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
