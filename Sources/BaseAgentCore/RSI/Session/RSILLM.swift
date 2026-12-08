import Foundation

// MARK: - RSI 会话用 LLM 协议（对应 SPAR llm/client.py 的 LLMClient）
// 六角色共用同一模型（温度区分）。协议只要求一次完整补全，
// 测试注入假 LLM；生产由 LLMServiceAdapter 把主应用 LLMService 的流式接口
// 收拢为整段文本。

public enum RSILLMError: Error, CustomStringConvertible {
    /// 输出被截断（工具调用/长度终止）：不得当作最终答复。
    case truncated
    /// 后端整体失败。
    case failure(String)

    public var description: String {
        switch self {
        case .truncated: return "RSILLMError: 输出被截断"
        case .failure(let m): return "RSILLMError: \(m)"
        }
    }
}

/// 一次完整补全的最小契约（非流式；maxTokens 由后端默认约束）。
public protocol RSILLM: Sendable {
    func complete(system: String, user: String, temperature: Double) async throws -> String
}

/// 主应用 LLMService（ONNX/MLX/GGUF/远端）→ RSILLM 适配器。
/// 使用 isolated 一次性请求，不污染主会话的 KV/历史；串行后端
/// （supportsConcurrentIsolatedRequests=false）由上层按序调用。
public final class LLMServiceAdapter: RSILLM, @unchecked Sendable {
    private let service: LLMService

    public init(service: LLMService) {
        self.service = service
    }

    public func complete(system: String, user: String,
                         temperature: Double) async throws -> String {
        let messages = [
            ChatMessage(role: .system, content: system),
            ChatMessage(role: .user, content: user),
        ]
        let stream = service.chatStream(
            messages: messages,
            tools: [],
            temperature: temperature,
            options: LLMRequestOptions(enableThinking: nil, isolated: true))
        var output = ""
        for try await event in stream {
            switch event.kind {
            case .content:
                output += event.content
            case .reasoning:
                break
            case .done:
                if event.truncated || event.finishReason == .length {
                    throw RSILLMError.truncated
                }
            }
        }
        return output
    }
}
