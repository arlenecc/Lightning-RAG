import Foundation

/// 子任务委派：把独立子任务交给一次 **isolated** 的单次模型请求。
///
/// 默认不注册（config.enableSubAgentTool=false）：新增工具会改变 tools
/// schema，使会话起始的前缀 KV 需要重建一次。开启后优先使用 auxLLM，
/// 避免 isolated 请求清理主对话的共享 KV（llama.cpp 后端尤其明显）。
public final class DelegateTaskTool: AgentTool {
    public let name = "delegate_task"
    public let description = """
    把一个独立、无副作用的子任务交给隔离子代理处理（只读分析/总结/抽取）。
    子代理不共享主对话历史与 KV，不执行任何工具。适合把长材料先压缩成结论。
    """

    public var parameters: JSONValue {
        .object([
            "type": .string("object"),
            "properties": .object([
                "task": .object([
                    "type": .string("string"),
                    "description": .string("要完成的子任务，描述清楚输入与期望输出"),
                ]),
                "context": .object([
                    "type": .string("string"),
                    "description": .string("可选：子任务需要的背景材料原文"),
                ]),
            ]),
            "required": .array([.string("task")]),
        ])
    }

    /// 弱引用：switchLLM 后仍取当前 llm/auxLLM，不会打到已关闭的旧实例。
    public weak var owner: Agent?

    public init() {}

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        let task = args["task"]?.stringValue ?? ""
        guard !task.isEmpty else {
            return .fail("delegate_task 缺少 task 参数", kind: .permanent)
        }
        // auxLLM 优先：与主对话的 KV 完全隔离。
        guard let llm = owner?.auxLLM ?? owner?.llm else {
            return .fail("子代理模型不可用", kind: .retryable)
        }
        var prompt = task
        let context = args["context"]?.stringValue ?? ""
        if !context.isEmpty {
            prompt += "\n\n背景材料：\n" + String(context.prefix(12_000))
        }
        let messages = [
            ChatMessage(role: .system,
                        content: "你是子任务执行器。只基于给定材料完成任务，"
                            + "输出简洁结论，不调用工具、不询问用户。"),
            ChatMessage(role: .user, content: prompt),
        ]
        do {
            let stream = llm.chatStream(
                messages: messages, tools: [], temperature: 0.2,
                options: LLMRequestOptions(isolated: true))
            var out = ""
            for try await event in stream where event.kind == .content {
                try Task.checkCancellation()
                out += event.content
            }
            return .ok(out.isEmpty ? "（子任务未产生输出）" : String(out.prefix(8_000)))
        } catch {
            // 取消必须透传到 AgentToolDispatcher.run（classify → .needsUser），
            // 否则用户点「停止」后子任务被包装成普通可重试失败，内核继续推进。
            if error is CancellationError || Task.isCancelled { throw error }
            return .fail("子任务执行失败：\(error.localizedDescription)", kind: .retryable)
        }
    }
}
