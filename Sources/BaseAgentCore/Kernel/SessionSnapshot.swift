import Foundation

/// Session 的可序列化快照（显式保存/恢复用）。
///
/// **KV 保护**：恢复会替换历史，必然触发一次全量 prefill，因此只由用户
/// 显式调用 `restoreSession()` 触发；启动流程默认不恢复，保持现有行为与
/// 响应速度不变。
public struct SessionToolResultSnapshot: Codable, Sendable, Equatable {
    public var id: String
    public var name: String
    public var content: String
    /// 内核尾注（如截断回读句柄）。可选：旧快照缺该字段时解码为 nil。
    public var kernelNote: String?
}

public struct SessionTurnSnapshot: Codable, Sendable, Equatable {
    public var index: Int
    public var prompt: String
    public var assistantText: String
    public var rawContent: String
    public var toolCalls: [ToolCall]
    public var toolResults: [SessionToolResultSnapshot]
    public var summary: String
    public var tokens: Int
    /// 首条用户消息的图像附件（Data 原生 Codable）。
    public var images: [Data]?
}

public struct SessionSnapshot: Codable, Sendable {
    public var version: Int
    public var savedAt: TimeInterval
    public var turns: [SessionTurnSnapshot]
    public var working: [String: JSONValue]
    public var extraDigest: [String]
    public var foldedCount: Int
    public var turnIndex: Int
    public var planRevision: Int

    public init(version: Int = 1, savedAt: TimeInterval = Date().timeIntervalSince1970,
                turns: [SessionTurnSnapshot] = [], working: [String: JSONValue] = [:],
                extraDigest: [String] = [], foldedCount: Int = 0,
                turnIndex: Int = 0, planRevision: Int = 0) {
        self.version = version
        self.savedAt = savedAt
        self.turns = turns
        self.working = working
        self.extraDigest = extraDigest
        self.foldedCount = foldedCount
        self.turnIndex = turnIndex
        self.planRevision = planRevision
    }
}

