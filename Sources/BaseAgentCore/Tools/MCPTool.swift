import Foundation

/// MCP 服务端 schema 的基本结构校验。异常 schema 在注册阶段被丢弃，不能原样交给模型。
enum MCPToolSchemaValidator {
    static let maxDescriptionChars = 8_000
    static let maxSchemaBytes = 64 * 1024
    static let maxSchemaDepth = 16
    static let maxSchemaNodes = 512

    private static let validTypes: Set<String> = [
        "object", "array", "string", "number", "integer", "boolean", "null",
    ]

    static func validate(description: String, schema: [String: JSONValue]) throws {
        guard description.count <= maxDescriptionChars else {
            throw ToolError.message("MCP tool description 超过 \(maxDescriptionChars) 字符")
        }
        guard schema["type"]?.stringValue == "object" else {
            throw ToolError.message("MCP inputSchema.type 必须是 object")
        }
        let size = JSONValue.object(schema).jsonString().utf8.count
        guard size <= maxSchemaBytes else {
            throw ToolError.message("MCP inputSchema 超过 \(maxSchemaBytes) 字节")
        }
        var nodes = 0
        try walk(.object(schema), depth: 0, nodes: &nodes)
        guard nodes <= maxSchemaNodes else {
            throw ToolError.message("MCP inputSchema 节点数超过 \(maxSchemaNodes)")
        }

        var refs: Set<String> = []
        collectRefs(.object(schema), into: &refs)
        guard refs.isEmpty else {
            let definitions = schema["$defs"]?.objectValue
                ?? schema["definitions"]?.objectValue ?? [:]
            var graph: [String: Set<String>] = [:]
            for (name, node) in definitions {
                var localRefs: Set<String> = []
                collectRefs(node, into: &localRefs)
                graph[name] = Set(localRefs.compactMap { definitionName(of: $0) })
            }
            for ref in refs {
                guard let name = definitionName(of: ref), definitions[name] != nil else {
                    throw ToolError.message("MCP inputSchema 含非法或外部 $ref: \(ref)")
                }
            }
            var colors: [String: Int] = [:]
            func visit(_ name: String) throws {
                if colors[name] == 1 {
                    throw ToolError.message("MCP inputSchema 含循环 $ref: \(name)")
                }
                if colors[name] == 2 { return }
                colors[name] = 1
                for child in graph[name] ?? [] { try visit(child) }
                colors[name] = 2
            }
            for name in graph.keys { try visit(name) }
            return
        }
    }

    private static func walk(_ value: JSONValue, depth: Int, nodes: inout Int) throws {
        guard depth <= maxSchemaDepth else {
            throw ToolError.message("MCP inputSchema 深度超过 \(maxSchemaDepth)")
        }
        nodes += 1
        guard nodes <= maxSchemaNodes else { return }
        switch value {
        case .object(let object):
            if let type = object["type"]?.stringValue, !validTypes.contains(type) {
                throw ToolError.message("MCP inputSchema 含非法 type: \(type)")
            }
            if object["type"]?.arrayValue != nil {
                throw ToolError.message("MCP inputSchema 不允许 type 数组")
            }
            for (key, child) in object where key != "$ref" {
                try walk(child, depth: depth + 1, nodes: &nodes)
            }
        case .array(let items):
            for item in items { try walk(item, depth: depth + 1, nodes: &nodes) }
        case .string, .int, .double, .bool, .null:
            break
        }
    }

    private static func collectRefs(_ value: JSONValue, into refs: inout Set<String>) {
        switch value {
        case .object(let object):
            if let ref = object["$ref"]?.stringValue { refs.insert(ref) }
            for (key, child) in object where key != "$ref" {
                collectRefs(child, into: &refs)
            }
        case .array(let items):
            for item in items { collectRefs(item, into: &refs) }
        case .string, .int, .double, .bool, .null:
            break
        }
    }

    private static func definitionName(of ref: String) -> String? {
        for prefix in ["#/$defs/", "#/definitions/"] {
            guard ref.hasPrefix(prefix) else { continue }
            let name = String(ref.dropFirst(prefix.count))
            return name.isEmpty ? nil : name
        }
        return nil
    }
}

/// 把 MCP 服务暴露的工具包装成 `AgentTool`。
///
/// 默认工具名为 `mcp_<server>_<tool>`，避免多个 MCP 服务之间重名；
/// `prefixName=false` 时沿用原始工具名（与 Python 版一致）。
public final class MCPTool: AgentTool, ShutdownableTool, BudgetAwareTool {
    public let name: String
    public let description: String
    public let parameters: JSONValue
    public let destructive: Bool
    public let capabilities: ToolCapabilities

    private let client: MCPClient
    private let toolName: String
    private let required: [String]
    private let propertyNames: Set<String>
    private let budgetLock = NSLock()
    private var storedBudget: ToolExecutionBudget?

    /// dispatcher 在每次执行前注入当前请求预算，配合 MCP 的协作取消。
    public var toolExecutionBudget: ToolExecutionBudget? {
        get { budgetLock.lock(); defer { budgetLock.unlock() }; return storedBudget }
        set { budgetLock.lock(); storedBudget = newValue; budgetLock.unlock() }
    }

    /// 从 `tools/list` 返回的工具定义构造；名称为空时返回 nil。
    public init?(client: MCPClient,
                 definition: JSONValue,
                 serverName: String? = nil,
                 prefixName: Bool = true) {
        guard let object = definition.objectValue,
              let rawName = object["name"]?.stringValue?
                .trimmingCharacters(in: .whitespacesAndNewlines),
              !rawName.isEmpty else {
            return nil
        }

        let server = Self.sanitize(serverName ?? client.name)
        if prefixName && !server.isEmpty {
            self.name = "mcp_\(server)_\(Self.sanitize(rawName))"
        } else {
            self.name = rawName
        }
        self.toolName = rawName

        let rawDescription = object["description"]?.stringValue?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        self.description = rawDescription.isEmpty
            ? "MCP 工具 \(rawName)（服务 \(server)）"
            : rawDescription

        let schema = object["inputSchema"]?.objectValue ?? [
            "type": .string("object"),
            "properties": .object([:]),
            "required": .array([]),
        ]
        do {
            try MCPToolSchemaValidator.validate(description: rawDescription, schema: schema)
        } catch {
            AgentLog.warning("MCP[\(server)]: 拒绝工具 \(rawName) 的异常 schema：\(ToolSupport.errorText(error))")
            return nil
        }
        let properties = schema["properties"]?.objectValue ?? [:]
        let required = (schema["required"]?.arrayValue ?? []).compactMap(\.stringValue)
        self.required = required
        self.propertyNames = Set(properties.keys)
        // 保留已校验的完整 schema（含 minimum/maximum/$defs 等），让模型看到真实契约。
        self.parameters = .object(schema)

        // MCP 工具是外部能力，默认需要确认（与 Python 版一致）。
        self.destructive = true
        self.capabilities = ToolCapabilities(
            sideEffects: [.mcpCall, .externalWrite], idempotent: false, sharesModel: false)
        self.client = client
    }

    /// 从已解析的字典定义构造。
    public convenience init?(client: MCPClient,
                            definition: [String: JSONValue],
                            serverName: String? = nil,
                            prefixName: Bool = true) {
        self.init(client: client,
                  definition: .object(definition),
                  serverName: serverName,
                  prefixName: prefixName)
    }

    public func run(_ args: [String: JSONValue]) async throws -> ToolResult {
        // `_idempotencyKey` 是本地重连协议字段，不算服务端 schema 的未知参数。
        let visibleArgs = args.filter { $0.key != Self.idempotencyKey }
        let missing = required.filter { visibleArgs[$0] == nil }
        guard missing.isEmpty else {
            return .fail("Invalid arguments for \(name): missing required argument(s): \(missing.joined(separator: ", "))",
                         kind: .permanent)
        }
        if !propertyNames.isEmpty {
            let unknown = visibleArgs.keys.filter { !propertyNames.contains($0) }.sorted()
            guard unknown.isEmpty else {
                return .fail("Invalid arguments for \(name): unknown argument(s): \(unknown.joined(separator: ", "))",
                             kind: .permanent)
            }
        }
        do {
            let output = try await client.callTool(name: toolName, arguments: args,
                                                   budget: toolExecutionBudget)
            return .ok(output)
        } catch {
            return .fail(error.localizedDescription, kind: Self.errorKind(for: error))
        }
    }

    private static let idempotencyKey = "_idempotencyKey"

    private static func errorKind(for error: Error) -> ToolErrorKind {
        if let mcpError = error as? MCPClientError, let kind = mcpError.errorKind { return kind }
        return ToolSupport.errorKind(for: error)
    }

    public func shutdown() {
        client.stop()
    }

    private static func sanitize(_ raw: String) -> String {
        var out = ""
        var lastUnderscore = false
        for scalar in raw.unicodeScalars {
            let value = scalar.value
            let isAllowed = (value >= 48 && value <= 57)
                || (value >= 65 && value <= 90)
                || (value >= 97 && value <= 122)
                || scalar == "_" || scalar == "-"
            if isAllowed {
                out.unicodeScalars.append(scalar)
                lastUnderscore = false
            } else if !lastUnderscore {
                out.append("_")
                lastUnderscore = true
            }
        }
        return out.trimmingCharacters(in: CharacterSet(charactersIn: "_-"))
    }
}
