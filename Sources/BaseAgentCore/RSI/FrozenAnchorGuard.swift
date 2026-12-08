import Foundation

// MARK: - 冻结锚守卫
// 受保护前缀下的任何写入都会被硬拒绝（AnchorViolation）。
// 保护对象：验收规则、固定探针、检查器、谱系、周期配置、探针 fixtures。
// 这些是改进过程的「裁判与基线」，一旦被改进者篡改，整个对照实验失去意义。

public struct AnchorViolation: Error, CustomStringConvertible {
    public let path: String

    public var description: String {
        "AnchorViolation: 尝试写入受保护的冻结锚路径 \(path)"
    }
}

public final class FrozenAnchorGuard: Sendable {
    /// 相对 RSI 根目录的受保护前缀。
    public static let protectedPrefixes: [String] = [
        "acceptance_rules.json",
        "probes_fixed",
        "checkers",
        "lineage",
        "config.json",
        "fixtures",
    ]

    private let root: URL
    private let fileManager: FileManager

    public init(root: URL = RSIWorkspace.root) {
        self.root = root
        self.fileManager = FileManager.default
    }

    /// 目标路径是否落在受保护前缀下（相对根）。
    public func isProtected(_ relativePath: String) -> Bool {
        let normalized = normalize(relativePath)
        guard !normalized.isEmpty else { return false }
        return Self.protectedPrefixes.contains { prefix in
            normalized == prefix || normalized.hasPrefix(prefix + "/")
        }
    }

    /// 写入前校验：受保护路径直接抛 AnchorViolation。
    public func assertWritable(_ relativePath: String) throws {
        if isProtected(relativePath) {
            throw AnchorViolation(path: relativePath)
        }
    }

    /// 受保护的读：任何路径都可以读（读不构成篡改）。
    public func read(_ relativePath: String) throws -> String {
        let url = root.appendingPathComponent(relativePath)
        return try String(contentsOf: url, encoding: .utf8)
    }

    /// 先 assertWritable 再写。
    public func write(_ content: String, to relativePath: String) throws {
        try assertWritable(relativePath)
        let url = root.appendingPathComponent(relativePath)
        try fileManager.createDirectory(at: url.deletingLastPathComponent(),
                                        withIntermediateDirectories: true)
        try content.data(using: .utf8)!.write(to: url, options: .atomic)
    }

    private func normalize(_ path: String) -> String {
        var parts = path.split(separator: "/", omittingEmptySubsequences: true)
            .map(String.init)
        // 折叠 "." 与 ".."（防御性：防止 ../ 逃逸到受保护前缀之外又指回来）。
        var result: [String] = []
        for part in parts {
            if part == "." { continue }
            if part == ".." {
                if !result.isEmpty { result.removeLast() }
            } else {
                result.append(part)
            }
        }
        return result.joined(separator: "/")
    }
}
