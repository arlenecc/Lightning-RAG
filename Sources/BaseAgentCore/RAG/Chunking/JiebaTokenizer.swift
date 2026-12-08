import Foundation
import CJieba

/// cppjieba 封装：FTS5 入库用 QuerySegment（CutForSearch），查询用
/// MixSegment（Cut）。两种模式分别为「召回友好」与「短语精确」设计：
///
/// - QuerySegment 会把长词继续切成搜索引擎用的短词（"清华大学" → 清华 /
///   华大 / 大学 / 清华大学），写进 FTS 索引后短查询也能命中；
/// - MixSegment 保留词典最优切分（"清华大学" 一个词），用于查询串，
///   避免大量短词 OR 把无关文档拉进候选。
///
/// 词典随 `BaseAgent_CJieba.bundle` 分发（约 13MB）。初始化失败时返回 nil，
/// 由 `TextAnalyzer` 回退到原有 NLTokenizer 路径，保证检索不会因资源缺失失效。
enum JiebaTokenizer {

    private static let resourceBundleName = "BaseAgent_CJieba.bundle"
    private static let resourceDirName = "Dict"

    /// C 句柄在 Swift 中导入为 UnsafeMutablePointer<CJiebaHandle>。
    private typealias Handle = UnsafeMutablePointer<CJiebaHandle>

    private static let instance: Handle? = {
        guard let dir = dictionaryDirectory() else { return nil }
        var error = [CChar](repeating: 0, count: 512)
        let handle = error.withUnsafeMutableBufferPointer { buf in
            CJiebaCreate(dir.path, buf.baseAddress, buf.count)
        }
        if handle == nil {
            let message = String(cString: error, encoding: .utf8) ?? "unknown error"
            AgentLog.warning("[jieba] 初始化失败，回退 NLTokenizer：\(message)")
        } else {
            AgentLog.info("[jieba] 词典加载完成：\(dir.path)")
        }
        return handle
    }()

    /// 是否可用（首次访问会触发词典加载）。
    static var isAvailable: Bool { instance != nil }

    /// QuerySegment 模式分词：写入 FTS 索引用。
    static func indexTokens(_ text: String) -> [String]? {
        guard let handle = instance, !text.isEmpty else { return nil }
        return cut(handle, text, forSearch: true)
    }

    /// MixSegment 模式分词：查询串用。
    static func queryTokens(_ text: String) -> [String]? {
        guard let handle = instance, !text.isEmpty else { return nil }
        return cut(handle, text, forSearch: false)
    }

    private static func cut(_ handle: Handle,
                            _ text: String, forSearch: Bool) -> [String] {
        let tokens = text.withCString { cstr in
            forSearch
                ? CJiebaCutForSearch(handle, cstr)
                : CJiebaCut(handle, cstr)
        }
        defer { CJiebaTokensFree(tokens) }
        guard let items = tokens.items else { return [] }
        return (0..<tokens.count).compactMap { index in
            guard let cstr = items[index] else { return nil }
            // cppjieba 保留标点/空格（如 "，"、" "），它们无检索价值；
            // 不过滤会占用 ftsSignificantTokens 的 32 个额度并污染 MATCH 表达式。
            let word = String(cString: cstr).lowercased()
            guard !word.isEmpty else { return nil }
            // 纯空白 / 纯标点 token 直接丢弃。
            let meaningful = word.unicodeScalars.contains { scalar in
                CharacterSet.alphanumerics.contains(scalar)
                    || (0x4E00...0x9FFF).contains(scalar.value)
                    || (0x3400...0x4DBF).contains(scalar.value)
                    || (0x3040...0x30FF).contains(scalar.value)
                    || (0xAC00...0xD7AF).contains(scalar.value)
            }
            return meaningful ? word : nil
        }
    }

    /// 词典目录定位：环境变量覆盖 → App 资源 bundle → 各 bundle 候选。
    private static func dictionaryDirectory() -> URL? {
        let fm = FileManager.default
        if let override = ProcessInfo.processInfo.environment["BASE_AGENT_JIEBA_DICT"],
           !override.isEmpty {
            let url = URL(fileURLWithPath: override).standardizedFileURL
            if fm.fileExists(atPath: url.appendingPathComponent("jieba.dict.utf8").path) {
                return url
            }
        }
        var candidates: [URL] = []
        if let resourceURL = Bundle.main.resourceURL {
            candidates.append(resourceURL.appendingPathComponent(resourceBundleName))
        }
        candidates.append(Bundle.main.bundleURL.appendingPathComponent(resourceBundleName))
        let anchor = Bundle(for: BundleAnchor.self)
        candidates.append(anchor.bundleURL.appendingPathComponent(resourceBundleName))
        candidates.append(anchor.bundleURL.deletingLastPathComponent()
            .appendingPathComponent(resourceBundleName))
        for candidate in candidates where fm.fileExists(atPath: candidate.path) {
            if let bundle = Bundle(url: candidate),
               let url = bundle.url(forResource: resourceDirName, withExtension: nil),
               fm.fileExists(atPath: url.appendingPathComponent("jieba.dict.utf8").path) {
                return url
            }
        }
        return nil
    }
}

/// 仅用于定位代码所在 bundle（Bundle(for:) 需要一个 class）。
private final class BundleAnchor {}
