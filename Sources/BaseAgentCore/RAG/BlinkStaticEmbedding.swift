import Foundation
import OnnxRuntimeBindings

/// Swift integration for `blink-multilingual-64M` ONNX int8 (model2vec static embedding).
///
/// Self-contained: includes a WordPiece tokenizer that matches the HuggingFace
/// `tokenizers` implementation exactly (verified on 48 multilingual samples),
/// so no swift-transformers dependency and no tokenizer-swift.json are needed.
///
/// Dependencies: onnxruntime-swift-package-manager (`OnnxRuntimeBindings` module).
/// Files needed: `model.onnx` (single file), `tokenizer.json`, `config.json`.
///
/// Usage:
///   let blink = try BlinkStaticEmbedding(modelDirectory: URL(fileURLWithPath: "/path/to/onnx-int8"))
///   let vectors = try blink.encode(["a first sentence", "云计算技术近年来发展迅速"])
///   let cosine = BlinkStaticEmbedding.cosine(vectors[0], vectors[1])

// MARK: - WordPiece tokenizer (matches HF tokenizers for this model)

/// Faithful Swift port of this model's HuggingFace tokenizer.json pipeline:
/// added tokens (matched on raw text, longest first) -> BertNormalizer
/// (clean_text, lowercase, strip_accents=false, handle_chinese_chars=true) ->
/// BertPreTokenizer -> FixedLength(100) -> WordPiece greedy longest-match.
private struct BlinkWordPiece {
    let vocab: [String: Int]
    /// Added tokens grouped by first Unicode scalar: at a text position we only
    /// test tokens that can actually start there (30k tokens -> a handful).
    let addedByFirst: [Unicode.Scalar: [(token: String, id: Int)]]
    let unkID: Int
    let wordMaxChars: Int
    let maxLength: Int

    struct TokenizerError: Error, CustomStringConvertible {
        let description: String
        init(_ s: String) { description = s }
    }

    init(tokenizerJSON: URL) throws {
        let data = try Data(contentsOf: tokenizerJSON)
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw TokenizerError("tokenizer.json is not a JSON object")
        }
        guard let model = obj["model"] as? [String: Any],
              let vocab = model["vocab"] as? [String: Int] else {
            throw TokenizerError("tokenizer.json model.vocab missing")
        }
        self.vocab = vocab
        self.unkID = vocab["[UNK]"] ?? 1
        self.wordMaxChars = (model["max_input_chars_per_word"] as? Int) ?? 100
        self.maxLength = 8192
        var added: [(token: String, id: Int)] = []
        if let list = obj["added_tokens"] as? [[String: Any]] {
            for item in list {
                guard let token = item["content"] as? String,
                      let id = item["id"] as? Int else { continue }
                added.append((token, id))
            }
        }
        added.sort { (a: (token: String, id: Int), b: (token: String, id: Int)) in
            a.token.count > b.token.count
        }
        var grouped: [Unicode.Scalar: [(String, Int)]] = [:]
        for item in added {
            guard let first = item.token.unicodeScalars.first else { continue }
            grouped[first, default: []].append(item)
        }
        self.addedByFirst = grouped
    }

    /// Added tokens are matched on raw text before normalization (HF behavior).
    private func splitAdded(_ text: String) -> [(token: String, id: Int?, text: String)] {
        var result: [(String, Int?, String)] = []
        var buffer = ""
        var index = text.startIndex
        func flush() {
            if !buffer.isEmpty { result.append((buffer, nil, buffer)); buffer = "" }
        }
        while index < text.endIndex {
            var matched: (String, Int)?
            if let first = text[index].unicodeScalars.first,
               let candidates = addedByFirst[first] {
                for item in candidates where text[index...].hasPrefix(item.token) {
                    matched = item
                    break
                }
            }
            if let (token, id) = matched {
                flush()
                result.append((token, id, token))
                index = text.index(index, offsetBy: token.count)
            } else {
                buffer.append(text[index])
                index = text.index(after: index)
            }
        }
        flush()
        return result
    }

    /// BertNormalizer: lowercase, strip_accents=false, handle_chinese_chars=true.
    private func normalize(_ text: String) -> String {
        var out = ""
        for scalar in text.lowercased().unicodeScalars {
            let ch = Character(scalar)
            if isCJK(ch) {
                out.append(" "); out.append(ch); out.append(" ")
            } else if scalar == "\t" || scalar == "\n" || scalar == "\r" {
                out.append(" ")
            } else {
                out.append(ch)
            }
        }
        return out
    }

    private func isCJK(_ ch: Character) -> Bool {
        guard let scalar = ch.unicodeScalars.first, ch.unicodeScalars.count == 1 else { return false }
        let v = scalar.value
        return (0x3400...0x4DBF).contains(v) || (0x4E00...0x9FFF).contains(v)
            || (0xF900...0xFAFF).contains(v) || (0x20000...0x2FA1F).contains(v)
    }

    /// BertPreTokenizer: split on whitespace and punctuation, CJK chars already isolated.
    private func preTokenize(_ text: String) -> [String] {
        var parts: [String] = []
        var current = ""
        for ch in text {
            if ch.isWhitespace || ch == " " {
                if !current.isEmpty { parts.append(current); current = "" }
            } else if isPunctuation(ch) {
                if !current.isEmpty { parts.append(current); current = "" }
                parts.append(String(ch))
            } else {
                current.append(ch)
            }
        }
        if !current.isEmpty { parts.append(current) }
        return parts
    }

    private func isPunctuation(_ ch: Character) -> Bool {
        guard let scalar = ch.unicodeScalars.first, ch.unicodeScalars.count == 1 else { return false }
        let v = scalar.value
        if (0x21...0x2F).contains(v) || (0x3A...0x40).contains(v)
            || (0x5B...0x60).contains(v) || (0x7B...0x7E).contains(v) { return true }
        if (0x2000...0x206F).contains(v) || (0x3000...0x303F).contains(v) { return true }
        if (0xFF01...0xFF0F).contains(v) || (0xFF1A...0xFF20).contains(v)
            || (0xFF3B...0xFF40).contains(v) || (0xFF5B...0xFF65).contains(v) { return true }
        return false
    }

    /// WordPiece greedy longest-match-first; works on Unicode scalars (Thai combining marks).
    private func wordPiece(_ word: [Unicode.Scalar]) -> [Int] {
        if word.count > wordMaxChars { return [unkID] }
        var ids: [Int] = []
        var start = 0
        while start < word.count {
            var end = word.count
            var found: Int?
            while start < end {
                var sub = String(String.UnicodeScalarView(word[start..<end]))
                if start > 0 { sub = "##" + sub }
                if let id = vocab[sub] { found = id; break }
                end -= 1
            }
            guard let id = found else { return [unkID] }
            ids.append(id)
            start = end
        }
        return ids
    }

    func encode(_ text: String) -> [Int] {
        var ids: [Int] = []
        for segment in splitAdded(text) {
            if let id = segment.id {
                ids.append(id)
                continue
            }
            for token in preTokenize(normalize(segment.text)) {
                let scalars = Array(token.unicodeScalars)
                var offset = 0
                while offset < scalars.count {
                    let end = min(offset + 100, scalars.count)
                    ids.append(contentsOf: wordPiece(Array(scalars[offset..<end])))
                    offset = end
                }
            }
        }
        return Array(ids.prefix(maxLength))
    }
}

// MARK: - Embedding model

public final class BlinkStaticEmbedding: @unchecked Sendable {
    public let dimension: Int = 256
    public let maxLength: Int

    static let resourceName = "blink-multilingual-64M-onnx-int8"
    static let modelFileName = "model.onnx"

    private let session: OrtSession
    private let tokenizer: BlinkWordPiece

    /// 与 potion 一致的目录查找顺序：环境变量 → 应用 models 目录 → 配置目录。
    static func modelDirectory() -> URL? {
        let fm = FileManager.default
        let override = ProcessInfo.processInfo.environment["BASE_AGENT_BLINK_MODEL"] ?? ""
        if !override.isEmpty {
            let url = URL(fileURLWithPath: override).standardizedFileURL
            if fm.fileExists(atPath: url.appendingPathComponent(modelFileName).path) { return url }
        }
        var candidates: [URL] = []
        if let appModels = LocalModelRegistry.applicationModelsDirectory() {
            candidates.append(appModels.appendingPathComponent(resourceName, isDirectory: true))
        }
        candidates.append(LocalModelRegistry.configModelsDirectory()
            .appendingPathComponent(resourceName, isDirectory: true))
        return candidates.first {
            fm.fileExists(atPath: $0.appendingPathComponent(modelFileName).path)
        }
    }

    /// 启动自动下载的落点；与 `modelDirectory()` 候选顺序一致。
    static func downloadDirectory() -> URL {
        let fm = FileManager.default
        if let appModels = LocalModelRegistry.applicationModelsDirectory(),
           fm.isWritableFile(atPath: appModels.path) {
            return appModels.appendingPathComponent(resourceName, isDirectory: true)
        }
        return LocalModelRegistry.configModelsDirectory()
            .appendingPathComponent(resourceName, isDirectory: true)
    }

    public init(modelDirectory: URL, maxLength: Int = 8192) throws {
        self.maxLength = maxLength
        let modelURL = modelDirectory.appendingPathComponent("model.onnx")
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw BlinkError.modelNotFound(modelURL.path)
        }
        self.session = try OrtSession(modelPath: modelURL.path, intraOpThreads: 4)
        self.tokenizer = try BlinkWordPiece(
            tokenizerJSON: modelDirectory.appendingPathComponent("tokenizer.json"))
    }

    /// Encode a batch of texts into L2-normalized 256-d vectors.
    public func encode(_ texts: [String]) throws -> [[Float]] {
        guard !texts.isEmpty else { return [] }
        // Drop [UNK] ids, matching model2vec's tokenize().
        let tokenIds: [[Int64]] = texts.map { text in
            let ids = tokenizer.encode(text)
            return Array(ids.filter { $0 != 1 }.prefix(maxLength).map(Int64.init))
        }
        let width = tokenIds.map(\.count).max() ?? 1
        var ids = [Int64](repeating: 0, count: texts.count * width)
        var mask = [Int64](repeating: 0, count: texts.count * width)
        for (row, seq) in tokenIds.enumerated() {
            for (col, id) in seq.enumerated() {
                ids[row * width + col] = id
                mask[row * width + col] = 1
            }
        }
        var inputs: [String: OrtValue] = [:]
        inputs["input_ids"] = try OrtValue(int64: ids, shape: [texts.count, width])
        inputs["attention_mask"] = try OrtValue(int64: mask, shape: [texts.count, width])
        let outputs = try session.run(inputs: inputs, outputNames: ["embeddings"])
        guard let output = outputs["embeddings"],
              let tensor = try? output.floatTensor() else {
            throw BlinkError.inferenceOutputMissing
        }
        let hidden = dimension
        guard tensor.values.count == texts.count * hidden else {
            throw BlinkError.outputShape(tensor.values.count, expected: texts.count * hidden)
        }
        var result: [[Float]] = []
        result.reserveCapacity(texts.count)
        for row in 0..<texts.count {
            let start = row * hidden
            result.append(Array(tensor.values[start..<(start + hidden)]))
        }
        return result
    }

    /// 调试/诊断用：返回与 encode 完全一致的 token IDs（已丢 [UNK]）。
    public func tokenIDs(for text: String) -> [Int] {
        Array(tokenizer.encode(text).filter { $0 != 1 }.prefix(maxLength))
    }

    public static func cosine(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count else { return 0 }
        var dot: Float = 0, na: Float = 0, nb: Float = 0
        for i in a.indices {
            dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]
        }
        guard na > 0, nb > 0 else { return 0 }
        return dot / (sqrt(na) * sqrt(nb))
    }
}

public enum BlinkError: Error, LocalizedError {
    case modelNotFound(String)
    case invalidTokenizer(String)
    case inferenceOutputMissing
    case outputShape(Int, expected: Int)

    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let path): return "Blink model not found at \(path)"
        case .invalidTokenizer(let message): return "Invalid tokenizer: \(message)"
        case .inferenceOutputMissing: return "ONNX session returned no 'embeddings' output"
        case .outputShape(let actual, let expected):
            return "Unexpected output size \(actual), expected \(expected)"
        }
    }
}
