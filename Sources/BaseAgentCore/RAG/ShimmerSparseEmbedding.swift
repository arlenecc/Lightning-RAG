import Foundation

/// App-side integration for `shimmer-multilingual` ONNX int8.
///
/// Shimmer is a sparse, asymmetric lexical retrieval model, not a dense
/// sentence embedding. Use `encodeQuery` for queries and `encodeDocument` for
/// documents, then score with `ShimmerSparseVector.dot`.
///
/// Files needed: `model.onnx`, `tokenizer.json`, `config.json`.
/// Directory resolution order: explicit config path -> `BASE_AGENT_SHIMMER_MODEL`
/// -> app models directory -> config models directory.
public final class ShimmerSparseEmbedding: @unchecked Sendable {
    public static let dimension = 250_000
    public static let resourceName = "shimmer-multilingual-onnx-int8"
    public static let modelFileName = "model.onnx"

    private let session: OrtSession
    private let tokenizer: ShimmerWordPiece
    public let maxLength: Int
    public let modelDirectory: URL
    /// 稀疏索引签名（与 ShimmerSparseRetriever.makeModelID 同格式）。
    public var modelID: String {
        "\(modelDirectory.standardizedFileURL.path)|\(maxLength)|v1"
    }

    public init(modelDirectory: URL, maxLength: Int? = nil) throws {
        let fm = FileManager.default
        let modelURL = modelDirectory.appendingPathComponent(Self.modelFileName)
        guard fm.fileExists(atPath: modelURL.path) else {
            throw ShimmerError.modelNotFound(modelURL.path)
        }

        let resolvedMaxLength: Int
        if let maxLength {
            resolvedMaxLength = maxLength
        } else if let configData = try? Data(contentsOf: modelDirectory.appendingPathComponent("config.json")),
                  let config = try? JSONSerialization.jsonObject(with: configData) as? [String: Any],
                  let value = config["max_length"] as? Int {
            resolvedMaxLength = value
        } else {
            resolvedMaxLength = 2048
        }
        self.maxLength = resolvedMaxLength
        self.modelDirectory = modelDirectory
        self.session = try OrtSession(modelPath: modelURL.path, intraOpThreads: 4)
        self.tokenizer = try ShimmerWordPiece(
            tokenizerJSON: modelDirectory.appendingPathComponent("tokenizer.json"),
            maxLength: resolvedMaxLength
        )
    }

    /// Resolve a local model directory without downloading anything.
    public static func resolveDirectory(config: AgentConfig? = nil) -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let configured = config?.ragShimmerModelPath, !configured.isEmpty {
            candidates.append(URL(fileURLWithPath: configured).standardizedFileURL)
        }
        if let override = ProcessInfo.processInfo.environment["BASE_AGENT_SHIMMER_MODEL"], !override.isEmpty {
            candidates.append(URL(fileURLWithPath: override).standardizedFileURL)
        }
        if let appModels = LocalModelRegistry.applicationModelsDirectory() {
            candidates.append(appModels.appendingPathComponent(resourceName, isDirectory: true))
        }
        candidates.append(LocalModelRegistry.configModelsDirectory()
            .appendingPathComponent(resourceName, isDirectory: true))
        return candidates.first { fm.fileExists(atPath: $0.appendingPathComponent(modelFileName).path) }
    }

    /// Preferred directory for an explicit model download. An explicit config
    /// path wins so the download target is exactly where the runtime will look.
    public static func downloadDirectory(config: AgentConfig? = nil) -> URL {
        if let configured = config?.ragShimmerModelPath, !configured.isEmpty {
            return URL(fileURLWithPath: configured).standardizedFileURL
        }
        let fm = FileManager.default
        if let appModels = LocalModelRegistry.applicationModelsDirectory(),
           fm.isWritableFile(atPath: appModels.path) {
            return appModels.appendingPathComponent(resourceName, isDirectory: true)
        }
        return LocalModelRegistry.configModelsDirectory()
            .appendingPathComponent(resourceName, isDirectory: true)
    }

    /// Diagnostic: exact token IDs fed to ONNX, before deduplication.
    public func tokenIDs(for text: String) -> [Int] {
        tokenizer.encode(text)
    }

    public func encodeQuery(_ text: String) throws -> ShimmerSparseVector {
        try encode(tokenizer.encode(text), mode: 0)
    }

    public func encodeDocument(_ text: String) throws -> ShimmerSparseVector {
        try encode(tokenizer.encode(text), mode: 1)
    }

    private func encode(_ ids: [Int], mode: Int64) throws -> ShimmerSparseVector {
        guard !ids.isEmpty else {
            return ShimmerSparseVector(indices: [], values: [])
        }
        var counts: [Int: Int] = [:]
        for id in ids { counts[id, default: 0] += 1 }
        let sorted = counts.keys.sorted()
        let tokenIDs = sorted.map { Int64($0) }
        let frequencies = sorted.map { Float(counts[$0]!) }

        let inputs: [String: OrtValue]
        do {
            inputs = [
                "token_ids": try OrtValue(int64: tokenIDs, shape: [tokenIDs.count]),
                "counts": try OrtValue(float32: frequencies, shape: [frequencies.count]),
                "mode": try OrtValue(int64: [mode], shape: []),
            ]
        } catch {
            throw ShimmerError.value(error.localizedDescription)
        }
        let outputs: [String: OrtValue]
        do {
            outputs = try session.run(inputs: inputs, outputNames: ["indices", "values"])
        } catch {
            throw ShimmerError.inference(error.localizedDescription)
        }
        guard let indexValue = outputs["indices"], let valueValue = outputs["values"] else {
            throw ShimmerError.outputMissing
        }
        let indicesTensor: OrtInt64Tensor
        let valuesTensor: OrtTensor
        do {
            indicesTensor = try indexValue.int64Tensor()
            valuesTensor = try valueValue.floatTensor()
        } catch {
            throw ShimmerError.output(error.localizedDescription)
        }
        guard indicesTensor.values.count == valuesTensor.values.count else {
            throw ShimmerError.outputShape(valuesTensor.values.count,
                                           expected: indicesTensor.values.count)
        }
        return ShimmerSparseVector(indices: indicesTensor.values, values: valuesTensor.values)
    }
}

// MARK: - Sparse output

public struct ShimmerSparseVector: Sendable {
    /// Sorted vocabulary indices.
    public let indices: [Int64]
    public let values: [Float]

    public init(indices: [Int64], values: [Float]) {
        self.indices = indices
        self.values = values
    }

    public var count: Int { indices.count }

    /// model2vec scoring is a sparse dot product, not cosine similarity.
    public func dot(_ other: ShimmerSparseVector) -> Float {
        Self.dot(indices, values, other.indices, other.values)
    }

    static func dot(_ aIndices: [Int64], _ aValues: [Float],
                    _ bIndices: [Int64], _ bValues: [Float]) -> Float {
        var i = 0, j = 0
        var total: Float = 0
        while i < aIndices.count && j < bIndices.count {
            if aIndices[i] == bIndices[j] {
                total += aValues[i] * bValues[j]
                i += 1
                j += 1
            } else if aIndices[i] < bIndices[j] {
                i += 1
            } else {
                j += 1
            }
        }
        return total
    }
}

public enum ShimmerError: Error, LocalizedError {
    case modelNotFound(String)
    case invalidTokenizer(String)
    case value(String)
    case inference(String)
    case output(String)
    case outputMissing
    case outputShape(Int, expected: Int)

    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let path): return "Shimmer 模型不存在：\(path)"
        case .invalidTokenizer(let message): return "Shimmer tokenizer 无效：\(message)"
        case .value(let message): return "Shimmer 输入张量创建失败：\(message)"
        case .inference(let message): return "Shimmer ONNX 推理失败：\(message)"
        case .output(let message): return "Shimmer 输出读取失败：\(message)"
        case .outputMissing: return "Shimmer ONNX 未返回 indices/values"
        case .outputShape(let actual, let expected):
            return "Shimmer 输出数量 \(actual) 与 \(expected) 不一致"
        }
    }
}

// MARK: - WordPiece tokenizer (matches this model's tokenizer.json)

private struct ShimmerWordPiece {
    let vocab: [String: Int]
    let addedByFirst: [Unicode.Scalar: [(token: String, id: Int)]]
    let unkID: Int
    let wordMaxChars: Int
    let maxLength: Int

    init(tokenizerJSON: URL, maxLength: Int) throws {
        let data = try Data(contentsOf: tokenizerJSON)
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ShimmerError.invalidTokenizer("tokenizer.json 不是 JSON 对象")
        }
        guard let model = obj["model"] as? [String: Any],
              let vocab = model["vocab"] as? [String: Int] else {
            throw ShimmerError.invalidTokenizer("tokenizer.json 缺少 model.vocab")
        }
        self.vocab = vocab
        self.unkID = vocab["[UNK]"] ?? 1
        self.wordMaxChars = (model["max_input_chars_per_word"] as? Int) ?? 100
        self.maxLength = maxLength

        var added: [(token: String, id: Int)] = []
        if let list = obj["added_tokens"] as? [[String: Any]] {
            for item in list {
                guard let token = item["content"] as? String,
                      let id = item["id"] as? Int else { continue }
                added.append((token, id))
            }
        }
        added.sort { $0.token.count > $1.token.count }
        var grouped: [Unicode.Scalar: [(String, Int)]] = [:]
        for item in added {
            guard let first = item.token.unicodeScalars.first else { continue }
            grouped[first, default: []].append(item)
        }
        self.addedByFirst = grouped
    }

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

    private func normalize(_ text: String) -> String {
        var out = ""
        for scalar in text.lowercased().unicodeScalars {
            let ch = Character(scalar)
            if isCJK(ch) {
                out.append(" ")
                out.append(ch)
                out.append(" ")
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
