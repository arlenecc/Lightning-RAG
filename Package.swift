// swift-tools-version: 6.0
import PackageDescription
import Foundation

// llama.cpp 二进制目标：网络受限环境可设 LLAMA_LOCAL_ZIP 指向预下载的本地
// zip（内容需与远程一致，如 .build/local-artifacts/llama-b12651-xcframework.zip）。
let llamaTarget: Target
if let localLlama = ProcessInfo.processInfo.environment["LLAMA_LOCAL_ZIP"] {
    llamaTarget = .binaryTarget(name: "llama", path: localLlama)
} else {
    llamaTarget = .binaryTarget(
        name: "llama",
        url: "https://github.com/ggml-org/llama.cpp/releases/download/b12651/llama-b12651-xcframework.zip",
        checksum: "d1905fc189a808a300e265313a9f67d5c21b6f52944f251e0d5d354efc403745"
    )
}

let package = Package(
    name: "BaseAgent",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "BaseAgentCore", targets: ["BaseAgentCore"]),
        .executable(name: "Lightning-RAG", targets: ["BaseAgentApp"]),
        .executable(name: "RAGBenchmark", targets: ["RAGBenchmark"]),
    ],
    dependencies: [
        // Tokenizer：swift-transformers 的 Tokenizers 模块
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
        // MLX 模型加载（LLM / VLM / Embedding）
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "3.33.0"),
        // ONNX Runtime（embedding / reranker）
        .package(path: ".build/checkouts/onnxruntime-swift-package-manager"),
        // EPUB / OOXML 解包
        .package(url: "https://github.com/weichsel/ZipFoundation", from: "0.9.19"),
        // EPUB OPF/NCX 解析
        .package(url: "https://github.com/tadija/AEXML", from: "4.7.0"),
        // HTML/XML → 文本
        .package(url: "https://github.com/scinfu/SwiftSoup", from: "2.9.0"),
        // GGUF chat template 渲染（Jinja2）
        .package(url: "https://github.com/huggingface/swift-jinja.git", from: "2.5.2"),
        // 官方 MCP Swift SDK（本地 vendor，见 Vendor/mcp-swift-sdk/README.md）
        .package(path: "Vendor/mcp-swift-sdk"),
        // BaseAgentCore 自定义 Transport 需要实现官方协议的 logger 字段
        .package(url: "https://github.com/apple/swift-log.git", from: "1.5.0"),
        // 内存知识图谱数据结构（顶点/边/度数/邻居遍历）
        .package(url: "https://github.com/davecom/SwiftGraph", from: "4.0.0"),
    ],
    targets: [
        // llama.cpp 官方 XCFramework：进程内 GGUF 加载（LLM / VLM / Embedding）。
        // 网络受限环境可设 LLAMA_LOCAL_ZIP 指向预下载的本地 zip（内容需与远程
        // 一致，如 .build/local-artifacts/llama-b12651-xcframework.zip）。
        llamaTarget,
        // sqlite-vec v0.1.9 amalgamation，静态编入进程（SQLITE_CORE 模式）
        .target(
            name: "CSQLiteVec",
            path: "Sources/CSQLiteVec",
            cSettings: [
                .define("SQLITE_CORE"),
                .define("SQLITE_VEC_STATIC"),
            ],
            linkerSettings: [.linkedLibrary("sqlite3")]
        ),
        // CGPDF C 级 API 的 Swift shim：提取扫描页内嵌整页 JPEG（跳过栅格化）
        .target(
            name: "CPDFShim",
            path: "Sources/CPDFShim"
        ),
        // cppjieba C API shim：Objective-C++ 包装 vendor 的 header-only C++
        // 实现，词典文件作为资源随 BaseAgentCore bundle 分发。
        .target(
            name: "CJieba",
            path: "Sources/CJieba",
            resources: [.copy("Dict")],
            publicHeadersPath: "include",
            cSettings: [
                .headerSearchPath("../../Vendor/cppjieba/include"),
            ],
            cxxSettings: [
                .headerSearchPath("../../Vendor/cppjieba/include"),
                .unsafeFlags(["-std=c++17"]),
            ]
        ),
        // 检索阅读模式：ColBERT 多向量大分片检索（相对独立组件，接管解析后全流程）
        .target(
            name: "ColBERTReader",
            dependencies: [
                "CSQLiteVec",
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "onnxruntime", package: "onnxruntime-swift-package-manager"),
            ],
            path: "Sources/ColBERTReader",
            resources: [
                .copy("Resources/stopwords_full.txt"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [.linkedLibrary("sqlite3")]
        ),
        .target(
            name: "BaseAgentCore",
            dependencies: [
                "CSQLiteVec",
                "CPDFShim",
                "CJieba",
                "ColBERTReader",
                "llama",
                .product(name: "Jinja", package: "swift-jinja"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXEmbedders", package: "mlx-swift-lm"),
                .product(name: "MLXRerankers", package: "mlx-swift-lm"),
                // 语法约束解码：mlx-swift-lm 内置的 MLXCXGrammar（xgrammar C++ vendored）
                // + Swift 桥接层（GrammarTokenizer/GrammarConstraint/GuidedGenerationLoop）
                .product(name: "MLXGuidedGeneration", package: "mlx-swift-lm"),
                .product(name: "onnxruntime", package: "onnxruntime-swift-package-manager"),
                .product(name: "ZIPFoundation", package: "ZipFoundation"),
                .product(name: "AEXML", package: "AEXML"),
                .product(name: "SwiftSoup", package: "SwiftSoup"),
                .product(name: "MCP", package: "mcp-swift-sdk"),
                .product(name: "Logging", package: "swift-log"),
                .product(name: "SwiftGraph", package: "SwiftGraph"),
            ],
            path: "Sources/BaseAgentCore",
            resources: [
                // 语义切片专用：potion-multilingual-128M int4 ONNX（约 99 MB），
                // 静态词向量模型，无 512 token 位置上限，随 App 固化分发。
                .copy("Resources/potion-multilingual-128M-int4"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)],
            linkerSettings: [.linkedLibrary("sqlite3")]
        ),
        .executableTarget(
            name: "BaseAgentApp",
            dependencies: ["BaseAgentCore"],
            path: "Sources/BaseAgentApp",
            resources: [.process("Resources")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "RAGBenchmark",
            dependencies: ["BaseAgentCore"],
            path: "Sources/RAGBenchmark",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "BaseAgentCoreTests",
            dependencies: [
                "BaseAgentCore",
                "ColBERTReader",
                .product(name: "MLXGuidedGeneration", package: "mlx-swift-lm"),
                .product(name: "ZIPFoundation", package: "ZipFoundation"),
                .product(name: "MCP", package: "mcp-swift-sdk"),
            ],
            path: "Tests/BaseAgentCoreTests",
            resources: [.copy("Fixtures")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
