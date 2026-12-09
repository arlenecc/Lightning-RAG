import XCTest

/// 真实模型测试的环境分层开关。
///
/// CI/日常回归默认只跑确定性用例（假 LLM、纯逻辑）；凡需要加载 MLX/GGUF 真模型
/// 的用例先调用 `try skipUnlessRealModelsEnabled()`，通过环境变量
/// `RUN_REAL_MODEL_TESTS=1` 显式开启。避免机器高负载时全量回归卡死在推理上。
extension XCTestCase {
    func skipUnlessRealModelsEnabled(
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["RUN_REAL_MODEL_TESTS"] == "1",
            "真实模型测试默认跳过：设置 RUN_REAL_MODEL_TESTS=1 后运行",
            file: file, line: line)
    }
}
