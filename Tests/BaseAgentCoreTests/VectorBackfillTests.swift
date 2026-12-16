import XCTest
@testable import BaseAgentCore

/// 异步向量回填数据层回归：切片文本先入库、向量后台补齐、FTS 立即可检索。
final class VectorBackfillTests: XCTestCase {
    private var directory: URL!
    private var dbPath: String!

    override func setUpWithError() throws {
        directory = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("backfill-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        dbPath = directory.appendingPathComponent("index.sqlite").path
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    func makeStore() throws -> VectorStore {
        try VectorStore(dbPath: dbPath, dimension: 3, enableSQLiteVec: true)
    }

    func testTextsFirstThenVectorBackfill() throws {
        let store = try makeStore()
        let chunks = [
            Chunk(text: "apple banana fruit", source: "bookA.pdf", chunkIndex: 0),
            Chunk(text: "engine turbine machine", source: "bookB.pdf", chunkIndex: 0),
        ]
        let rowids = try store.addTextsOnly(chunks: chunks)
        XCTAssertEqual(rowids.count, 2)
        XCTAssertEqual(store.count, 2, "正文应立即入库")
        XCTAssertEqual(store.pendingVectorCount(), 2, "两条都应进入待回填队列")

        // 回填前：FTS 可搜到（正文已入库），向量路搜不到（向量缺行）。
        XCTAssertEqual(try store.searchFTS(query: "apple", topK: 5).count, 1)
        XCTAssertTrue(try store.search(vector: [1, 0, 0], topK: 5).isEmpty,
                      "向量未回填前向量检索不应命中这些切片")

        // 回填第一批。
        let pending = store.nextPendingTexts(limit: 10)
        XCTAssertEqual(pending.count, 2)
        for item in pending {
            let vector: [Float] = item.text.hasPrefix("apple") ? [1, 0, 0] : [0, 1, 0]
            try store.fillPendingVector(rowid: item.rowid, vector: vector)
        }
        XCTAssertEqual(store.pendingVectorCount(), 0, "回填后队列应清空")

        // 回填后：向量检索命中，且 idempotent 再填不报错。
        let hits = try store.search(vector: [1, 0, 0], topK: 5)
        XCTAssertEqual(hits.first?.text, "apple banana fruit")
        if let first = pending.first {
            try store.fillPendingVector(rowid: first.rowid, vector: [1, 0, 0])
        }
        XCTAssertEqual(store.count, 2, "重复回填不应产生重复行")
    }

    /// 回归：int8 模式下 vec0 二值表不支持 rowid 点查，签名齐全的库曾被
    /// enqueueMissingVectors 全部误判为缺失、启动即全量回填抢占 GPU。
    /// 签名覆盖率计数齐全时不得入队任何回填任务。
    func testEnqueueSkipsWhenBinarySignaturesComplete() throws {
        let path = directory.appendingPathComponent("int8-index.sqlite").path
        let makeInt8Store = {
            try VectorStore(dbPath: path, dimension: 4, enableSQLiteVec: true,
                            elementType: .int8, binaryDimension: 8,
                            binarySource: "test-signing", indexFingerprint: "fp-int8")
        }
        do {
            let store = try makeInt8Store()
            let chunks = (0..<3).map {
                Chunk(text: "doc \($0) content", source: "book.pdf", chunkIndex: $0)
            }
            let vectors = (0..<3).map { _ in [Float](repeating: 0.5, count: 4) }
            let signatures = (0..<3).map { _ in Data([0b1010_1010]) }
            try store.add(chunks: chunks, vectors: vectors, binarySignatures: signatures)
            XCTAssertEqual(store.binaryIndexStatus().rows, 3)
        }
        // 重开（模拟启动）：签名齐全，不应误判入队。
        let reopened = try makeInt8Store()
        XCTAssertEqual(reopened.count, 3)
        XCTAssertEqual(reopened.enqueueMissingVectors(limit: 100), 0,
                       "签名齐全时不应把已有切片误判为缺向量/缺签名")
        XCTAssertEqual(reopened.pendingVectorCount(), 0)
    }

    func testPendingSurvivesReopen() throws {
        do {
            let store = try makeStore()
            try store.addTextsOnly(chunks: [
                Chunk(text: "hello world", source: "doc.md", chunkIndex: 0)
            ])
            XCTAssertEqual(store.pendingVectorCount(), 1)
        }
        // 重开数据库（模拟 App 重启）：pending 仍在，可续做。
        let reopened = try makeStore()
        XCTAssertEqual(reopened.pendingVectorCount(), 1, "重启后待回填项应从数据库恢复")
        let pending = reopened.nextPendingTexts(limit: 5)
        XCTAssertEqual(pending.count, 1)
        XCTAssertEqual(pending.first?.text, "hello world")
        try reopened.fillPendingVector(rowid: pending[0].rowid, vector: [0, 0, 1])
        XCTAssertEqual(reopened.pendingVectorCount(), 0)
    }

    /// 模拟决策模式入库（不入队）后切回向量模式：应能扫描补齐缺失向量。
    func testEnqueueMissingVectorsAfterDecisionMode() throws {
        let store = try makeStore()
        // 决策模式入库：正文入 chunks、明确不入 pending。
        try store.addTextsOnly(chunks: [
            Chunk(text: "决策模式下入库的正文一", source: "decision.md", chunkIndex: 0),
            Chunk(text: "决策模式下入库的正文二", source: "decision.md", chunkIndex: 1),
        ], enqueuePending: false)
        XCTAssertEqual(store.pendingVectorCount(), 0, "决策模式不应入向量队列")
        XCTAssertEqual(store.count, 2)

        // 切回向量模式：扫描补齐
        let added = store.enqueueMissingVectors()
        XCTAssertEqual(added, 2)
        XCTAssertEqual(store.pendingVectorCount(), 2)
        // 重复调用不重复入队
        XCTAssertEqual(store.enqueueMissingVectors(), 0)
        XCTAssertEqual(store.pendingVectorCount(), 2)

        // 回填一条后再扫描：只剩一条缺向量
        let pending = store.nextPendingTexts(limit: 5)
        try store.fillPendingVector(rowid: pending[0].rowid, vector: [1, 0, 0])
        XCTAssertEqual(store.enqueueMissingVectors(), 0, "已在 pending 的不重复入队")
        XCTAssertEqual(store.pendingVectorCount(), 1)
        try store.fillPendingVector(rowid: pending[1].rowid, vector: [0, 1, 0])
        XCTAssertEqual(store.enqueueMissingVectors(), 0, "全部回填后无缺失")
        XCTAssertEqual(store.pendingVectorCount(), 0)
    }

    /// 决策模式用「仅元数据」store（enableSQLiteVec:false）也能做 FTS 粗筛。
    func testFTSWorksOnMetadataOnlyStore() throws {
        let metaStore = try VectorStore.openForMetadata(dbPath: dbPath)
        try metaStore.addTextsOnly(chunks: [
            Chunk(text: "合同违约责任条款正文内容", source: "law.md", chunkIndex: 0),
        ], enqueuePending: false)
        let hits = try metaStore.searchFTS(query: "合同 违约", topK: 10)
        XCTAssertEqual(hits.count, 1, "决策模式不依赖 embedding，FTS 应能独立工作")
        XCTAssertTrue(hits[0].text.contains("违约"))
    }

    /// 失败退避：retry 后该切片不在下一批出现，但仍在 pending 中（不丢数据）。
    func testRetryPendingBackoff() throws {
        let store = try makeStore()
        try store.addTextsOnly(chunks: [
            Chunk(text: "退避测试正文", source: "retry.md", chunkIndex: 0),
        ])
        let pending = store.nextPendingTexts(limit: 5)
        XCTAssertEqual(pending.count, 1)
        store.retryPendingVector(rowid: pending[0].rowid, backoffSeconds: 300)
        XCTAssertTrue(store.nextPendingTexts(limit: 5).isEmpty, "退避中的项不应被取出")
        XCTAssertEqual(store.pendingVectorCount(), 1, "退避不丢数据")
    }

    func testDeletingSourceClearsPending() throws {
        let store = try makeStore()
        try store.addTextsOnly(chunks: [
            Chunk(text: "one", source: "gone.md", chunkIndex: 0),
            Chunk(text: "two", source: "kept.md", chunkIndex: 0),
        ])
        XCTAssertEqual(store.pendingVectorCount(), 2)
        XCTAssertEqual(try store.deleteBySource("gone.md"), 1)
        XCTAssertEqual(store.pendingVectorCount(), 1, "删除来源应同步清掉其 pending 行")
        XCTAssertEqual(store.nextPendingTexts(limit: 5).first?.text, "two")
    }

    /// 硬约束：二值存储开启时缺签名必须整条失败，pending 保留且 dense 行不落库。
    /// 绝不允许「先写向量、以后再补签名」造成回填完成却缺二值向量。
    func testFillRejectsMissingSignatureWhenBinaryEnabled() throws {
        let path = directory.appendingPathComponent("strict-sign.sqlite").path
        let store = try VectorStore(dbPath: path, dimension: 4,
                                    enableSQLiteVec: true, elementType: .int8,
                                    binaryDimension: 8, binarySource: "strict-sign",
                                    indexFingerprint: "fp-strict")
        defer { store.close() }
        try store.addTextsOnly(chunks: [
            Chunk(text: "strict signature", source: "strict.md", chunkIndex: 0),
        ])
        let pending = store.nextPendingTexts(limit: 5)
        XCTAssertEqual(pending.count, 1)

        XCTAssertThrowsError(
            try store.fillPendingVector(rowid: pending[0].rowid, vector: [1, 0, 0, 0])
        ) { error in
            XCTAssertTrue(error.localizedDescription.contains("签名缺失"),
                          error.localizedDescription)
        }
        XCTAssertEqual(store.pendingVectorCount(), 1, "签名缺失时 pending 必须保留")
        XCTAssertEqual(try store.countVectorRows(), 0, "不得先写入无签名的 dense 行")
        XCTAssertEqual(store.binaryIndexStatus().rows, 0)

        try store.fillPendingVector(rowid: pending[0].rowid, vector: [1, 0, 0, 0],
                                    binarySignature: Data([0b1010_1010]))
        XCTAssertEqual(store.pendingVectorCount(), 0)
        XCTAssertEqual(store.binaryIndexStatus().rows, 1)
    }

    func testFillRejectsWrongSignatureWidthAndKeepsPending() throws {
        let path = directory.appendingPathComponent("strict-width.sqlite").path
        let store = try VectorStore(dbPath: path, dimension: 4,
                                    enableSQLiteVec: true, elementType: .int8,
                                    binaryDimension: 8, binarySource: "strict-width",
                                    indexFingerprint: "fp-width")
        defer { store.close() }
        try store.addTextsOnly(chunks: [
            Chunk(text: "width mismatch", source: "width.md", chunkIndex: 0),
        ])
        let pending = store.nextPendingTexts(limit: 5)
        XCTAssertEqual(pending.count, 1)

        XCTAssertThrowsError(
            try store.fillPendingVector(rowid: pending[0].rowid, vector: [1, 0, 0, 0],
                                        binarySignature: Data([0x0F, 0xF0]))
        ) { error in
            XCTAssertTrue(error is BinarySignatureWidthMismatchError,
                          "\(type(of: error)): \(error.localizedDescription)")
        }
        XCTAssertEqual(store.pendingVectorCount(), 1)
        XCTAssertEqual(try store.countVectorRows(), 0)
    }

    /// 计数器虚高但影子表真实缺行时，只补入缺签名的那一条；
    /// 已完整的切片绝不重算（上百万分片时不能付出第二轮 embedding）。
    func testEnqueueAuditsRealBinaryRowsWhenCounterInflated() throws {
        let path = directory.appendingPathComponent("bin-audit.sqlite").path
        let makeStore = {
            try VectorStore(dbPath: path, dimension: 4,
                            enableSQLiteVec: true, elementType: .int8,
                            binaryDimension: 8, binarySource: "bin-audit",
                            indexFingerprint: "fp-audit")
        }
        do {
            let store = try makeStore()
            let chunks = (0..<3).map {
                Chunk(text: "audit doc \($0)", source: "audit.md", chunkIndex: $0)
            }
            let vectors = (0..<3).map { _ in [Float](repeating: 0.5, count: 4) }
            let signatures = (0..<3).map { _ in Data([0b1010_1010]) }
            try store.add(chunks: chunks, vectors: vectors, binarySignatures: signatures)
            XCTAssertEqual(store.binaryIndexStatus().rows, 3)
            let missingRowID = try XCTUnwrap(store.db.scalar(
                "SELECT rowid FROM \(VectorStore.binaryVectorTable) LIMIT 1"
            ).intValue)
            try store.db.execute(
                "DELETE FROM \(VectorStore.binaryVectorTable) WHERE rowid = ?",
                [.int(missingRowID)])
            store.close()
        }

        let reopened = try makeStore()
        defer { reopened.close() }
        // meta 仍记 3 行（虚高），但影子表只剩 2 行，必须以真实行为准。
        XCTAssertEqual(reopened.binaryIndexStatus().rows, 3)
        XCTAssertEqual(reopened.enqueueMissingVectors(limit: 100), 1,
                       "只重入队真实缺签名的行，不重算已完整切片")
        let pending = reopened.nextPendingTexts(limit: 10)
        XCTAssertEqual(pending.count, 1)
        try reopened.fillPendingVector(rowid: pending[0].rowid,
                                       vector: [0.5, 0.5, 0.5, 0.5],
                                       binarySignature: Data([0b1010_1010]))
        XCTAssertEqual(reopened.pendingVectorCount(), 0)
    }

    // MARK: - 启动跳扫标记（大库每次启动全表扫描卡死数分钟的回归）

    /// 补扫确认无缺失后落盘标记；重开库（模拟 App 启动）标记仍在，
    /// 且默认扫描会直接跳过，手动 force 才复核真实缺口。
    func testCompleteMarkerPersistsAndSkipsRescan() throws {
        do {
            let store = try makeStore()
            try store.addTextsOnly(chunks: [
                Chunk(text: "marker apple", source: "marker.md", chunkIndex: 0),
            ])
            let pending = store.nextPendingTexts(limit: 5)
            try store.fillPendingVector(rowid: pending[0].rowid, vector: [1, 0, 0])
            XCTAssertFalse(store.isVectorBackfillComplete(),
                           "回填队列刚排空时尚未补扫确认，不应提前落标记")
            XCTAssertEqual(store.enqueueMissingVectors(), 0)
            XCTAssertTrue(store.isVectorBackfillComplete(), "补扫确认无缺失后应落盘标记")
            store.close()
        }

        let reopened = try makeStore()
        defer { reopened.close() }
        XCTAssertTrue(reopened.isVectorBackfillComplete(),
                      "标记应随分区库持久化到下次启动")

        // 模拟外部改动绕过正常入库路径抹掉一条向量：切片数与配置都没变，
        // 标记仍有效 → 默认启动扫描跳过（这正是「不再每次启动全表扫」的行为）。
        let rowid = try XCTUnwrap(reopened.db.scalar(
            "SELECT rowid FROM chunks LIMIT 1").intValue)
        try reopened.db.execute(
            "DELETE FROM \(VectorStore.vectorTable) WHERE rowid = ?", [.int(rowid)])
        XCTAssertEqual(reopened.enqueueMissingVectors(), 0,
                       "标记有效时启动/空闲补扫跳过全表扫描")
        XCTAssertEqual(reopened.pendingVectorCount(), 0)

        // 用户手动「补做向量」必须真扫一遍，把绕过标记的缺口补回来。
        XCTAssertEqual(reopened.enqueueMissingVectors(force: true), 1,
                       "force 应绕过标记复核真实缺口")
        let pending = reopened.nextPendingTexts(limit: 5)
        XCTAssertEqual(pending.count, 1)
        try reopened.fillPendingVector(rowid: pending[0].rowid, vector: [0, 1, 0])
        XCTAssertEqual(reopened.enqueueMissingVectors(), 0)
        XCTAssertTrue(reopened.isVectorBackfillComplete(), "补齐后标记重新落盘")
    }

    /// 决策模式按 source 替换入库时切片总数可能不变；显式失效标记，
    /// 切回向量模式后仍能扫描补齐这些没有向量、也不在队列里的切片。
    func testMarkerInvalidatedByTextsOnlyIngest() throws {
        let store = try makeStore()
        defer { store.close() }
        try store.addTextsOnly(chunks: [
            Chunk(text: "before replace", source: "same.md", chunkIndex: 0),
        ])
        let pending = store.nextPendingTexts(limit: 5)
        try store.fillPendingVector(rowid: pending[0].rowid, vector: [1, 0, 0])
        XCTAssertEqual(store.enqueueMissingVectors(), 0)
        XCTAssertTrue(store.isVectorBackfillComplete())

        // 同 source 同数量替换、且不入队（决策/wiki 模式）。
        try store.addTextsOnly(chunks: [
            Chunk(text: "after replace", source: "same.md", chunkIndex: 0),
        ], enqueuePending: false)
        XCTAssertFalse(store.isVectorBackfillComplete(), "文本入库必须失效标记")
        XCTAssertEqual(store.enqueueMissingVectors(), 1,
                       "切回向量模式应扫描补入新切片的缺失向量")
        XCTAssertEqual(store.pendingVectorCount(), 1)
    }

    /// pending 里的项由后台按队列消费，不需要每轮空闲全表重扫；
    /// 扫描确认无「未入队的缺口」即可落标记。显式重建仍必须清掉标记。
    func testMarkerSetWhilePendingAndClearedOnRebuild() throws {
        let store = try makeStore()
        defer { store.close() }
        try store.addTextsOnly(chunks: [
            Chunk(text: "still pending", source: "pending.md", chunkIndex: 0),
        ])
        XCTAssertEqual(store.enqueueMissingVectors(), 0)
        XCTAssertTrue(store.isVectorBackfillComplete(),
                      "新切片都在 pending，无需重复全表扫描")
        XCTAssertEqual(store.pendingVectorCount(), 1, "标记不影响 pending 消费")

        let pending = store.nextPendingTexts(limit: 5)
        try store.fillPendingVector(rowid: pending[0].rowid, vector: [0, 0, 1])
        XCTAssertEqual(store.enqueueMissingVectors(), 0)
        XCTAssertTrue(store.isVectorBackfillComplete())

        try store.rebuildForCurrentConfiguration()
        XCTAssertFalse(store.isVectorBackfillComplete(), "重建后旧标记必须失效")
    }

    /// 常规同步写入（自动入队）不应失效标记：否则每本书同步末尾都会
    /// 触发一次数分钟的全表补扫。签名需随切片数刷新，重开库后仍有效。
    func testMarkerSurvivesEnqueuedIngest() throws {
        do {
            let store = try makeStore()
            try store.addTextsOnly(chunks: [
                Chunk(text: "seeded apple", source: "seed.md", chunkIndex: 0),
            ])
            let seeded = store.nextPendingTexts(limit: 5)
            try store.fillPendingVector(rowid: seeded[0].rowid, vector: [1, 0, 0])
            XCTAssertEqual(store.enqueueMissingVectors(), 0)
            XCTAssertTrue(store.isVectorBackfillComplete())

            try store.addTextsOnly(chunks: [
                Chunk(text: "newly ingested banana", source: "new.md", chunkIndex: 0),
            ])
            XCTAssertTrue(store.isVectorBackfillComplete(),
                          "入队写入不应失效标记，否则同步末尾又全表扫描")
            XCTAssertEqual(store.pendingVectorCount(), 1)
            XCTAssertEqual(store.enqueueMissingVectors(), 0,
                           "标记有效时应跳扫，pending 交给后台回填")
            store.close()
        }
        // 模拟重启：签名已按新切片数刷新，不应因计数失配重新扫描。
        let reopened = try makeStore()
        defer { reopened.close() }
        XCTAssertTrue(reopened.isVectorBackfillComplete())
        XCTAssertEqual(reopened.enqueueMissingVectors(), 0)
    }
}
