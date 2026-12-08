#ifndef CJIEBA_H
#define CJIEBA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/// cppjieba 句柄。线程安全：分词接口内部串行化（Jieba 的词典/模型只读，
/// 但 HMM 缓存非线程安全），调用方可从任意线程使用。
/// C++ 侧仅取地址、不访问其字段，Swift 侧导入为不透明指针。
typedef struct CJiebaHandle {
    const void *opaque;
} CJiebaHandle;

/// 初始化。dictDir 需含 jieba.dict.utf8 / hmm_model.utf8 /
/// user.dict.utf8 / idf.utf8 / stop_words.utf8。失败返回 NULL，
/// 错误信息写入 error（可传 NULL，长度 errLen）。
CJiebaHandle *CJiebaCreate(const char *dictDir, char *error, size_t errLen);

void CJiebaDestroy(CJiebaHandle *handle);

/// 分词结果：调用方用 CJiebaTokensFree 释放。
typedef struct {
    char **items;
    size_t count;
} CJiebaTokens;

void CJiebaTokensFree(CJiebaTokens tokens);

/// 搜索引擎模式（QuerySegment / CutForSearch）：用于索引入库，
/// 长词会被切成更短的 token，提升中文召回率。
CJiebaTokens CJiebaCutForSearch(CJiebaHandle *handle, const char *text);

/// 精确模式（MixSegment / Cut）：用于查询串分词，保留短语语义。
CJiebaTokens CJiebaCut(CJiebaHandle *handle, const char *text);

#ifdef __cplusplus
}
#endif

#endif /* CJIEBA_H */
