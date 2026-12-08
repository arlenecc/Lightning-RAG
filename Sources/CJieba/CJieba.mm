#import "CJieba.h"

#import <mutex>
#import <string>
#import <vector>
#import <foundation/Foundation.h>

#include "cppjieba/Jieba.hpp"

/// C++ 内部状态；C API 对外暴露的 CJiebaHandle.opaque 指向它。
struct CJiebaState {
    explicit CJiebaState(cppjieba::Jieba *jieba) : jieba(jieba) {}
    ~CJiebaState() { delete jieba; }
    std::mutex mutex;
    cppjieba::Jieba *jieba;
};

static CJiebaState *StateOf(CJiebaHandle *handle) {
    return handle == NULL ? NULL : static_cast<CJiebaState *>(
        const_cast<void *>(handle->opaque));
}

CJiebaHandle *CJiebaCreate(const char *dictDir, char *error, size_t errLen) {
    if (error != NULL && errLen > 0) { error[0] = '\0'; }
    if (dictDir == NULL) {
        if (error != NULL && errLen > 0) {
            snprintf(error, errLen, "dictDir is NULL");
        }
        return NULL;
    }
    NSString *dir = [NSString stringWithUTF8String:dictDir];
    NSFileManager *fm = [NSFileManager defaultManager];
    NSArray *required = @[@"jieba.dict.utf8", @"hmm_model.utf8",
                          @"user.dict.utf8", @"idf.utf8", @"stop_words.utf8"];
    for (NSString *name in required) {
        NSString *path = [dir stringByAppendingPathComponent:name];
        if (![fm fileExistsAtPath:path]) {
            if (error != NULL && errLen > 0) {
                snprintf(error, errLen, "missing dict file: %@", path.UTF8String);
            }
            return NULL;
        }
    }
    std::string dict = [dir stringByAppendingPathComponent:@"jieba.dict.utf8"].UTF8String;
    std::string model = [dir stringByAppendingPathComponent:@"hmm_model.utf8"].UTF8String;
    std::string user = [dir stringByAppendingPathComponent:@"user.dict.utf8"].UTF8String;
    std::string idf = [dir stringByAppendingPathComponent:@"idf.utf8"].UTF8String;
    std::string stop = [dir stringByAppendingPathComponent:@"stop_words.utf8"].UTF8String;
    try {
        // 构造即加载全部词典/模型（约 10MB 文本），单次耗时 200~500ms。
        auto *jieba = new cppjieba::Jieba(dict, model, user, idf, stop);
        auto *handle = static_cast<CJiebaHandle *>(calloc(1, sizeof(CJiebaHandle)));
        handle->opaque = new CJiebaState(jieba);
        return handle;
    } catch (const std::exception &e) {
        if (error != NULL && errLen > 0) {
            snprintf(error, errLen, "cppjieba init failed: %s", e.what());
        }
        return NULL;
    } catch (...) {
        if (error != NULL && errLen > 0) {
            snprintf(error, errLen, "cppjieba init failed: unknown error");
        }
        return NULL;
    }
}

void CJiebaDestroy(CJiebaHandle *handle) {
    if (handle == NULL) { return; }
    delete StateOf(handle);
    free(handle);
}

static CJiebaTokens CJiebaConvertTokens(const std::vector<std::string> &words) {
    CJiebaTokens result;
    result.count = words.size();
    result.items = result.count == 0
        ? NULL
        : static_cast<char **>(calloc(result.count, sizeof(char *)));
    for (size_t i = 0; i < words.size(); ++i) {
        if (result.items != NULL) {
            result.items[i] = strdup(words[i].c_str());
        }
    }
    return result;
}

void CJiebaTokensFree(CJiebaTokens tokens) {
    if (tokens.items == NULL) { return; }
    for (size_t i = 0; i < tokens.count; ++i) { free(tokens.items[i]); }
    free(tokens.items);
}

CJiebaTokens CJiebaCutForSearch(CJiebaHandle *handle, const char *text) {
    if (handle == NULL || text == NULL) {
        CJiebaTokens empty = {NULL, 0};
        return empty;
    }
    CJiebaState *state = StateOf(handle);
    if (state == NULL) {
        CJiebaTokens empty = {NULL, 0};
        return empty;
    }
    std::vector<std::string> words;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        try {
            state->jieba->CutForSearch(std::string(text), words);
        } catch (...) {
            words.clear();
        }
    }
    return CJiebaConvertTokens(words);
}

CJiebaTokens CJiebaCut(CJiebaHandle *handle, const char *text) {
    if (handle == NULL || text == NULL) {
        CJiebaTokens empty = {NULL, 0};
        return empty;
    }
    CJiebaState *state = StateOf(handle);
    if (state == NULL) {
        CJiebaTokens empty = {NULL, 0};
        return empty;
    }
    std::vector<std::string> words;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        try {
            state->jieba->Cut(std::string(text), words);
        } catch (...) {
            words.clear();
        }
    }
    return CJiebaConvertTokens(words);
}
