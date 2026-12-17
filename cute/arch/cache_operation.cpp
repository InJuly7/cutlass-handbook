/* demo-meta
{
  "id": "cute.arch.cache_operation",
  "learned": false,
  "title": "CacheOperation · 为异步复制选择缓存策略",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "CacheOperation": "以编译期策略指定复制访问全局内存时使用的缓存层级。"
  },
  "knowledge_points": [
    "模拟上游按访问宽度选策略的写法。用 CacheOperation::Kind 作为编译期策略参数。16 字节的向量读取选择 Global，4 字节读取选择 Always。"
  ],
  "prerequisites": []
}
*/
#include <cutlass/arch/cache_operation.h>

template <int Bytes>
constexpr cutlass::arch::CacheOperation::Kind cache_operation =
    Bytes == 16 ? cutlass::arch::CacheOperation::Global : cutlass::arch::CacheOperation::Always;

template <cutlass::arch::CacheOperation::Kind Policy>
constexpr bool uses_global_level_only = Policy == cutlass::arch::CacheOperation::Global;

int main() {
    static_assert(cache_operation<16> == cutlass::arch::CacheOperation::Global);
    static_assert(cache_operation<4> == cutlass::arch::CacheOperation::Always);
    static_assert(uses_global_level_only<cache_operation<16>>);
    static_assert(!uses_global_level_only<cache_operation<4>>);
}
