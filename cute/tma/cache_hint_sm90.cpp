/* demo-meta
{
  "id": "cute.tma.cache_hint_sm90",
  "learned": false,
  "title": "CacheHintSm90 - 编码 Hopper 的 TMA 缓存提示",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "CacheHintSm90": "为直接 TMA load 提供 L2 淘汰优先级编码."
  },
  "knowledge_points": [
    "默认, 优先淘汰, 最后淘汰使用三个不同编码, 类型的底层宽度为 64 位."
  ],
  "prerequisites": [
    "cute.arch.sm90_tma_load"
  ]
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/arch/copy_sm90_desc.hpp>

int main() {
    using Hint = cute::TMA::CacheHintSm90;
    static_assert(std::is_same_v<std::underlying_type_t<Hint>, uint64_t>);
    static_assert(static_cast<uint64_t>(Hint::EVICT_NORMAL) == 0x1000000000000000ull);
    static_assert(static_cast<uint64_t>(Hint::EVICT_FIRST) != static_cast<uint64_t>(Hint::EVICT_NORMAL));
    static_assert(static_cast<uint64_t>(Hint::EVICT_LAST) != static_cast<uint64_t>(Hint::EVICT_FIRST));
    static_assert(static_cast<uint64_t>(Hint::EVICT_LAST) != static_cast<uint64_t>(Hint::EVICT_NORMAL));
}
