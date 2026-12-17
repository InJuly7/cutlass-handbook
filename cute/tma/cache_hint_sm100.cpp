/* demo-meta
{
  "id": "cute.tma.cache_hint_sm100",
  "learned": false,
  "title": "CacheHintSm100 · 选择 SM100 TMA 的 L2 驱逐提示",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "CacheHintSm100": "为 Blackwell TMA 操作选择常规、优先或延后驱逐的提示编码."
  },
  "knowledge_points": [
    "在主机核对三个策略的 64 位值, 执行 TMA 指令由对应设备完成."
  ],
  "prerequisites": [
    "cute.tma.cache_hint_sm90"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90_desc.hpp>

int main() {
    using Hint = cute::TMA::CacheHintSm100;
    static_assert(static_cast<uint64_t>(Hint::EVICT_NORMAL) == 0x1000000000000000ull);
    static_assert(static_cast<uint64_t>(Hint::EVICT_FIRST) == 0x12f0000000000000ull);
    static_assert(static_cast<uint64_t>(Hint::EVICT_LAST) == 0x14f0000000000000ull);
}
