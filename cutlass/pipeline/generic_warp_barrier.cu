/* demo-meta
{
  "id": "cutlass.pipeline.generic_warp_barrier",
  "learned": false,
  "title": "GenericBarrier - 选择 warp 内同步策略传递全局标志",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GenericBarrier": "全局标志的原子发布与读取保持不变. Sync 策略指定 CTA 内由哪些线程同步."
  },
  "knowledge_points": [
    "选择 SyncwarpSync 得到 warp 级同步信号量类型, 与默认 CTA 同步的 cutlass::Barrier 类型不同."
  ],
  "prerequisites": [
    "cutlass.pipeline.global_barrier",
    "cutlass.pipeline.syncwarp_sync_member"
  ]
}
*/
#include <type_traits>
#include <cutlass/barrier.h>

int main() {
    using Flag = cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>;
    static_assert(!std::is_same_v<Flag, cutlass::Barrier>);
    static_assert(std::is_same_v<Flag::T, int>);
}
