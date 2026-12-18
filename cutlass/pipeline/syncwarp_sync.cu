/* demo-meta
{
  "id": "cutlass.pipeline.syncwarp_sync",
  "learned": false,
  "title": "cutlass::detail::SyncwarpSync - 使用 warp 同步策略",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::detail::SyncwarpSync": "GenericBarrier 可选的 warp 同步策略."
  },
  "knowledge_points": [
    "SyncwarpSync 是不保存数据的同步策略类型, 可以作为 GenericBarrier 的同步策略模板实参."
  ],
  "prerequisites": []
}
*/
#include <type_traits>
#include <cutlass/barrier.h>

int main() {
    static_assert(std::is_empty_v<cutlass::detail::SyncwarpSync>);
}
