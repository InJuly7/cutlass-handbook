/* demo-meta
{
  "id": "cutlass.pipeline.global_barrier",
  "learned": false,
  "title": "cutlass::Barrier - 全局计数信号量类型",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::Barrier": "用设备全局内存中的标志在两个 CTA 之间发布和等待数据."
  },
  "knowledge_points": [
    "cutlass::Barrier 是使用 CTA 同步策略的全局计数信号量类型; 默认计数初值为零."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/barrier.h>

int main() {
    using Flag = cutlass::Barrier;
    static_assert(std::is_same_v<Flag::T, int>);
    static_assert(Flag::INIT == 0);
}
