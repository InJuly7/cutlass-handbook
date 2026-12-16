/* demo-meta
{
  "id": "cutlass.gemm.kernel_cooperative",
  "learned": false,
  "title": "KernelTmaWarpSpecializedCooperative · 选择编译期调度策略",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecializedCooperative": "选择由不同 warpgroup 搬运与计算的协作主循环."
  },
  "knowledge_points": [
    "策略作为类型参数传入构建器. 本例只检查该类型可实例化."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

using namespace cute;

int main() {
    using Policy = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
    static_assert(std::is_default_constructible_v<Policy>);
}
