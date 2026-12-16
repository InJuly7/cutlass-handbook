/* demo-meta
{
  "id": "cutlass.gemm.epi_tma_cooperative",
  "learned": false,
  "title": "TmaWarpSpecializedCooperative · 选择编译期调度策略",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TmaWarpSpecializedCooperative": "为尾处理选择协作式的 TMA 调度."
  },
  "knowledge_points": [
    "策略作为类型参数传入构建器. 本例只检查该类型可实例化."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/dispatch_policy.hpp>

using namespace cute;

int main() {
    using Policy = cutlass::epilogue::TmaWarpSpecializedCooperative;
    static_assert(std::is_empty_v<Policy>);
}
