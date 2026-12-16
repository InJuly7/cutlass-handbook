/* demo-meta
{
  "id": "cutlass.gemm.ptr_array_tma_warp_specialized_cooperative",
  "learned": false,
  "title": "PtrArrayTmaWarpSpecializedCooperative · 选择尾处理调度标签",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PtrArrayTmaWarpSpecializedCooperative": "供尾处理构建器选择指针数组对应的 TMA 尾处理."
  },
  "knowledge_points": [
    "标签不保存运行时状态. 该策略声明 2 个尾处理 warpgroup."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/dispatch_policy.hpp>

using namespace cute;

int main() {
    using Schedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative;
    static_assert(std::is_empty_v<Schedule>);
    static_assert(Schedule::NumEpilogueWarpGroups == 2);
}
