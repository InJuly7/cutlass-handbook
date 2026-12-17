/* demo-meta
{
  "id": "cutlass.gemm.ptr_array_tma_warp_specialized",
  "learned": false,
  "title": "PtrArrayTmaWarpSpecialized · 为指针数组选择单个尾处理 warp group",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "primitives": {
    "PtrArrayTmaWarpSpecialized": "选择面向指针数组的 TMA 尾处理调度，该标签包含一个尾处理 warp group。"
  },
  "lesson": "primitive",
  "knowledge_points": [
    "编译期核对 Pointer Array 默认标签的 warp group 数为 1，Pingpong 标签为 2。"
  ],
  "prerequisites": [
    "cutlass.gemm.ptr_array_tma_warp_specialized_pingpong"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cutlass/epilogue/dispatch_policy.hpp>

int main() {
    using SingleGroup = cutlass::epilogue::PtrArrayTmaWarpSpecialized;
    using Pingpong = cutlass::epilogue::PtrArrayTmaWarpSpecializedPingpong;
    static_assert(SingleGroup::NumEpilogueWarpGroups == 1);
    static_assert(Pingpong::NumEpilogueWarpGroups == 2);
}
