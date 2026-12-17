/* demo-meta
{
  "id": "cutlass.gemm.sparse_tma_warp_specialized_cooperative_sm_120",
  "learned": false,
  "title": "SparseTmaWarpSpecializedCooperativeSm120 · SM120 稀疏 GEMM 的协作式尾处理",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SparseTmaWarpSpecializedCooperativeSm120": "SM120 稀疏 GEMM 的协作式尾处理"
  },
  "knowledge_points": [
    "用两个编译断言验证它是基础调度的一个独立变体。"
  ],
  "prerequisites": [
    "cutlass.gemm.epi_tma_cooperative"
  ],
  "cuda_arch": "sm_120a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/dispatch_policy.hpp>

namespace epi = cutlass::epilogue;

int main() {
    using Schedule = epi::SparseTmaWarpSpecializedCooperativeSm120;
    using BaseSchedule = epi::TmaWarpSpecializedCooperative;
    static_assert(std::is_base_of_v<BaseSchedule, Schedule>);
    static_assert(!std::is_same_v<BaseSchedule, Schedule>);
}
