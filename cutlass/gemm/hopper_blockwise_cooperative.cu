/* demo-meta
{
  "id": "cutlass.gemm.hopper_blockwise_cooperative",
  "learned": false,
  "title": "KernelTmaWarpSpecializedCooperativeFP8Blockwise · 选择 Hopper 协作式 FP8 按块缩放",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecializedCooperativeFP8Blockwise": "选择 Hopper 协作式 FP8 按块缩放"
  },
  "knowledge_points": [
    "验证 FP8 按块缩放标签继承同一工作分工的通用调度，同时保留独立类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_cooperative"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

using namespace cute;
namespace cg = cutlass::gemm;

int main() {
    using Schedule = cg::KernelTmaWarpSpecializedCooperativeFP8Blockwise;
    using BaseSchedule = cg::KernelTmaWarpSpecializedCooperative;
    static_assert(std::is_base_of_v<BaseSchedule, Schedule>);
    static_assert(!std::is_same_v<BaseSchedule, Schedule>);
}
