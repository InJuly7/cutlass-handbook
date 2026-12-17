/* demo-meta
{
  "id": "cutlass.gemm.hopper_ptr_array_blockwise_cooperative",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecializedCooperativeFP8Blockwise · 选择指针数组协作式 FP8 按块缩放",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecializedCooperativeFP8Blockwise": "选择指针数组协作式 FP8 按块缩放"
  },
  "knowledge_points": [
    "验证 FP8 按块缩放标签继承同一工作分工的通用调度，同时保留独立类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_ptr_array_cooperative"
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
    using Schedule = cg::KernelPtrArrayTmaWarpSpecializedCooperativeFP8Blockwise;
    using BaseSchedule = cg::KernelPtrArrayTmaWarpSpecializedCooperative;
    static_assert(std::is_base_of_v<BaseSchedule, Schedule>);
    static_assert(!std::is_same_v<BaseSchedule, Schedule>);
}
