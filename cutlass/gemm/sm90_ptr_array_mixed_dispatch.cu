/* demo-meta
{
  "id": "cutlass.gemm.sm90_ptr_array_mixed_dispatch",
  "learned": false,
  "title": "MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput · SM90 指针数组的混合输入主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput": "SM90 指针数组的混合输入主循环"
  },
  "knowledge_points": [
    "用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。",
    "MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput::Stages 公开分组混合输入的流水线级数。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cutlass.gemm.kernel_ptr_array_pingpong",
    "cutlass.gemm.sm90"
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
    using Cluster = Shape<_2,_1,_1>;
    using Policy = cg::MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput<3, Cluster, cg::KernelPtrArrayTmaWarpSpecializedPingpong>;
    static_assert(Policy::Stages == 3);
    static_assert(std::is_same_v<typename Policy::Schedule, cg::KernelPtrArrayTmaWarpSpecializedPingpong>);
    static_assert(std::is_same_v<typename Policy::ArchTag, cutlass::arch::Sm90>);
    static_assert(std::is_same_v<typename Policy::ClusterShape, Cluster>);
}
