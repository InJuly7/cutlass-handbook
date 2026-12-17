/* demo-meta
{
  "id": "cutlass.gemm.sm90_rs_dispatch",
  "learned": false,
  "title": "MainloopSm90TmaGmmaRmemAWarpSpecialized · SM90 从寄存器读取 A 的主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm90TmaGmmaRmemAWarpSpecialized": "SM90 从寄存器读取 A 的主循环"
  },
  "knowledge_points": [
    "用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cutlass.gemm.kernel_tma_warp_specialized",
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
    using Cluster = Shape<_1,_2,_1>;
    using Policy = cg::MainloopSm90TmaGmmaRmemAWarpSpecialized<3, Cluster, cg::KernelTmaWarpSpecialized>;
    static_assert(Policy::Stages == 3);
    static_assert(std::is_same_v<typename Policy::Schedule, cg::KernelTmaWarpSpecialized>);
    static_assert(std::is_same_v<typename Policy::ArchTag, cutlass::arch::Sm90>);
    static_assert(std::is_same_v<typename Policy::ClusterShape, Cluster>);
}
