/* demo-meta
{
  "id": "cutlass.gemm.sm90_ss_dispatch",
  "learned": false,
  "title": "MainloopSm90TmaGmmaWarpSpecialized · SM90 TMA 与 GMMA 主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm90TmaGmmaWarpSpecialized": "SM90 TMA 与 GMMA 主循环"
  },
  "knowledge_points": [
    "用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。",
    "MainloopSm90TmaGmmaWarpSpecialized::Stages 是 TMA 加载与 GMMA 消费之间的共享存储槽数。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cutlass.gemm.kernel_cooperative",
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
    using Policy = cg::MainloopSm90TmaGmmaWarpSpecialized<3, Cluster, cg::KernelTmaWarpSpecializedCooperative>;
    static_assert(Policy::Stages == 3);
    static_assert(std::is_same_v<typename Policy::Schedule, cg::KernelTmaWarpSpecializedCooperative>);
    static_assert(std::is_same_v<typename Policy::ArchTag, cutlass::arch::Sm90>);
    static_assert(std::is_same_v<typename Policy::ClusterShape, Cluster>);
}
