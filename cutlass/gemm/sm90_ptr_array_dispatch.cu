/* demo-meta
{
  "id": "cutlass.gemm.sm90_ptr_array_dispatch",
  "learned": false,
  "title": "MainloopSm90ArrayTmaGmmaWarpSpecialized · SM90 指针数组主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MainloopSm90ArrayTmaGmmaWarpSpecialized": "SM90 指针数组主循环"
  },
  "knowledge_points": [
    "用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。 指针数组策略的异步 MMA 级数固定为 1。",
    "MainloopSm90ArrayTmaGmmaWarpSpecialized::Stages 公开每个 CTA 的 A/B 输入流水线级数。"
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cutlass.gemm.kernel_ptr_array_cooperative",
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
    using Policy = cg::MainloopSm90ArrayTmaGmmaWarpSpecialized<3, Cluster, cg::KernelPtrArrayTmaWarpSpecializedCooperative>;
    static_assert(Policy::Stages == 3);
    static_assert(std::is_same_v<typename Policy::Schedule, cg::KernelPtrArrayTmaWarpSpecializedCooperative>);
    static_assert(std::is_same_v<typename Policy::ArchTag, cutlass::arch::Sm90>);
    static_assert(std::is_same_v<typename Policy::ClusterShape, Cluster>);
    static_assert(Policy::PipelineAsyncMmaStages == 1);
}
