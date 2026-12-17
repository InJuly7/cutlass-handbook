/* demo-meta
{
  "id": "cutlass.gemm.sm120_blockwise_family",
  "learned": false,
  "title": "KernelScheduleSm120Blockwise · 区分按块缩放的 SM120 调度族",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelScheduleSm120Blockwise": "区分按块缩放的 SM120 调度族"
  },
  "knowledge_points": [
    "使用编译断言验证具体调度在构建器中所属的调度族。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm120_blockwise_pingpong"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>

using namespace cute;
namespace cg = cutlass::gemm;

int main() {
    static_assert(std::is_base_of_v<cg::KernelScheduleSm120Blockwise,
        cg::KernelTmaWarpSpecializedBlockwisePingpongSm120>);
}
