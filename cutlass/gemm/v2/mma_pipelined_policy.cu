/* demo-meta
{
  "id": "cutlass.gemm.v2.mma_pipelined_policy",
  "learned": false,
  "title": "MmaPipelined::Policy · 读取 CTA 主循环的乘加策略",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaPipelined::Policy": "读取 CTA 主循环的乘加策略"
  },
  "knowledge_points": [
    "核对主循环公开的 Policy 与 DefaultMmaCore 选出的 MmaPolicy 完全相同，并核对其中的 warp 乘加算子。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.mma_pipelined",
    "cutlass.gemm.v2.default_mma_core_mma_policy"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

using Block = cutlass::gemm::GemmShape<128,128,8>;
using Warp = cutlass::gemm::GemmShape<32,64,8>;
using Inst = cutlass::gemm::GemmShape<1,1,1>;
using Config = cutlass::gemm::threadblock::DefaultMma<
    float,Row,1,float,Col,1,float,Row,cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80,Block,Warp,Inst,2,cutlass::arch::OpMultiplyAdd>;

int main() {
    using MmaPipelined = Config::ThreadblockMma;
    using Plan = typename MmaPipelined::Policy;
    static_assert(std::is_same_v<Plan, typename Config::MmaCore::MmaPolicy>);
    static_assert(std::is_same_v<typename Plan::Operator, typename Config::MmaCore::MmaPolicy::Operator>);
}
