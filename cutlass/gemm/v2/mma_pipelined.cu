/* demo-meta
{
  "id": "cutlass.gemm.v2.mma_pipelined",
  "learned": false,
  "title": "MmaPipelined · 组装两级双缓冲的经典 CTA 主循环",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaPipelined": "组装两级双缓冲的经典 CTA 主循环"
  },
  "knowledge_points": [
    "用 SIMT 配置提供全局和共享迭代器，显式组装 MmaPipelined 并核对它与设备默认主循环类型一致。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.op_class_simt",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>

using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 128, 8>;
using Warp = cutlass::gemm::GemmShape<32, 64, 8>;
using Instruction = cutlass::gemm::GemmShape<1, 1, 1>;
using Config = cutlass::gemm::threadblock::DefaultMma<
    float, Row, 1, float, Col, 1, float, Row, cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80, Block, Warp, Instruction, 2, cutlass::arch::OpMultiplyAdd>;

int main() {
    using Core = Config::MmaCore;
    using Mainloop = cutlass::gemm::threadblock::MmaPipelined<
        Block, Config::IteratorA, Core::SmemIteratorA, Config::IteratorB,
        Core::SmemIteratorB, float, Row, Core::MmaPolicy>;
    static_assert(std::is_same_v<Mainloop, Config::ThreadblockMma>);
    static_assert(Mainloop::Base::kStages == 2);
}
