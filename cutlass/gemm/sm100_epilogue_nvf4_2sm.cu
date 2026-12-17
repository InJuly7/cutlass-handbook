/* demo-meta
{
  "id": "cutlass.gemm.sm100_epilogue_nvf4_2sm",
  "learned": false,
  "title": "TmaWarpSpecialized2SmNvf4 · 配置 SM100 TMA 尾处理",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TmaWarpSpecialized2SmNvf4": "为对应的分块缩放路径选择 TMA 尾处理调度。"
  },
  "knowledge_points": [
    "给定 M=256 的 tile，核对每 CTA 处理 M=128 并为输出写回分配流水线阶段。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.epilogue_tile",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.numeric.bf16",
    "cutlass.gemm.sm100",
    "cutlass.gemm.op_class_block_scaled_sparse_tensor_op"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

int main() {
    using Tile = cute::Shape<cute::Int<256>, cute::_128, cute::_256>;
    using Cluster = cute::Shape<cute::Int<2>, cute::_1, cute::_1>;
    using BF = cutlass::bfloat16_t;
    using Row = cutlass::layout::RowMajor;
    using Schedule = cutlass::epilogue::TmaWarpSpecialized2SmNvf4;
    namespace E = cutlass::epilogue::collective;
    using Epilogue = typename E::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledSparseTensorOp,
        Tile, Cluster, E::EpilogueTileAuto, float, float,
        BF, Row, 8, BF, Row, 8, Schedule>::CollectiveOp;
    static_assert(cute::size<0>(typename Epilogue::CtaTileShape{}) == 128);
    static_assert(Epilogue::DispatchPolicy::StagesD > 0);
}
