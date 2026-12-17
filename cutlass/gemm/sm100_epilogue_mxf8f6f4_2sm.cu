/* demo-meta
{
  "id": "cutlass.gemm.sm100_epilogue_mxf8f6f4_2sm",
  "learned": false,
  "title": "TmaWarpSpecialized2SmMxf8f6f4 · 选择 2 SM MX 尾处理",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TmaWarpSpecialized2SmMxf8f6f4": "给尾处理构建器指定 MXF8F6F4 的 2 SM TMA 写回计划."
  },
  "knowledge_points": [
    "验证两个 CTA 各自承担 M=128 的尾处理 tile, 并为 D 写回分配至少一个 stage."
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
    using Tile = cute::Shape<cute::_256, cute::_128, cute::_256>;
    using Cluster = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using BF = cutlass::bfloat16_t;
    using Row = cutlass::layout::RowMajor;
    using Schedule = cutlass::epilogue::TmaWarpSpecialized2SmMxf8f6f4;
    namespace E = cutlass::epilogue::collective;
    using Epilogue = typename E::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledSparseTensorOp,
        Tile, Cluster, E::EpilogueTileAuto, float, float,
        BF, Row, 8, BF, Row, 8, Schedule>::CollectiveOp;
    static_assert(cute::size<0>(typename Epilogue::CtaTileShape{}) == 128);
    static_assert(Epilogue::DispatchPolicy::StagesD > 0);
}
