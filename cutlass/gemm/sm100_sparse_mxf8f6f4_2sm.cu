/* demo-meta
{
  "id": "cutlass.gemm.sm100_sparse_mxf8f6f4_2sm",
  "learned": false,
  "title": "KernelSparseTmaWarpSpecialized2SmMxf8f6f4Sm100 · 构造 SM100 稀疏主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelSparseTmaWarpSpecialized2SmMxf8f6f4Sm100": "为 MXFP8 与 MXFP4 混合输入 选择专用 TMA 稀疏主循环。"
  },
  "knowledge_points": [
    "核对主循环的元数据元素类型及 MMA atom 的 CTA 数。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cute.arch.float_e4m3",
    "cutlass.numeric.float_e2m1_t",
    "cute.layout.size",
    "cutlass.numeric.mx_float4_t",
    "cutlass.gemm.mx_float8_t",
    "cutlass.gemm.sm100",
    "cutlass.gemm.op_class_block_scaled_sparse_tensor_op"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
    using B = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<256>, cute::Int<128>, cute::Int<256>>;
    using Cluster = cute::Shape<cute::Int<2>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelSparseTmaWarpSpecialized2SmMxf8f6f4Sm100;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledSparseTensorOp,
        A, Row, 64, B, Col, 128, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Schedule>::CollectiveOp;
    static_assert(sizeof(typename Mainloop::ElementE) == 1);
    using Mma = typename Mainloop::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 2);
}
