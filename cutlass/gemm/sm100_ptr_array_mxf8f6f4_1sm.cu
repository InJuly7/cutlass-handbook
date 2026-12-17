/* demo-meta
{
  "id": "cutlass.gemm.sm100_ptr_array_mxf8f6f4_1sm",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecialized1SmMxf8f6f4Sm100 · 为 1 SM 构造 SM100 主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_100a",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecialized1SmMxf8f6f4Sm100": "为 指针数组 GEMM 选择 MXF8F6F4 输入的 TMA warp 专用主循环."
  },
  "knowledge_points": [
    "传入 1 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 1 个 CTA."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cute.arch.float_e4m3",
    "cutlass.gemm.mx_float8_t",
    "cutlass.gemm.sm100",
    "cutlass.gemm.block_scaled_tensor_op"
  ]
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using Elem = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
    using AOrder = cutlass::layout::RowMajor*;
    using BOrder = cutlass::layout::ColumnMajor*;
    using Tile = cute::Shape<cute::Int<128>, cute::_256, cute::Int<128>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmMxf8f6f4Sm100;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp,
        Elem, AOrder, 16, Elem, BOrder, 16, float,
        Tile, Cluster, cutlass::gemm::collective::StageCountAuto, Schedule>::CollectiveOp;
    using Tiled = typename Mainloop::TiledMma;
    static_assert(cute::size(typename Tiled::AtomThrID{}) == 1);
}
