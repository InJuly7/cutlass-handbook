/* demo-meta
{
  "id": "cutlass.gemm.sm100_sparse_2sm",
  "learned": false,
  "title": "KernelSparseTmaWarpSpecialized2SmSm100 · 构造 SM100 稀疏主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelSparseTmaWarpSpecialized2SmSm100": "为 FP16 稀疏输入与稠密 B 矩阵 选择专用 TMA 稀疏主循环。"
  },
  "knowledge_points": [
    "核对主循环的元数据元素类型及 MMA atom 的 CTA 数。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.half_t",
    "cute.layout.size",
    "cutlass.gemm.sm100",
    "cutlass.gemm.op_class_sparse_tensor_op"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cutlass::half_t;
    using B = cutlass::half_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<256>, cute::Int<128>, cute::Int<64>>;
    using Cluster = cute::Shape<cute::Int<2>, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelSparseTmaWarpSpecialized2SmSm100;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassSparseTensorOp,
        A, Row, 16, B, Col, 8, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Schedule>::CollectiveOp;
    static_assert(sizeof(typename Mainloop::ElementE) == 1);
    using Mma = typename Mainloop::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 2);
}
