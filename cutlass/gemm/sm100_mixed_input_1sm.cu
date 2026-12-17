/* demo-meta
{
  "id": "cutlass.gemm.sm100_mixed_input_1sm",
  "learned": false,
  "title": "KernelTmaWarpSpecialized1SmMixedInputSm100 · 构造矩阵乘主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecialized1SmMixedInputSm100": "在一个 SM 内装入混合精度输入并转换窄操作数后参与乘加。"
  },
  "knowledge_points": [
    "核对 INT4 A 输入和 BF16 的 A 乘加类型，以及 MMA atom 的 CTA 数。"
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.int4",
    "cutlass.numeric.bf16",
    "cutlass.epilogue.tuple",
    "cute.layout.size",
    "cutlass.gemm.sm100"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using A = cute::tuple<cutlass::int4b_t>;
    using B = cutlass::bfloat16_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::Int<128>, cute::Int<128>, cute::Int<128>>;
    using Cluster = cute::Shape<cute::Int<1>, cute::_1, cute::_1>;
    using Policy = cutlass::gemm::KernelTmaWarpSpecialized1SmMixedInputSm100;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
        A, Row, 32, B, Col, 8, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Policy>::CollectiveOp;
    using Mma = typename Mainloop::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 1);
    static_assert(std::is_same_v<typename Mainloop::ElementA, cutlass::int4b_t>);
    static_assert(std::is_same_v<typename Mainloop::ElementAMma, B>);
}
