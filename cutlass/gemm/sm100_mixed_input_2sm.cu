/* demo-meta
{
  "id": "cutlass.gemm.sm100_mixed_input_2sm",
  "learned": false,
  "title": "KernelTmaWarpSpecialized2SmMixedInputSm100 · 构造 2 SM 混合位宽主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelTmaWarpSpecialized2SmMixedInputSm100": "按输入类型指定混合位宽 TMA 主循环, 在乘加前转换窄位宽输入."
  },
  "knowledge_points": [
    "用 INT4 和 BF16 实例化 2 SM 主循环, 验证窄输入转换为 BF16 并交给 MMA."
  ],
  "prerequisites": [
    "cutlass.gemm.collective_builder",
    "cutlass.gemm.stage_auto",
    "cute.layout.size",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.bf16",
    "cutlass.numeric.int4",
    "cutlass.epilogue.tuple",
    "cutlass.gemm.sm100"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

int main() {
    using Narrow = cutlass::int4b_t;
    using Wide = cutlass::bfloat16_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Tile = cute::Shape<cute::_256, cute::_128, cute::_128>;
    using Cluster = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Schedule = cutlass::gemm::KernelTmaWarpSpecialized2SmMixedInputSm100;
    using Main = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
        cute::tuple<Narrow>, Row, 32, Wide, Col, 8, float, Tile, Cluster,
        cutlass::gemm::collective::StageCountAuto, Schedule>::CollectiveOp;
    using Mma = typename Main::TiledMma;
    static_assert(cute::size(typename Mma::AtomThrID{}) == 2);
    static_assert(std::is_same_v<typename Main::ElementA, Narrow>);
    static_assert(std::is_same_v<typename Main::ElementAMma, Wide>);
}
