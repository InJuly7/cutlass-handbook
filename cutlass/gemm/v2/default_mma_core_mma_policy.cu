/* demo-meta
{
  "id": "cutlass.gemm.v2.default_mma_core_mma_policy",
  "learned": false,
  "title": "DefaultMmaCore::MmaPolicy · 取出经典主循环的 warp 策略",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultMmaCore::MmaPolicy": "取得配置选定的 warp 级乘加算子及其 K 轴分区策略。"
  },
  "knowledge_points": [
    "同一个 CTA 的 K tile 是 64，每个 warp 的 K tile 是 32。SM75 两级与 SM80 三级配置均保留 2 个 K 分区及同一 warp tile 形状。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_core"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma_core_sm75.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>

using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Block = cutlass::gemm::GemmShape<128, 64, 64>;
using Warp = cutlass::gemm::GemmShape<64, 32, 32>;
using TuringInstruction = cutlass::gemm::GemmShape<16, 8, 8>;
using AmpereInstruction = cutlass::gemm::GemmShape<16, 8, 16>;

template<class Instruction, int stages>
using Core = cutlass::gemm::threadblock::DefaultMmaCore<
    Block, Warp, Instruction, Half, Row, Half, Col, float, Row,
    cutlass::arch::OpClassTensorOp, stages>;

template<class DefaultMmaCore>
constexpr bool policy_shape() {
    using Policy = typename DefaultMmaCore::MmaPolicy;
    using Operator = typename Policy::Operator;
    return Policy::kPartitionsK == 2 &&
           Operator::Shape::kM == Warp::kM &&
           Operator::Shape::kN == Warp::kN &&
           Operator::Shape::kK == Warp::kK;
}

int main() {
    using Turing = Core<TuringInstruction, 2>;
    using Ampere = Core<AmpereInstruction, 3>;
    static_assert(policy_shape<Turing>() && policy_shape<Ampere>());
}
