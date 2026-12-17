/* demo-meta
{
  "id": "cutlass.gemm.adapter_epilogue_output_op",
  "learned": false,
  "title": "GemmUniversalAdapter::EpilogueOutputOp · 从设备接口取得输出算子",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalAdapter::EpilogueOutputOp": "从设备接口取得输出算子"
  },
  "knowledge_points": [
    "CuTe 3.x 适配器公开 collective 提供的操作类型。SM90 TMA 尾处理通过融合回调选定该类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.adapter_collective_epilogue"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
using namespace cute;
namespace Gemm = cutlass::gemm;
namespace Epi = cutlass::epilogue::collective;

using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileMNK = Shape<_128, _64, _64>;
using Cluster = Shape<_1, _1, _1>;
using Problem = Shape<int, int, int, int>;

using End = Epi::CollectiveBuilder<Arch, Op, TileMNK, Cluster, Epi::EpilogueTileAuto,
    float, float, H, Row, 8, H, Col, 8, Epi::EpilogueScheduleAuto>::CollectiveOp;
using Stages = Gemm::collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = Gemm::collective::CollectiveBuilder<Arch, Op, H, Row, 8, H, Row, 8,
    float, TileMNK, Cluster, Stages, Gemm::collective::KernelScheduleAuto>::CollectiveOp;
using GemmUniversal = Gemm::kernel::GemmUniversal<Problem, Main, End>;
using GemmUniversalAdapter = Gemm::device::GemmUniversalAdapter<GemmUniversal>;

int main() {
    using Selected = GemmUniversalAdapter::EpilogueOutputOp;
    static_assert(std::is_same_v<Selected, End::ThreadEpilogueOp>);
}
