/* demo-meta
{
  "id": "cutlass.gemm.adapter_collective_epilogue",
  "learned": false,
  "title": "GemmUniversalAdapter::CollectiveEpilogue · 从设备适配器取得尾处理",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalAdapter::CollectiveEpilogue": "从设备适配器取得尾处理"
  },
  "knowledge_points": [
    "确认设备层公开的尾处理与 kernel 携带的尾处理属于同一个类型。"
  ],
  "prerequisites": [
    "cutlass.gemm.universal_adapter",
    "cutlass.gemm.kernel_collective_epilogue"
  ],
  "cuda_arch": "sm_90a"
}
*/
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
    using Bound = GemmUniversalAdapter::CollectiveEpilogue;
    static_assert(std::is_same_v<Bound, GemmUniversal::CollectiveEpilogue>);
}
