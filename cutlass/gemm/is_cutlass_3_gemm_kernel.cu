/* demo-meta
{
  "id": "cutlass.gemm.is_cutlass_3_gemm_kernel",
  "learned": false,
  "title": "IsCutlass3GemmKernel · 判断 GEMM 内核是否公开 ProblemShape",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "IsCutlass3GemmKernel": "用内核是否存在 ProblemShape 类型来选择 CUTLASS 3.x 适配路径."
  },
  "knowledge_points": [
    "从 Hopper 通用设备适配器和经典 SIMT 设备包装器分别取得内核，核对 trait 的真值."
  ],
  "prerequisites": [
    "cutlass.gemm.adapter_gemm_kernel",
    "cutlass.gemm.device_gemm_kernel"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/device/gemm.h>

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
using Kernel = Gemm::kernel::GemmUniversal<Problem, Main, End>;

int main() {
    using Classic = Gemm::device::Gemm<float, Col, float, Col, float, Col>;
    using Modern = Gemm::device::GemmUniversalAdapter<Kernel>;
    static_assert(Gemm::detail::IsCutlass3GemmKernel<Modern::GemmKernel>::value);
    static_assert(!Gemm::detail::IsCutlass3GemmKernel<Classic::GemmKernel>::value);
}
