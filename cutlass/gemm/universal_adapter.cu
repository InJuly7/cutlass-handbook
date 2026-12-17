/* demo-meta
{
  "id": "cutlass.gemm.universal_adapter",
  "learned": false,
  "title": "GemmUniversalAdapter · 包装内核类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalAdapter": "将内核类型包装为设备调用接口"
  },
  "knowledge_points": [
    "适配器保留被包装的内核类型, 提供调用参数类型."
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_universal",
    "cutlass.gemm.gemm_universal"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <cutlass/util/host_tensor.h>

using namespace cute;
using namespace cutlass::gemm;
namespace epi = cutlass::epilogue::collective;
using H = cutlass::half_t;
using Col = cutlass::layout::ColumnMajor;
using Row = cutlass::layout::RowMajor;
using TileShape = Shape<_128, _128, _64>;
using Cluster = Shape<_1, _1, _1>;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
constexpr int align_elems = 16 / sizeof(H);

using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster,
    epi::EpilogueTileAuto, float, float, H, Col, align_elems,
    H, Col, align_elems, epi::EpilogueScheduleAuto>::CollectiveOp;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, H, Row, align_elems,
    H, Col, align_elems, float, TileShape, Cluster, Stages,
    collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Shape<int,int,int,int>, Main, End>;
using Adapter = device::GemmUniversalAdapter<Kernel>;

int main() {
    static_assert(std::is_same_v<Adapter::GemmKernel, Kernel>);
    static_assert(sizeof(Adapter::Arguments) > 0);
}
