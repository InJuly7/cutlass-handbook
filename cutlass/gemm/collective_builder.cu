/* demo-meta
{
  "id": "cutlass.gemm.collective_builder",
  "learned": false,
  "title": "CollectiveBuilder · 选择主循环和尾处理类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "CollectiveBuilder": "根据类型、架构和分块配置选择主循环或尾处理类型"
  },
  "knowledge_points": [
    "先取得尾处理的共享存储大小，再供主循环推导缓冲级数。A、B 对齐参数以元素数计，核对 16 字节等于 8 个 FP16 元素。"
  ],
  "prerequisites": [
    "cutlass.gemm.stage_count",
    "cutlass.layout.row_major",
    "cutlass.layout.column_major",
    "cutlass.numeric.half_t",
    "cute.layout.make_shape",
    "cutlass.gemm.sm90",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.epilogue_tile",
    "cutlass.gemm.epilogue_schedule",
    "cutlass.gemm.kernel_schedule",
    "cute.layout.shape"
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

int main() {
    static_assert(align_elems == 8 && align_elems * sizeof(H) == 16);
    static_assert(Stages::bytes == sizeof(End::SharedStorage));
    static_assert(sizeof(Main::SharedStorage) > 0);
}
