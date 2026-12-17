/* demo-meta
{
  "id": "cutlass.gemm.adapter_grid_shape",
  "learned": false,
  "title": "Adapter::get_grid_shape · 从 GEMM 适配器读取启动网格",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "Adapter::get_grid_shape": "用设备适配器从用户参数或已经转换的内核参数读取实际启动尺寸。"
  },
  "knowledge_points": [
    "用相同的 GEMM 参数核对两条入口都返回 6 个 CTA。只计算网格，不发射 kernel。"
  ],
  "prerequisites": [
    "cutlass.gemm.universal_adapter",
    "cutlass.gemm.scheduler_grid_shape",
    "cutlass.epilogue.underlying",
    "cutlass.layout.make_cute_packed_stride"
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
    constexpr int m = 256, n = 384, k = 64;
    H* memory;
    auto status = cudaMalloc(&memory, (m * k + n * k + 2 * m * n) * sizeof(H));
    assert(status == cudaSuccess);
    H* a = memory;
    H* b = a + m * k;
    H* c = b + n * k;
    H* d = c + m * n;

    const auto sa = cutlass::make_cute_packed_stride(Kernel::StrideA{}, make_shape(m, k, 1));
    const auto sb = cutlass::make_cute_packed_stride(Kernel::StrideB{}, make_shape(n, k, 1));
    const auto sc = cutlass::make_cute_packed_stride(Kernel::StrideC{}, make_shape(m, n, 1));
    Adapter::Arguments args{GemmUniversalMode::kGemm, {m, n, k, 1},
                            {a, sa, b, sb}, {{1.f, 0.f}, c, sc, d, sc}};
    args.hw_info.sm_count = 8;
    const auto from_arguments = Adapter::get_grid_shape(args);

    const auto params = Kernel::to_underlying_arguments(args, nullptr);
    const auto from_params = Adapter::get_grid_shape(params);
    assert(from_arguments.x == from_params.x);
    assert(from_arguments.y == from_params.y);
    assert(from_arguments.z == from_params.z);
    assert(from_arguments.x * from_arguments.y * from_arguments.z == 6);
    status = cudaFree(memory);
    assert(status == cudaSuccess);
}
