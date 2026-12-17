/* demo-meta
{
  "id": "cutlass.gemm.adapter_initialize",
  "learned": false,
  "title": "GemmUniversalAdapter::initialize · 登记工作区和设备参数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversalAdapter::initialize": "在提交 kernel 之前绑定参数、准备工作区和 kernel 属性."
  },
  "knowledge_points": [
    "对输出写入哨兵值, 验证初始化成功且同步后输出仍保持该值."
  ],
  "prerequisites": [
    "cutlass.gemm.adapter_call"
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
#include <cutlass/util/device_memory.h>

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
using GemmUniversalAdapter = device::GemmUniversalAdapter<Kernel>;

void check(cutlass::Status s) { assert(s == cutlass::Status::kSuccess); }

int main() {
    constexpr int m = 128, n = 256, k = 64;
    cutlass::HostTensor<H, Row> a({m,k});
    cutlass::HostTensor<H, Col> b({k,n}), c({m,n}), d({m,n});
    for (int i = 0; i < m*k; ++i) a.host_data()[i] = H(1);
    for (int i = 0; i < k*n; ++i) b.host_data()[i] = H(2);
    for (int i = 0; i < m*n; ++i) c.host_data()[i] = H(3);
    d.host_data()[0] = H(11);
    d.sync_device();
    a.sync_device();
    b.sync_device();
    c.sync_device();
    using cutlass::make_cute_packed_stride;
    auto sa = make_cute_packed_stride(Kernel::StrideA{}, make_shape(m,k,1));
    auto sb = make_cute_packed_stride(Kernel::StrideB{}, make_shape(n,k,1));
    auto sc = make_cute_packed_stride(Kernel::StrideC{}, make_shape(m,n,1));
    GemmUniversalAdapter::Arguments args{GemmUniversalMode::kGemm, {m,n,k,1},
        {a.device_data(),sa,b.device_data(),sb},
        {{1.f,1.f},c.device_data(),sc,d.device_data(),sc}};
    GemmUniversalAdapter op;
    check(op.can_implement(args));
    cutlass::device_memory::allocation<uint8_t> workspace(GemmUniversalAdapter::get_workspace_size(args));
    check(op.GemmUniversalAdapter::initialize(args, workspace.get()));
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    d.sync_host();
    assert(float(d.host_data()[0]) == 11);
}
