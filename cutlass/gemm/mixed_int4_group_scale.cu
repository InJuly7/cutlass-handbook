/* demo-meta
{
  "id": "cutlass.gemm.mixed_int4_group_scale",
  "learned": false,
  "title": "组合 · 将 INT4 权重按 K 分组解量化后做 GEMM",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "A 用 BF16, B 用紧凑的有符号 INT4. 一个输出列沿 K 使用两个不同缩放值.",
    "用 CuTe tuple 将权重与缩放类型配对, 交换并转置乘法的描述. H20 实跑结果与逐元素参考一致."
  ],
  "prerequisites": [
    "cutlass.numeric.int4",
    "cutlass.numeric.bf16",
    "cutlass.epilogue.tuple",
    "cute.tensor.make_tensor",
    "cutlass.gemm.adapter_call",
    "cutlass.gemm.kernel_cooperative",
    "cutlass.gemm.epi_tma_cooperative"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;
using namespace cutlass::gemm;
namespace epi = cutlass::epilogue::collective;
using H = cutlass::bfloat16_t;
using Weight = cutlass::int4b_t;
using TileShape = Shape<_128,_128,_64>;
using Cluster = Shape<_1,_1,_1>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster, epi::EpilogueTileAuto,
    float, float, void, Col, 8, H, Col, 8, cutlass::epilogue::TmaWarpSpecializedCooperative>::CollectiveOp;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, cute::tuple<Weight,H>, Row, 32, H, Col, 8,
    float, TileShape, Cluster, Stages, KernelTmaWarpSpecializedCooperative>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Shape<int,int,int,int>, Main, End>;
using Gemm = device::GemmUniversalAdapter<Kernel>;

void check(cudaError_t s) { assert(s == cudaSuccess); }
void check(cutlass::Status s) { assert(s == cutlass::Status::kSuccess); }

template<class T>
T* managed(int count) {
    T* result;
    check(cudaMallocManaged(&result, count * sizeof(T)));
    return result;
}

int main() {
    constexpr int m = 64, n = 128, k = 128, group = 64;
    using PackedRow = cutlass::Array<Weight, k>;
    static_assert(sizeof(PackedRow) == k/2);
    H* a = managed<H>(m*k);
    auto* packed = managed<PackedRow>(n);
    H* scales = managed<H>(n*2);
    H* d = managed<H>(m*n);
    using cutlass::make_cute_packed_stride;
    auto sb = make_cute_packed_stride(Kernel::StrideA{}, make_shape(n,k,1));
    auto sa = make_cute_packed_stride(Kernel::StrideB{}, make_shape(m,k,1));
    auto ss = make_cute_packed_stride(Main::StrideScale{}, make_shape(n,2,1));
    auto sd = make_cute_packed_stride(Kernel::StrideD{}, make_shape(n,m,1));
    auto sc = make_cute_packed_stride(Kernel::StrideC{}, make_shape(n,m,1));
    auto scale = make_tensor(scales, make_layout(make_shape(n,2,1), ss));
    for (int i = 0; i < m*k; ++i) a[i] = H(float(1 + (i/k)%2));
    for (int col = 0; col < n; ++col) {
        for (int ix = 0; ix < k; ++ix) packed[col][ix] = Weight(ix < group ? -2 : 3);
        scale(col,0,0) = H(0.5f);
        scale(col,1,0) = H(float(1 + col%3));
    }

    Gemm::Arguments args{GemmUniversalMode::kGemm, {n,m,k,1},
        {reinterpret_cast<Weight const*>(packed),sb,a,sa,scales,ss,group},
        {{1.f,0.f},nullptr,sc,d,sd}};
    Gemm op;
    check(op.can_implement(args));
    cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(args));
    check(op.initialize(args, workspace.get()));
    check(op.run());
    check(cudaDeviceSynchronize());

    for (int row = 0; row < m; ++row)
        for (int col = 0; col < n; ++col) {
            float expected = group*(1+row%2)*(-1 + 3*(1+col%3));
            assert(float(d[col + row*n]) == float(H(expected)));
        }
    check(cudaFree(d));
    check(cudaFree(scales));
    check(cudaFree(packed));
    check(cudaFree(a));
}
