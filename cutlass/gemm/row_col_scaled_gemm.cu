/* demo-meta
{
  "id": "cutlass.gemm.row_col_scaled_gemm",
  "learned": false,
  "title": "组合 · 在 GEMM 尾处理同时应用行缩放、列缩放与列偏置",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "尾处理用列向量按 M 缩放、行向量按 N 缩放, 复用同一列偏置.",
    "从 INT8 的整数累加值出发, 用独立参考值核对每个输出. 两个缩放向量互不相同."
  ],
  "prerequisites": [
    "cutlass.gemm.adapter_call",
    "cutlass.gemm.epi_tma_cooperative",
    "cutlass.gemm.kernel_cooperative",
    "cutlass.epilogue.row_broadcast",
    "cutlass.epilogue.sm90_evt",
    "cutlass.epilogue.plus",
    "cutlass.epilogue.multiplies"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/host_tensor.h>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;
using namespace cutlass::gemm;
namespace epi = cutlass::epilogue::collective;
namespace fusion = cutlass::epilogue::fusion;
using Arch = cutlass::arch::Sm90;
using Op = cutlass::arch::OpClassTensorOp;
using H = cutlass::half_t;
using Input = int8_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using TileShape = Shape<_128, _128, _64>;
using Cluster = Shape<_1, _1, _1>;


constexpr auto Round = cutlass::FloatRoundStyle::round_to_nearest;
using RowLeaf = fusion::Sm90RowBroadcast<0, TileShape, float>;
using ColLeaf = fusion::Sm90ColBroadcast<0, TileShape, float>;
using Multiply = fusion::Sm90Compute<cutlass::multiplies, float, float, Round>;
using Add = fusion::Sm90Compute<cutlass::plus, H, float, Round>;
using ScaleProduct = fusion::Sm90EVT<Multiply, ColLeaf, RowLeaf>;
using Scaled = fusion::Sm90EVT<Multiply, fusion::Sm90AccFetch, ScaleProduct>;
using Output = fusion::Sm90EVT<Add, Scaled, RowLeaf>;
using End = epi::CollectiveBuilder<Arch, Op, TileShape, Cluster, epi::EpilogueTileAuto,
    int32_t, float, void, Col, 8, H, Col, 8, cutlass::epilogue::TmaWarpSpecializedCooperative,
    Output>::CollectiveOp;
using Stages = collective::StageCountAutoCarveout<sizeof(End::SharedStorage)>;
using Main = collective::CollectiveBuilder<Arch, Op, Input, Row, 16, Input, Col, 16, int32_t,
    TileShape, Cluster, Stages, KernelTmaWarpSpecializedCooperative>::CollectiveOp;
using Kernel = kernel::GemmUniversal<Shape<int,int,int,int>, Main, End>;
using Gemm = device::GemmUniversalAdapter<Kernel>;

void check(cutlass::Status s) { assert(s == cutlass::Status::kSuccess); }
void check(cudaError_t s) { assert(s == cudaSuccess); }

int main() {
    constexpr int m = 128, n = 128, k = 64;
    Input *a, *b;
    H* d;
    float *row, *col, *bias;
    check(cudaMallocManaged(&a, m*k*sizeof(Input)));
    check(cudaMallocManaged(&b, n*k*sizeof(Input)));
    check(cudaMallocManaged(&d, m*n*sizeof(H)));
    check(cudaMallocManaged(&row, m*sizeof(float)));
    check(cudaMallocManaged(&col, n*sizeof(float)));
    check(cudaMallocManaged(&bias, n*sizeof(float)));
    for (int i = 0; i < m*k; ++i) a[i] = 1;
    for (int i = 0; i < n*k; ++i) b[i] = 2;
    for (int i = 0; i < m; ++i) row[i] = 0.25f * (1 + i % 4);
    for (int j = 0; j < n; ++j) {
        col[j] = 0.5f * (1 + j % 3);
        bias[j] = j % 7;
    }

    using cutlass::make_cute_packed_stride;
    auto sa = make_cute_packed_stride(Kernel::StrideA{}, make_shape(m,k,1));
    auto sb = make_cute_packed_stride(Kernel::StrideB{}, make_shape(n,k,1));
    auto sc = make_cute_packed_stride(Kernel::StrideC{}, make_shape(m,n,1));
    auto sd = make_cute_packed_stride(Kernel::StrideD{}, make_shape(m,n,1));
    Output::Arguments fused{{{}, {{row}, {col}, {}}, {}}, {bias}, {}};
    Gemm::Arguments args{GemmUniversalMode::kGemm, {m,n,k,1},
        {a,sa,b,sb}, {fused, nullptr, sc, d, sd}};
    Gemm op;
    check(op.can_implement(args));
    cutlass::device_memory::allocation<uint8_t> workspace(Gemm::get_workspace_size(args));
    check(op.initialize(args, workspace.get()));
    check(op.run());
    check(cudaDeviceSynchronize());
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            assert(float(d[i + j*m]) == 2*k*row[i]*col[j] + bias[j]);
    check(cudaFree(bias));
    check(cudaFree(col));
    check(cudaFree(row));
    check(cudaFree(d));
    check(cudaFree(b));
    check(cudaFree(a));
}
