/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.epilogue_visitor_softmax",
  "learned": false,
  "title": "EpilogueVisitorSoftmax · 在 epilogue 中同时写出 GEMM 值及行最大值和指数和",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EpilogueVisitorSoftmax": "在 epilogue 中同时写出 GEMM 值及行最大值和指数和"
  },
  "knowledge_points": [
    "单个 warp 调用 visitor 的行、步与片段回调，逐项验证 4×32 GEMM 片段，并独立核对每行最大值和指数和。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_kernel",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.scale_type",
    "cutlass.gemm.sm80",
    "cutlass.numeric.half_t",
    "cutlass.epilogue.ev_visit"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/arch/memory.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/epilogue/threadblock/epilogue_visitor_with_softmax.h>
#include <cmath>

using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Inst = cutlass::gemm::GemmShape<16, 8, 16>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Half = cutlass::half_t;
using End = cutlass::epilogue::thread::LinearCombination<
    float, 4, float, float, cutlass::epilogue::thread::ScaleType::OnlyAlphaScaling>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Kernel = cutlass::gemm::kernel::DefaultGemm<Half, Row, 8, Half, Col, 8, float, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, Tile, Inst, End, Grid, 3, false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;
using Old = Kernel::Epilogue;
using Visitor = cutlass::epilogue::threadblock::EpilogueVisitorSoftmax<
    Tile, Kernel::kThreadCount, Old::OutputTileIterator, float, float, float, float, End>;

__global__ void visit_fragment(float* output, float* maxima, float* sums, Visitor::Params params) {
    int lane = threadIdx.x;
    __shared__ Visitor::SharedStorage storage;
    Old::OutputTileIterator::Params tile_params{Row(32)};
    Visitor visitor(params, storage, {4, 32}, lane, 0, lane, tile_params, tile_params,
                    nullptr, output, maxima, sums);
    visitor.begin_epilogue();
    visitor.begin_step(0);
    visitor.begin_row(0);
    Visitor::AccumulatorFragment fragment{};
    for (int i = 0; i < 4; ++i) fragment[i] = float((lane % 8) * 4 + i) / 8;
    visitor.visit(0, 0, 0, 0, fragment);
    visitor.end_row(0);
    visitor.end_step(0);
    visitor.end_epilogue();
}

int main() {
    float* state;
    auto status = cudaMallocManaged(&state, 136 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 136; ++i) state[i] = -1.f;
    Visitor::Params params{Visitor::Arguments{End::Params{1.f}}};
    visit_fragment<<<1, 32>>>(state, state + 128, state + 132, params);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    float sum = 0;
    for (int c = 0; c < 32; ++c) sum += std::exp(float(c - 31) / 8);
    for (int r = 0; r < 4; ++r) {
        assert(state[128 + r] == 31.f / 8 && std::abs(state[132 + r] - sum) < 1e-4f);
        for (int c = 0; c < 32; ++c) assert(state[32 * r + c] == float(c) / 8);
    }
    status = cudaFree(state);
    assert(status == cudaSuccess);
}
