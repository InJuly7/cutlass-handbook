/* demo-meta
{
  "id": "cutlass.gemm.v2.stream_k_tile_work_desc",
  "learned": false,
  "title": "TileWorkDesc · 判断一个 Stream-K CTA 是否负责 tile 在 K 轴上的首段或末段",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileWorkDesc": "判断一个 Stream-K CTA 是否负责 tile 在 K 轴上的首段或末段"
  },
  "knowledge_points": [
    "根据全局问题的 K 长度区分首段、中段和尾段，单 warp 核对两个标记的所有组合。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_kernel",
    "cutlass.conv.identity_swizzle",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.v2.gemm_universal_stream_k",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.op_multiply_add",
    "cutlass.gemm.sm80",
    "cutlass.gemm.v2.threadblock_swizzle_stream_k",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cstdint>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/kernel/gemm_universal_streamk.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle_streamk.h>

using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Inst = cutlass::gemm::GemmShape<16, 8, 16>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Half = cutlass::half_t;
using End = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
using Grid = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Base = cutlass::gemm::kernel::DefaultGemm<Half, Row, 8, Half, Col, 8, float, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, Tile, Inst, End, Grid, 3, false,
    cutlass::arch::OpMultiplyAdd>::GemmKernel;

using Mapping = cutlass::gemm::threadblock::ThreadblockSwizzleStreamK;
using StreamKernel = cutlass::gemm::kernel::GemmUniversalStreamk<Base::Mma, Base::Epilogue, Mapping>;

__global__ void classify(int* flags) {
    int lane = threadIdx.x;
    int part = lane % 4;
    StreamKernel::Params params{};
    params.block_mapping.problem_size = {32, 32, 128};
    StreamKernel::TileWorkDesc work{};
    work.k_begin = part * 32;
    work.k_end = (part + 1) * 32;
    flags[lane] = int(work.tile_started()) + 2 * int(work.tile_finished(params));
}

int main() {
    int* flags;
    auto status = cudaMallocManaged(&flags, 32 * sizeof(int));
    assert(status == cudaSuccess);
    classify<<<1, 32>>>(flags);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane)
        assert(flags[lane] == (lane % 4 == 0 ? 1 : lane % 4 == 3 ? 2 : 0));
    status = cudaFree(flags);
    assert(status == cudaSuccess);
}
