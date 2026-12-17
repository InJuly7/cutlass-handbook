/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.gemv_epilogue_scaling_params",
  "learned": false,
  "title": "GemvEpilogueWithScalingFactor::Params · 绑定 FP4 输出、缩放和批次步距",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemvEpilogueWithScalingFactor::Params": "绑定 FP4 输出、缩放和批次步距"
  },
  "knowledge_points": [
    "对两个批次分别写回 16 个 FP4。两批的输出尺度分别为 4 和 8，量化值都交替为 3 和 6。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.gemv_epilogue_with_scaling_factor"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "库尾处理固定要求 8 × 16 个线程。四个 warp 必须经过同一个线程块屏障，交换 16 行的累加值。"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/arch/memory.h>
#include <cutlass/epilogue/threadblock/epilogue_with_scaling_factor.h>

using FP4 = cutlass::float_e2m1_t;
using Scale = cutlass::float_e4m3_t;
using Column = cutlass::layout::ColumnMajor;
using Threads = cutlass::gemm::GemmShape<16, 8>;
using GemvEpilogueWithScalingFactor = cutlass::epilogue::threadblock::GemvEpilogueWithScalingFactor<
    16, Threads, float, float, FP4, FP4, Scale, Column, Column>;

using Params = GemvEpilogueWithScalingFactor::Params;

__global__ void store_quantized(FP4* output, Scale* scale) {
    __shared__ GemvEpilogueWithScalingFactor::SharedStorage scratch;
    Params parameters{{output, Column(16)}, scale, 1.f, 0.f, 6.f, 1, 16};
    GemvEpilogueWithScalingFactor store(parameters, scratch);
    const int batch = blockIdx.z;
    const float accumulator = (threadIdx.y % 2 == 0 ? 2.f : 4.f) * (batch + 1);
    store(accumulator, FP4(0.f), batch);
}

int main() {
    unsigned char* packed = nullptr;
    Scale* scale = nullptr;
    auto status = cudaMallocManaged(&packed, 16);
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&scale, 2 * sizeof(Scale));
    assert(status == cudaSuccess);
    const dim3 batches(1, 1, 2);
    const dim3 threads(8, 16);
    store_quantized<<<batches, threads>>>(reinterpret_cast<FP4*>(packed), scale);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(float(scale[0]) == 4.f && float(scale[1]) == 8.f);
    const unsigned char expected = FP4(3.f).raw() | (FP4(6.f).raw() << 4);
    for (int pair = 0; pair < 16; ++pair) assert(packed[pair] == expected);
    status = cudaFree(packed);
    assert(status == cudaSuccess);
    status = cudaFree(scale);
    assert(status == cudaSuccess);
}
