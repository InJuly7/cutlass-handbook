/* demo-meta
{
  "id": "cute.tma.store_im2col",
  "learned": false,
  "title": "SM90_TMA_STORE_IM2COL · 以 im2col 坐标写回通道块",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_STORE_IM2COL": "以 im2col 坐标写回通道块"
  },
  "knowledge_points": [
    "用 im2col 描述符对 (通道 0, 宽度 1, 批次 1) 写回 16 个连续通道, 校验全局偏移 80 对应的 tile."
  ],
  "prerequisites": [
    "cute.tma.store_3d"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/cuda_host_adapter.hpp>

using namespace cute;

TmaDescriptor encode(float* data) {
    alignas(64) TmaDescriptor map{};
    uint64_t shape[] = {16, 4, 2};
    uint64_t strides[] = {64, 256};
    int lower[] = {0};
    int upper[] = {0};
    uint32_t step[] = {1, 1, 1};
    auto status = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeIm2col)(
        reinterpret_cast<CUtensorMap*>(&map), CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        3, data, shape, strides, lower, upper, 16, 1, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    assert(status == CUDA_SUCCESS);
    return map;
}

__global__ void probe(CUTE_GRID_CONSTANT TmaDescriptor const map) {
    alignas(128) __shared__ float scratch[16];
    if (threadIdx.x == 0) {
        for (int i = 0; i < 16; ++i) scratch[i] = i + 1;
        tma_store_fence();
        SM90_TMA_STORE_IM2COL::copy(&map, scratch, 0, 1, 1);
        tma_store_arrive();
        tma_store_wait<0>();
    }
}

int main() {
    float* data;
    auto status = cudaMallocManaged(&data, 128 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 128; ++i) data[i] = 5.f;
    probe<<<1, 32>>>(encode(data));
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 128; ++i) {
        float expected = i >= 80 && i < 96 ? i - 80 + 1 : 5.f;
        assert(data[i] == expected);
    }
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
