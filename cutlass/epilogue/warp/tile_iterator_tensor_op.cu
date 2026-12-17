/* demo-meta
{
  "id": "cutlass.epilogue.warp.tile_iterator_tensor_op",
  "learned": false,
  "title": "TileIteratorTensorOp · 按 TensorOp 的线程分工读写带填充的共享内存 tile",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIteratorTensorOp": "按 TensorOp 的线程分工读写带填充的共享内存 tile"
  },
  "knowledge_points": [
    "用一个 warp 写入间距为 16 的 8×8 逻辑 tile，再由不同 lane 读回。核对物理填充和读取值。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/epilogue/warp/tile_iterator_tensor_op.h>

using Tile = cutlass::gemm::GemmShape<16, 8, 16>;
using Row = cutlass::layout::RowMajor;
using Iterator = cutlass::epilogue::warp::TileIteratorTensorOp<Tile, Tile, float, Row>;

__global__ void transfer(float* output) {
    alignas(16) __shared__ float tile[128];
    int lane = threadIdx.x;
    for (int i = lane; i < 128; i += 32) tile[i] = -1.f;
    __syncwarp();
    Iterator write({tile, Row(16)}, lane);
    Iterator::Fragment fragment{float(2 * lane), float(2 * lane + 1)};
    write.store(fragment);
    __syncwarp();
    Iterator read({tile, Row(16)}, (lane + 1) % 32);
    read.load(fragment);
    output[128 + 2 * lane] = fragment[0];
    output[129 + 2 * lane] = fragment[1];
    for (int i = lane; i < 128; i += 32) output[i] = tile[i];
}

int main() {
    float* output;
    auto status = cudaMallocManaged(&output, 192 * sizeof(float));
    assert(status == cudaSuccess);
    transfer<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 128; ++i)
        assert(output[i] == (i % 16 < 8 ? float((i / 16) * 8 + i % 16) : -1.f));
    for (int lane = 0; lane < 32; ++lane) {
        assert(output[128 + 2 * lane] == float(2 * ((lane + 1) % 32)));
        assert(output[129 + 2 * lane] == float(2 * ((lane + 1) % 32) + 1));
    }
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
