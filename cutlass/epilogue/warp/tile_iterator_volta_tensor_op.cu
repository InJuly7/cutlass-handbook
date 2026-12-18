/* demo-meta
{
  "id": "cutlass.epilogue.warp.tile_iterator_volta_tensor_op",
  "learned": false,
  "title": "TileIteratorVoltaTensorOp · 将 warp 累加片段写入共享内存",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIteratorVoltaTensorOp": "按 warp 线程映射把本次迭代的累加片段写入共享 tile。"
  },
  "knowledge_points": [
    "用一个 warp 将 16×32 的共享 tile 全部写入并逐元素检查。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.layout.row_major"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/tensor_ref.h>
#include <cutlass/epilogue/warp/tile_iterator_volta_tensor_op.h>
using Row = cutlass::layout::RowMajor;
using Tile = cutlass::gemm::GemmShape<32,32,32>;
using Interleaved = cutlass::gemm::GemmShape<32,32,4>;
using Iterator = cutlass::epilogue::warp::TileIteratorVoltaTensorOp<Tile,Interleaved,float,Row>;

__global__ void check() {
    alignas(16) __shared__ float tile[512];
    const int lane=threadIdx.x;
    for (int i=lane;i<512;i+=32) tile[i]=-1.f;
    __syncwarp();
    Iterator cursor({tile,Row(32)},lane);
    Iterator::Fragment fragment{};
    for (int i=0;i<Iterator::Fragment::kElements;++i) fragment[i]=5.f;
    cursor.store(fragment);
    __syncwarp();
    for (int i=lane;i<512;i+=32) assert(tile[i]==5.f);
}

int main() {
    check<<<1,32>>>();
    assert(cudaDeviceSynchronize()==cudaSuccess);
}
