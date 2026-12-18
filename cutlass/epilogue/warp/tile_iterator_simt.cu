/* demo-meta
{
  "id": "cutlass.epilogue.warp.tile_iterator_simt",
  "learned": false,
  "title": "TileIteratorSimt · 将 warp 累加片段写入共享内存",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIteratorSimt": "按 warp 线程映射把本次迭代的累加片段写入共享 tile。"
  },
  "knowledge_points": [
    "用一个 warp 将 4×32 的共享 tile 全部写入并逐元素检查。"
  ],
  "prerequisites": [
    "cutlass.gemm.warp.mma_simt",
    "cutlass.gemm.warp.mma_simt_policy"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/warp/mma_simt.h>
#include <cutlass/epilogue/warp/tile_iterator_simt.h>
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Tile = cutlass::gemm::GemmShape<16,32,8>;
using Plan = cutlass::gemm::warp::MmaSimtPolicy<
    cutlass::MatrixShape<4,8>,cutlass::layout::RowMajorInterleaved<2>,cutlass::gemm::GemmShape<4,4,1>>;
using WarpOp = cutlass::gemm::warp::MmaSimt<Tile,float,Row,float,Col,float,Row,Plan>;
using Iterator = cutlass::epilogue::warp::TileIteratorSimt<Tile,WarpOp::ThreadMma,float,Row,Plan>;

__global__ void check() {
    alignas(16) __shared__ float tile[128];
    const int lane=threadIdx.x;
    for (int i=lane;i<128;i+=32) tile[i]=-1.f;
    __syncwarp();
    Iterator cursor({tile,Row(32)},lane);
    Iterator::Fragment fragment{};
    for (int i=0;i<Iterator::Fragment::kElements;++i) fragment[i]=5.f;
    cursor.store(fragment);
    __syncwarp();
    for (int i=lane;i<128;i+=32) assert(tile[i]==5.f);
}

int main() {
    check<<<1,32>>>();
    assert(cudaDeviceSynchronize()==cudaSuccess);
}
