/* demo-meta
{
  "id": "cutlass.epilogue.warp.tile_iterator_simt_add_pointer_offset",
  "learned": false,
  "title": "TileIteratorSimt::add_pointer_offset · 按元素调整 warp 共享内存写回基址",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIteratorSimt::add_pointer_offset": "移动底层共享内存访问指针，保持 lane 布局。"
  },
  "knowledge_points": [
    "用两个 4×32 的连续共享 tile 核对正向偏移及负向复位。"
  ],
  "prerequisites": [
    "cutlass.epilogue.warp.tile_iterator_simt"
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
    constexpr int page=128;
    alignas(16) __shared__ float data[2*page];
    const int lane=threadIdx.x;
    for (int i=lane;i<2*page;i+=32) data[i]=-1.f;
    __syncwarp();
    Iterator cursor({data,Row(32)},lane);
    cursor.TileIteratorSimt::add_pointer_offset(page);
    Iterator::Fragment fragment{};
    for (int i=0;i<Iterator::Fragment::kElements;++i) fragment[i]=7.f;
    cursor.store(fragment);
    cursor.TileIteratorSimt::add_pointer_offset(-page);
    for (int i=0;i<Iterator::Fragment::kElements;++i) fragment[i]=3.f;
    cursor.store(fragment);
    __syncwarp();
    for (int i=lane;i<2*page;i+=32) assert(data[i]==(i<page?3.f:7.f));
}

int main() {
    check<<<1,32>>>();
    assert(cudaDeviceSynchronize()==cudaSuccess);
}
