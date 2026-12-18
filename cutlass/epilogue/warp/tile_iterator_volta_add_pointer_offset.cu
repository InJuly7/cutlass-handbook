/* demo-meta
{
  "id": "cutlass.epilogue.warp.tile_iterator_volta_add_pointer_offset",
  "learned": false,
  "title": "TileIteratorVoltaTensorOp::add_pointer_offset · 按元素调整 warp 共享内存写回基址",
  "standard": "c++17",
  "section": "cutlass/epilogue/warp",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TileIteratorVoltaTensorOp::add_pointer_offset": "移动底层共享内存访问指针，保持 lane 布局。"
  },
  "knowledge_points": [
    "用两个 16×32 的连续共享 tile 核对正向偏移及负向复位。"
  ],
  "prerequisites": [
    "cutlass.epilogue.warp.tile_iterator_volta_tensor_op"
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
    constexpr int page=512;
    alignas(16) __shared__ float data[2*page];
    const int lane=threadIdx.x;
    for (int i=lane;i<2*page;i+=32) data[i]=-1.f;
    __syncwarp();
    Iterator cursor({data,Row(32)},lane);
    cursor.TileIteratorVoltaTensorOp::add_pointer_offset(page);
    Iterator::Fragment fragment{};
    for (int i=0;i<Iterator::Fragment::kElements;++i) fragment[i]=7.f;
    cursor.store(fragment);
    cursor.TileIteratorVoltaTensorOp::add_pointer_offset(-page);
    for (int i=0;i<Iterator::Fragment::kElements;++i) fragment[i]=3.f;
    cursor.store(fragment);
    __syncwarp();
    for (int i=lane;i<2*page;i+=32) assert(data[i]==(i<page?3.f:7.f));
}

int main() {
    check<<<1,32>>>();
    assert(cudaDeviceSynchronize()==cudaSuccess);
}
