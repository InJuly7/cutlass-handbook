/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.interleaved_conv_predicated_tile_iterator_add_pointer_offset",
  "learned": false,
  "title": "InterleavedConvPredicatedTileIterator::add_pointer_offset · 调整交错卷积输出的基址",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "InterleavedConvPredicatedTileIterator::add_pointer_offset": "以 Element 为单位向前或向后移动底层输出指针。"
  },
  "knowledge_points": [
    "分别向相邻两个完整输出 tile 写入不同值，核对所有元素。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.interleaved_conv_predicated_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/tensor_ref.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator.h>
namespace E = cutlass::epilogue::threadblock;
using ConvTile = cutlass::gemm::GemmShape<32,32,32>;
using Map=typename E::DefaultInterleavedConvThreadMapTensorOp<ConvTile,ConvTile,1,int8_t,8,32>::Type;
using Iterator=E::InterleavedConvPredicatedTileIterator<Map,int8_t,32>;

__global__ void check(int8_t *data) {
    constexpr int page=1024;
    const int lane=threadIdx.x;
    const cutlass::Tensor4DCoord extent{1,1,32,32};
    Iterator cursor({Iterator::Layout::packed(extent)},data,extent,lane,{0,0});
    cursor.InterleavedConvPredicatedTileIterator::add_pointer_offset(page);
    Iterator::Fragment fragment{};
    for (int j=0;j<fragment.kElements;++j) fragment[j]=7;
    auto shifted=cursor;
    for (int i=0;i<Iterator::kIterations;++i,++shifted) shifted.store(fragment);
    cursor.InterleavedConvPredicatedTileIterator::add_pointer_offset(-page);
    for (int j=0;j<fragment.kElements;++j) fragment[j]=3;
    for (int i=0;i<Iterator::kIterations;++i,++cursor) cursor.store(fragment);
    __syncwarp();
    for (int i=lane;i<2*page;i+=32) assert(data[i]==(i<page?3:7));
}
int main() {
    int8_t *data=nullptr;
    assert(cudaMalloc(&data,2048)==cudaSuccess);
    check<<<1,32>>>(data);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    assert(cudaFree(data)==cudaSuccess);
}
