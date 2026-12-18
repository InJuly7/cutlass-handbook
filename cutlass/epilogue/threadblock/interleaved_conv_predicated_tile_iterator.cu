/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.interleaved_conv_predicated_tile_iterator",
  "learned": false,
  "title": "InterleavedConvPredicatedTileIterator · 写回交错卷积输出",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "InterleavedConvPredicatedTileIterator": "根据 TensorNCxHWx 输出布局和线程映射读写带边界保护的片段。"
  },
  "knowledge_points": [
    "单 warp 写入完整 32×32 输出并逐元素读回。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.default_interleaved_conv_thread_map_tensor_op",
    "cutlass.conv.tensor_ncxhwx"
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
    const int lane=threadIdx.x;
    const cutlass::Tensor4DCoord extent{1,1,32,32};
    Iterator cursor({Iterator::Layout::packed(extent)},data,extent,lane,{0,0});
    Iterator::Fragment fragment{};
    for (int i=0;i<Iterator::kIterations;++i,++cursor) {
        for (int j=0;j<fragment.kElements;++j) fragment[j]=lane+1;
        cursor.store(fragment);
    }
    __syncwarp();
    Iterator input({Iterator::Layout::packed(extent)},data,extent,lane,{0,0});
    for (int i=0;i<Iterator::kIterations;++i,++input) {
        input.load(fragment);
        for (int j=0;j<fragment.kElements;++j) assert(fragment[j]==lane+1);
    }
    for (int i=lane;i<1024;i+=32) assert(data[i]==(i/32%8)*4+(i%32)/8+1);
}
int main() {
    int8_t *data=nullptr;
    assert(cudaMalloc(&data,1024)==cudaSuccess);
    check<<<1,32>>>(data);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    assert(cudaFree(data)==cudaSuccess);
}
