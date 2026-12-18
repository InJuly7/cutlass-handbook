/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_predicated_tile_iterator_add_pointer_offset",
  "learned": false,
  "title": "PredicatedTileIterator::add_pointer_offset · 偏移尾处理输出与读取的基址",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileIterator::add_pointer_offset": "同步移动受谓词保护的读写基址，偏移单位为元素。"
  },
  "knowledge_points": [
    "把相同边界掩码应用于第二批 32×32 数据，核对所有有效元素读取、写回和边界哨兵，再复位验证首批数据。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.output_predicated_tile_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/arch/memory.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator.h>

using Tile = cutlass::gemm::GemmShape<32,32,32>;
using Row = cutlass::layout::RowMajor;
using Mapping = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile,Tile,float,2,1>;

using Iterator = cutlass::epilogue::threadblock::PredicatedTileIterator<Mapping,float>;
__global__ void check(float* data) {
    Iterator::Params params{Row(32)};
    Iterator cursor(params,data,{29,30},threadIdx.x);
    cursor.PredicatedTileIterator::add_pointer_offset(1024);
    Iterator current=cursor;
    for (int step=0;step<Iterator::kIterations;++step) {
        Iterator::Fragment fragment{};
        current.load(fragment);
        for (int i=0;i<Iterator::Fragment::kElements;++i)
            if (fragment[i]==2.f) fragment[i]=9.f;
        current.store(fragment);
        ++current;
    }
    cursor.PredicatedTileIterator::add_pointer_offset(-1024);
    Iterator::Fragment restored{};
    cursor.load(restored);
    if (threadIdx.x == 0) assert(restored[0]==1.f);
}
int main() {
    float* data;
    assert(cudaMallocManaged(&data,2048*sizeof(float))==cudaSuccess);
    for (int i=0;i<2048;++i) data[i]=i<1024?1.f:2.f;
    check<<<1,32>>>(data);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    for (int i=0;i<1024;++i) {
        assert(data[i]==1.f);
        assert(data[1024+i]==(i/32<29 && i%32<30?9.f:2.f));
    }
    assert(cudaFree(data)==cudaSuccess);
}
