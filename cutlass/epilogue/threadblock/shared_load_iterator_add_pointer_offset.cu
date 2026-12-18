/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.shared_load_iterator_add_pointer_offset",
  "learned": false,
  "title": "SharedLoadIterator::add_pointer_offset · 按元素移动共享内存读取位置",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SharedLoadIterator::add_pointer_offset": "在保持输出线程映射的前提下偏移共享内存读取指针。"
  },
  "knowledge_points": [
    "同一 warp 从两个连续 tile 读取相同的逻辑坐标，核对第二 tile 每元素相对第一 tile 增加 1024，并验证倒退复位。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.shared_load_iterator"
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
#include <cutlass/epilogue/threadblock/shared_load_iterator.h>

using Tile = cutlass::gemm::GemmShape<32,32,32>;
using Row = cutlass::layout::RowMajor;
using Mapping = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile,Tile,float,2,1>;

using Compact = Mapping::CompactedThreadMap;
using Iterator = cutlass::epilogue::threadblock::SharedLoadIterator<Compact,float>;
__global__ void check() {
    alignas(16) __shared__ float data[2048];
    int lane=threadIdx.x;
    for (int i=lane;i<2048;i+=32) data[i]=float(i);
    __syncwarp();
    Iterator cursor({data,Row(32)},lane);
    Iterator::Fragment base{},next{},restored{};
    cursor.load(base);
    cursor.SharedLoadIterator::add_pointer_offset(1024);
    cursor.load(next);
    cursor.SharedLoadIterator::add_pointer_offset(-1024);
    cursor.load(restored);
    for (int i=0;i<Iterator::Fragment::kElements;++i) {
        assert(next[i]==base[i]+1024.f);
        assert(restored[i]==base[i]);
    }
}
int main() {
    check<<<1,32>>>();
    assert(cudaDeviceSynchronize()==cudaSuccess);
}
