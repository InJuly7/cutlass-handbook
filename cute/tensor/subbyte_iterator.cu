/* demo-meta
{
  "id": "cute.tensor.subbyte_iterator",
  "learned": false,
  "title": "subbyte_iterator · 按 4 位元素访问相邻半字节",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "subbyte_iterator": "按 4 位元素访问相邻半字节"
  },
  "knowledge_points": [
    "启动一个 warp，每个线程写一个独立字节的两个半字节。核对读回的两个逻辑值和最终打包字节。"
  ],
  "prerequisites": [
    "cutlass.numeric.uint4"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void verify(uint8_t* data) {
    auto lane = threadIdx.x;
    using Nibble = cutlass::uint4b_t;
    subbyte_iterator<Nibble> low(data+lane);
    *low = Nibble(lane%16);
    *(low+1) = Nibble(15-lane%16);
    Nibble a = *low;
    Nibble b = *(low+1);
    assert(int(a) == int(lane%16) && int(b) == int(15-lane%16));
}

int main() {
    uint8_t* bytes;
    auto status = cudaMallocManaged(&bytes,32);
    assert(status == cudaSuccess);
    status = cudaMemset(bytes,0,32);
    assert(status == cudaSuccess);
    verify<<<1,32>>>(bytes);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i=0; i<32; ++i) assert(bytes[i] == ((15-i%16)*16+i%16));
    status = cudaFree(bytes);
    assert(status == cudaSuccess);
}
