/* demo-meta
{
  "id": "cutlass.numeric.int4",
  "learned": false,
  "title": "int4b_t - 用 4 位表示量化权重",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "int4b_t": "用 CUTLASS 的亚字节标量表示量化值. Array 按逻辑位宽紧凑存储多个值."
  },
  "knowledge_points": [
    "核对逻辑位宽和 8 个值的打包字节数. 改写中间位置后, 核对相邻量化值保持."
  ],
  "prerequisites": [
    "cutlass.numeric.array",
    "cutlass.numeric.sizeof_bits"
  ]
}
*/
#include <cassert>
#include <cutlass/array.h>
#include <cutlass/integer_subbyte.h>

__global__ void probe() {
    using Weight = cutlass::int4b_t;
    using Packed = cutlass::Array<Weight, 8>;
    static_assert(cutlass::sizeof_bits<Weight>::value == 4);
    static_assert(sizeof(Packed) == 4);
    Packed packed;
    for (int i = 0; i < 8; ++i) packed[i] = Weight(i + (-4));
    for (int i = 0; i < 8; ++i) assert(int(Weight(packed[i])) == i + (-4));
    packed[3] = Weight(1);
    assert(int(Weight(packed[3])) == 1);
    assert(int(Weight(packed[2])) == 2 + (-4));
    assert(int(Weight(packed[4])) == 4 + (-4));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
