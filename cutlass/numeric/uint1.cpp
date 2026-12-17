/* demo-meta
{
  "id": "cutlass.numeric.uint1",
  "learned": false,
  "title": "uint1b_t · 用一个逻辑位存储 0 或 1",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "uint1b_t": "用一个逻辑位存储 0 或 1"
  },
  "knowledge_points": [
    "由八个 1 位元素组成的 CUTLASS 数组占一个字节。依次写入交替模式并逐元素读回。"
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ]
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/integer_subbyte.h>

int main() {
    using Bit = cutlass::uint1b_t;
    cutlass::Array<Bit,8> mask{};
    static_assert(sizeof(mask)==1);
    for (int i=0; i<8; ++i) mask[i]=Bit(i%2);
    for (int i=0; i<8; ++i) assert(int(Bit(mask[i]))==i%2);
}
