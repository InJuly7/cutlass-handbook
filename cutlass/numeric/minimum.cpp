/* demo-meta
{
  "id": "cutlass.numeric.minimum",
  "learned": false,
  "title": "cutlass::minimum · 逐对选择两个数组各位置的较小值",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cutlass::minimum": "逐对选择两个数组各位置的较小值"
  },
  "knowledge_points": [
    "比较 (−2,4) 和 (3,−7)，验证较小值逐元素得到 (-2,-7)。"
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
#include <cutlass/array.h>

int main() {
    using Pair = cutlass::Array<float,2>;
    const Pair a{-2.f,4.f}, b{3.f,-7.f};
    const auto selected=cutlass::minimum<Pair>{}(a,b);
    assert(selected[0]==-2.f && selected[1]==-7.f);
}
