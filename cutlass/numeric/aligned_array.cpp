/* demo-meta
{
  "id": "cutlass.numeric.aligned_array",
  "learned": false,
  "title": "AlignedArray · 对齐由类型保证",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "AlignedArray": "固定元素数和对齐要求, 可作为一次向量访问的类型"
  },
  "knowledge_points": [
    "连续 4 个 float 共 16 字节, 本例类型的对齐要求也为 16 字节."
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/array.h>

using namespace cute;

int main() {
    using Pack = cutlass::AlignedArray<float, 4>;
    static_assert(sizeof(Pack) == 16);
    static_assert(alignof(Pack) == 16);
}
