/* demo-meta
{
  "id": "cutlass.numeric.sizeof_bits",
  "learned": false,
  "title": "sizeof_bits · 按位计算访问宽度",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "sizeof_bits": "取得元素类型的位数. 除以 8 才是整字节类型的字节数."
  },
  "knowledge_points": [
    "一次 128 位访问可以承载 8 个 half 或 4 个 float."
  ],
  "prerequisites": [
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    static_assert(cutlass::sizeof_bits<cutlass::half_t>::value == 16);
    static_assert(128 / cutlass::sizeof_bits<cutlass::half_t>::value == 8);
    static_assert(128 / cutlass::sizeof_bits<float>::value == 4);
}
