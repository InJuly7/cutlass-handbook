/* demo-meta
{
  "id": "cutlass.numeric.sizeof_bits_v",
  "learned": false,
  "title": "cute::sizeof_bits_v - 按逻辑位宽计算打包字节数",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::sizeof_bits_v": "查询 CUTLASS 元素类型的逻辑位宽, 可用于计算打包数据或事务的字节数."
  },
  "knowledge_points": [
    "16 个 int4 元素打包后占 8 字节. 16 个 half 元素占 32 字节."
  ],
  "prerequisites": [
    "cutlass.numeric.int4",
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cute/numeric/numeric_types.hpp>

int main() {
    constexpr int count = 16;
    static_assert(cute::sizeof_bits_v<cutlass::int4b_t> == 4);
    static_assert(count * cute::sizeof_bits_v<cutlass::int4b_t> / 8 == 8);
    static_assert(count * cute::sizeof_bits_v<cutlass::half_t> / 8 == 32);
}
