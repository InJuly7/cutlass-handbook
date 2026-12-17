/* demo-meta
{
  "id": "cute.tensor.is_subbyte_v",
  "learned": false,
  "title": "is_subbyte_v · 区分逻辑元素宽度不足一字节的类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "is_subbyte_v": "区分逻辑元素宽度不足一字节的类型"
  },
  "knowledge_points": [
    "4 位整数和 E2M1 通过检查, 8 位整数与 float 不通过. 检查使用逻辑位宽."
  ],
  "prerequisites": [
    "cutlass.numeric.uint4",
    "cutlass.numeric.float_e2m1_t"
  ]
}
*/
#include <cute/numeric/numeric_types.hpp>

int main() {
    static_assert(cute::is_subbyte_v<cutlass::uint4b_t>);
    static_assert(cute::is_subbyte_v<cutlass::float_e2m1_t>);
    static_assert(!cute::is_subbyte_v<uint8_t>);
    static_assert(!cute::is_subbyte_v<float>);
}
