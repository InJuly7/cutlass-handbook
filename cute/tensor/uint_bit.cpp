/* demo-meta
{
  "id": "cute.tensor.uint_bit",
  "learned": false,
  "title": "uint_bit - 按逻辑位宽选无符号访问类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "uint_bit": "按指定位宽查找对应的整数类型, 使用 type 取得结果."
  },
  "knowledge_points": [
    "核对 32 位访问和 128 位向量访问对应的类型."
  ],
  "prerequisites": [
    "cute.tensor.uint128"
  ]
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/numeric/int.hpp>

int main() {
    static_assert(std::is_same_v<cute::uint_bit<32>::type, std::uint32_t>);
    static_assert(std::is_same_v<cute::uint_bit<128>::type, cute::uint128_t>);
}
