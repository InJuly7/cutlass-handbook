/* demo-meta
{
  "id": "cute.tensor.uint_bit_t",
  "learned": false,
  "title": "uint_bit_t - 直接取得按位宽选出的类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "uint_bit_t": "按编译期位数返回对应的无符号标量或宽向量类型."
  },
  "knowledge_points": [
    "将两个 8 字节元素所需的位宽换算为一个 128 位访问类型."
  ],
  "prerequisites": [
    "cute.tensor.uint_bit"
  ]
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/numeric/int.hpp>

int main() {
    constexpr int bits = 2 * sizeof(std::uint64_t) * 8;
    using Access = cute::uint_bit_t<bits>;
    static_assert(std::is_same_v<Access, cute::uint_bit<bits>::type>);
    static_assert(sizeof(Access) == 2 * sizeof(std::uint64_t));
}
