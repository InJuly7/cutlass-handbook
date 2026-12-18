/* demo-meta
{
  "id": "cute.tensor.uint_byte_t",
  "learned": false,
  "title": "uint_byte_t - 按字节数选择向量访问类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "uint_byte_t": "以字节为单位查询无符号访问类型."
  },
  "knowledge_points": [
    "用四个 4 字节元素组成一组, 核对查询返回 16 字节类型."
  ],
  "prerequisites": [
    "cute.tensor.uint_bit_t"
  ]
}
*/
#include <cstdint>
#include <type_traits>
#include <cute/numeric/int.hpp>

int main() {
    constexpr int bytes = sizeof(std::uint32_t) * 4;
    using Access = cute::uint_byte_t<bytes>;
    static_assert(std::is_same_v<Access, cute::uint_bit_t<8 * bytes>>);
    static_assert(sizeof(Access) == bytes);
}
