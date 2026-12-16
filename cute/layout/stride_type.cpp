/* demo-meta
{
  "id": "cute.layout.stride_type",
  "learned": false,
  "title": "Stride · 显式写出步长类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Stride": "在类型中固定部分轴的步长, 其余轴可在运行时给出."
  },
  "knowledge_points": [
    "第二个轴步长恒为 1, 第一个轴可传入 5."
  ],
  "prerequisites": [
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using S = cute::Stride<int, cute::_1>;
    auto step = cute::make_stride(5, cute::_1{});
    static_assert(std::is_same_v<S, decltype(step)>);
}
