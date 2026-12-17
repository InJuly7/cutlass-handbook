/* demo-meta
{
  "id": "cute.tensor.make_zip_tensor",
  "learned": false,
  "title": "make_zip_tensor · 把同形张量组成逐位置的元组",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_zip_tensor": "把同形张量组成逐位置的元组"
  },
  "knowledge_points": [
    "整数数据和浮点缩放因子仍各自存储. 通过 zip 视图依次读取同一坐标的两路值."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.make_tuple"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/tensor_zip.hpp>

int main() {
    int values[] = {4, 7, 9};
    float factors[] = {0.5f, 1.f, 2.f};
    auto a = cute::make_tensor(values + 0, cute::_3{});
    auto b = cute::make_tensor(factors + 0, cute::_3{});
    auto zipped = cute::make_zip_tensor(a, b);

    auto [value, factor] = zipped(2);
    assert(value == 9 && factor == 2.f);
    auto [other_value, other_factor] = zipped(1);
    assert(other_value == 7 && other_factor == 1.f);
}
