/* demo-meta
{
  "id": "cute.tensor.unzip_tensor",
  "learned": false,
  "title": "unzip_tensor · 把 zip 张量还原为分量视图",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "unzip_tensor": "把 zip 张量还原为分量视图"
  },
  "knowledge_points": [
    "解包两个分量并确认仍分别引用原始的元素和因子."
  ],
  "prerequisites": [
    "cute.tensor.make_zip_tensor"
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

    auto [values_view, factors_view] = cute::unzip_tensor(zipped);
    values_view(1) = 21;
    factors_view(1) = 3.f;
    assert(values[1] == 21 && factors[1] == 3.f);
}
