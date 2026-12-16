/* demo-meta
{
  "id": "cute.algorithm.axpby_if",
  "learned": false,
  "title": "axpby · 有条件地更新旧值",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "primitives": {
    "axpby": "传入第五个参数时只更新谓词为真的目标元素"
  },
  "knowledge_points": [
    "左右两项得到 2×5 - 1 = 9. 中间一项即使输入非零也保持原值 -1."
  ],
  "prerequisites": [
    "cute.algorithm.axpby",
    "cute.algorithm.copy_if"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto shape = make_shape(_3{});
    auto x = make_tensor<float>(shape);
    auto y = make_tensor<float>(shape);
    auto valid = make_tensor<bool>(shape);
    fill(x, 5.f);
    fill(y, -1.f);
    valid(0) = true;
    valid(1) = false;
    valid(2) = true;
    axpby(2.f, x, 1.f, y, valid);
    assert(y(0) == 9.f && y(1) == -1.f && y(2) == 9.f);
}
