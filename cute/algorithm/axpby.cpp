/* demo-meta
{
  "id": "cute.algorithm.axpby",
  "learned": false,
  "title": "axpby · 缩放后相加",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "primitives": {
    "axpby": "对每个位置计算 alpha × x + beta × y, 结果写回 y"
  },
  "knowledge_points": [
    "beta 为 -1 时得到 2×3 - 5 = 1. beta 为 0 时覆盖旧值, 得到 6."
  ],
  "prerequisites": [
    "cute.algorithm.clear"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto x = make_tensor<float>(make_shape(_2{}));
    auto y = make_tensor<float>(make_shape(_2{}));
    fill(x, 3.f);
    fill(y, 5.f);
    axpby(2.f, x, -1.f, y);
    assert(y(0) == 1.f && x(0) == 3.f);
    axpby(2.f, x, 0.f, y);
    assert(y(1) == 6.f);
}
