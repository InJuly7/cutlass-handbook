/* demo-meta
{
  "id": "cute.tensor.make_tensor_alias",
  "learned": false,
  "title": "make_tensor · 两个视图如何共享一次写入",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "primitives": {
    "make_tensor": "同一指针配不同布局可得到指向相同元素的多个视图"
  },
  "knowledge_points": [
    "2×3 的行主序视图和 3×2 的列主序视图满足 a(i,j) 与 b(j,i) 引用同一元素."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    int data[] = {0, 1, 2, 3, 4, 5};
    auto row = make_layout(make_shape(_2{}, _3{}), GenRowMajor{});
    auto col = make_layout(make_shape(_3{}, _2{}), GenColMajor{});
    auto a = make_tensor(data + 0, row);
    auto b = make_tensor(data + 0, col);
    assert(row(1, 2) == 5 && col(2, 1) == 5);
    b(2, 1) = 42;
    assert(a(1, 2) == 42);
}
