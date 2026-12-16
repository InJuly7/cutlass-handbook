/* demo-meta
{
  "id": "cute.algorithm.predicated_copy_2d",
  "learned": false,
  "title": "组合 · 用坐标谓词保护二维边缘块",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "线程块形状是 4×6, 逻辑矩阵是 3×5. 只有有效坐标写入, 其余位置保留哨兵值."
  ],
  "prerequisites": [
    "cute.algorithm.copy_if",
    "cute.tensor.elem_less",
    "cute.tensor.lazy_transform",
    "cute.tensor.make_identity_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto src = make_tensor<int>(make_shape(_4{}, _6{}));
    auto dst = make_tensor<int>(make_shape(_4{}, _6{}));
    for (int i = 0; i < size(src); ++i) src(i) = i + 1;
    fill(dst, -1);
    auto dims = make_shape(3, 5);
    auto ids = make_identity_tensor(make_shape(_4{}, _6{}));
    auto valid = lazy::transform(ids, [&](auto c) { return elem_less(c, dims); });
    copy_if(valid, src, dst);
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 6; ++col)
            assert(dst(row,col) == (row < 3 && col < 5 ? src(row,col) : -1));
}
