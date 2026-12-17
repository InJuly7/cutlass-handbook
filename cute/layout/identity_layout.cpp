/* demo-meta
{
  "id": "cute.layout.identity_layout",
  "learned": false,
  "title": "make_identity_layout · 保留多维坐标本身",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_identity_layout": "用基向量创建坐标到坐标的映射. 每个轴的输出保留其原来的坐标."
  },
  "knowledge_points": [
    "二维布局返回 (M,N) 坐标, 用同一输入对照紧凑布局给出的线性编号."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

using namespace cute;
int main() {
    auto dims = make_shape(_3{}, _4{});
    auto coordinates = make_identity_layout(dims);
    auto storage = make_layout(dims);
    for (int m = 0; m < 3; ++m)
        for (int n = 0; n < 4; ++n) {
            auto coord = coordinates(m,n);
            assert(get<0>(coord) == m && get<1>(coord) == n);
            assert(storage(m,n) == m + 3*n);
        }
}
