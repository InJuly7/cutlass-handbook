/* demo-meta
{
  "id": "cute.gmma.major",
  "learned": false,
  "title": "GMMA::Major · 选择输入连续方向",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "GMMA::Major": "K 表示归约方向连续, MN 表示 A 沿 M 或 B 沿 N 连续."
  },
  "knowledge_points": [
    "两个枚举值对应不同的输入描述方式. 这里只比较方向标签."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

int main() {
    static_assert(GMMA::Major::K != GMMA::Major::MN);
}
