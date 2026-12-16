/* demo-meta
{
  "id": "cute.algorithm.gemm",
  "learned": false,
  "title": "gemm · 沿共同轴累加",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "gemm": "对二维输入 A(M,K) 与 B(N,K) 沿 K 计算内积并加到 C(M,N)"
  },
  "knowledge_points": [
    "B 的每一行参与一次内积. C 初值为 1, 两个结果分别为 15 和 29, 可以看出原值参与了累加."
  ],
  "prerequisites": [
    "cute.algorithm.fill"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto a = make_tensor<float>(make_shape(_1{}, _2{}));
    auto b = make_tensor<float>(make_shape(_2{}, _2{}));
    auto c = make_tensor<float>(make_shape(_1{}, _2{}));
    a(0,0) = 2;
    a(0,1) = 3;
    b(0,0) = 1;
    b(0,1) = 4;
    b(1,0) = 5;
    b(1,1) = 6;
    fill(c, 1.f);
    gemm(a, b, c);
    assert(c(0,0) == 1 + 2*1 + 3*4);
    assert(c(0,1) == 1 + 2*5 + 3*6);
}
