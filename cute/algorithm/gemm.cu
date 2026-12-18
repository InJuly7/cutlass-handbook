/* demo-meta
{
  "id": "cute.algorithm.gemm",
  "learned": false,
  "title": "gemm · 沿共同轴累加",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "gemm": "对二维输入 A(M,K) 与 B(N,K) 沿 K 计算内积并加到 C(M,N)"
  },
  "knowledge_points": [
    "B 的每一行参与一次内积. C 初值为 1, 两个结果分别为 15 和 29, 可以看出原值参与了累加.",
    "四参数形式先用 K=1 演示独立的输出 D. 多次累加时把 D 同时作为输入和输出, 下一次才能接着旧结果加."
  ],
  "prerequisites": [
    "cute.algorithm.fill"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    {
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
    {
        auto a = make_tensor<float>(make_shape(_1{}, _1{}));
        auto b = make_tensor<float>(make_shape(_1{}, _1{}));
        auto c = make_tensor<float>(make_shape(_1{}, _1{}));
        auto d = make_tensor<float>(make_shape(_1{}, _1{}));
        fill(a, 2.f);
        fill(b, 3.f);
        fill(c, 5.f);
        gemm(d, a, b, c);
        assert(d(0, 0) == 11.f && c(0, 0) == 5.f);
        gemm(d, a, b, d);
        assert(d(0, 0) == 17.f && c(0, 0) == 5.f);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
