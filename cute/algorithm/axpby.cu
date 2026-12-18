/* demo-meta
{
  "id": "cute.algorithm.axpby",
  "learned": false,
  "title": "axpby - 缩放相加与条件写回",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "axpby": "对每个位置计算 alpha * x + beta * y, 结果写回 y"
  },
  "knowledge_points": [
    "beta 为 -1 时得到 2x3 - 5 = 1. beta 为 0 时直接覆盖旧值.",
    "第五个参数是谓词. 中间一项为假, 目标保持 -1."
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
        auto x = make_tensor<float>(make_shape(_2{}));
        auto y = make_tensor<float>(make_shape(_2{}));
        fill(x, 3.f);
        fill(y, 5.f);
        axpby(2.f, x, -1.f, y);
        assert(y(0) == 1.f && x(0) == 3.f);
        axpby(2.f, x, 0.f, y);
        assert(y(1) == 6.f);
    }
    {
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
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
