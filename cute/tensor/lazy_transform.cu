/* demo-meta
{
  "id": "cute.tensor.lazy_transform",
  "learned": false,
  "title": "lazy::transform · 按需生成坐标谓词",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "lazy::transform": "把函数应用到张量元素, 在访问结果时计算, 不预先分配结果张量."
  },
  "knowledge_points": [
    "改变原张量元素后, 谓词视图读到的新结果随之变化."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto numbers = make_tensor<int>(make_shape(_3{}));
    numbers(0) = 0;
    numbers(1) = 1;
    numbers(2) = 2;
    auto odd = lazy::transform(numbers, [](int x) { return x % 2 != 0; });
    static_assert(size(odd) == 3);
    assert(!odd(0) && odd(1) && !odd(2));
    numbers(0) = 3;
    assert(odd(0));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
