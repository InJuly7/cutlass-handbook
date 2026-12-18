/* demo-meta
{
  "id": "cute.tensor.array_engine",
  "learned": false,
  "title": "ArrayEngine - 查看张量的自有元素存储",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ArrayEngine": "为固定数量的元素提供自有存储; 将其与布局组合成 Tensor."
  },
  "knowledge_points": [
    "两个张量分别复制 ArrayEngine 的存储, 修改其中一个张量不会修改另一个."
  ],
  "prerequisites": [
    "cute.tensor.tensor",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    ArrayEngine<int, 4> storage{};
    auto map = make_layout(make_shape(_2{}, _2{}));
    Tensor own(storage, map);
    own(1, 1) = 9;
    Tensor second(storage, map);
    assert(own(1, 1) == 9 && second(1, 1) == 0);
}


int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
