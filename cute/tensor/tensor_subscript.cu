/* demo-meta
{
  "id": "cute.tensor.tensor_subscript",
  "learned": false,
  "title": "Tensor::operator[] - 用中括号访问元素",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor::operator[]": "按布局把坐标转换成元素地址, 并返回该元素的引用."
  },
  "knowledge_points": [
    "行主序二维张量用线性逻辑编号 3 访问坐标 (1,1), 修改结果反映在底层数组."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int storage[] = {0, 1, 2, 3, 4, 5};
    auto view = make_tensor(storage + 0, make_shape(_2{}, _3{}), make_stride(_3{}, _1{}));
    assert(view[3] == 4);
    view[3] = 19;
    assert(storage[4] == 19 && view(1, 1) == 19);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
