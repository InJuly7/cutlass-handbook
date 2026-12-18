/* demo-meta
{
  "id": "cute.tensor.tensor",
  "learned": false,
  "title": "Tensor - 由构造结果推导张量类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor": "将存储引擎与布局组合为张量类型. 用已有视图初始化时可推导模板参数."
  },
  "knowledge_points": [
    "用 Tensor 接收 make_tensor 的结果. 拷贝这种指针视图仍指向同一数组."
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
    int values[] = {1, 2, 3};
    Tensor first = make_tensor(values + 0, make_shape(_3{}));
    Tensor second = first;
    second(1) = 9;
    assert(first(1) == 9 && values[1] == 9);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
