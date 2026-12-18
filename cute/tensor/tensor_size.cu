/* demo-meta
{
  "id": "cute.tensor.tensor_size",
  "learned": false,
  "title": "Tensor::size - 返回视图的逻辑元素数量",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor::size": "返回视图的逻辑元素数量."
  },
  "knowledge_points": [
    "2x3 张量的逻辑元素数是 6, 与行末 padding 无关."
  ],
  "prerequisites": [
    "cute.tensor.tensor_layout",
    "cute.layout.get",
    "cute.layout.make_stride",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

__global__ void probe() {
    using namespace cute;
    int values[8]{};
    auto view = make_tensor(values + 0, make_layout(make_shape(_2{}, _3{}), make_stride(_4{}, _1{})));
    using Tensor = decltype(view);
    static_assert(std::is_member_function_pointer_v<decltype(&Tensor::size)>);
    auto result = view.size();
    assert(result == 6);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
