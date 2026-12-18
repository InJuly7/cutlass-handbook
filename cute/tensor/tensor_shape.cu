/* demo-meta
{
  "id": "cute.tensor.tensor_shape",
  "learned": false,
  "title": "Tensor::shape - 返回视图的各轴形状",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor::shape": "返回视图的各轴形状."
  },
  "knowledge_points": [
    "同一个带 padding 的视图, 成员返回逻辑形状."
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
    static_assert(std::is_member_function_pointer_v<decltype(&Tensor::shape)>);
    auto result = view.shape();
    assert(get<0>(result) == 2 && get<1>(result) == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
