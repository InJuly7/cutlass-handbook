/* demo-meta
{
  "id": "cute.tensor.tensor_layout",
  "learned": false,
  "title": "Tensor::layout - 取出张量的布局对象",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor::layout": "取出张量的布局对象"
  },
  "knowledge_points": [
    "从有填充的视图读取布局, 核对其坐标偏移和张量读取的元素."
  ],
  "prerequisites": [
    "cute.tensor.tensor",
    "cute.layout.make_layout",
    "cute.layout.make_stride",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
using namespace cute;
__global__ void probe() {
    int values[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    auto view = make_tensor(values + 0, make_layout(make_shape(_2{}, _3{}), make_stride(_4{}, _1{})));
    using Tensor = decltype(view);
    static_assert(std::is_member_function_pointer_v<decltype(&Tensor::layout)>);
    auto mapping = view.layout();
    assert(mapping(1, 2) == 6 && view(1, 2) == 6);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
