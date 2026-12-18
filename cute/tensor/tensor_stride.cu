/* demo-meta
{
  "id": "cute.tensor.tensor_stride",
  "learned": false,
  "title": "Tensor::stride - 返回视图的各轴步长",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor::stride": "返回视图的各轴步长."
  },
  "knowledge_points": [
    "行步长为 4, 列步长为 1, 对应带 padding 的二维张量."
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
    static_assert(std::is_member_function_pointer_v<decltype(&Tensor::stride)>);
    auto result = view.stride();
    assert(get<0>(result) == 4 && get<1>(result) == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
