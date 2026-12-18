/* demo-meta
{
  "id": "cute.tensor.value_type",
  "learned": false,
  "title": "value_type - 从张量类型取得元素类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "value_type": "张量的嵌套类型, 用于在泛型代码中声明一个元素值."
  },
  "knowledge_points": [
    "指向 float 数组的视图以 float 作为元素值类型."
  ],
  "prerequisites": [
    "cute.tensor.tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

__global__ void probe() {
    float values[2]{};
    Tensor x = make_tensor(values + 0, make_shape(_2{}));
    using Element = decltype(x)::value_type;
    static_assert(std::is_same_v<Element, float>);
    x(0) = Element(1.5);
    assert(values[0] == 1.5f);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
