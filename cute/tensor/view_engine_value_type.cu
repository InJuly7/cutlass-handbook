/* demo-meta
{
  "id": "cute.tensor.view_engine_value_type",
  "learned": false,
  "title": "ViewEngine::value_type - 借用引擎的元素类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ViewEngine::value_type": "从引擎的迭代器类型提取元素值类型."
  },
  "knowledge_points": [
    "借用 float 数组时, 引擎的 value_type 是 float, 即使引擎表达式本身是引用."
  ],
  "prerequisites": [
    "cute.tensor.tensor_engine"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

__global__ void probe() {
    float storage[2]{};
    auto view = make_tensor(storage + 0, make_shape(_2{}));
    auto& engine = view.engine();
    using ViewEngine = std::remove_reference_t<decltype(engine)>;
    using Element = ViewEngine::value_type;
    static_assert(std::is_same_v<Element, float>);
    view(0) = Element(2.5);
    assert(storage[0] == 2.5f);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
