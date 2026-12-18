/* demo-meta
{
  "id": "cute.tensor.tensor_engine",
  "learned": false,
  "title": "Tensor::engine - 取回张量存储引擎",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Tensor::engine": "返回张量内部引擎的引用; 引擎负责持有或借用底层存储."
  },
  "knowledge_points": [
    "指针视图返回 ViewEngine<int*>&, 自有张量返回 ArrayEngine<int,4>&, 因此都能直接访问内部引擎."
  ],
  "prerequisites": [
    "cute.tensor.view_engine",
    "cute.tensor.array_engine"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

__global__ void probe() {
    int storage[4]{};
    auto view = make_tensor(storage + 0, make_shape(_4{}));
    auto owned = make_tensor<int>(make_shape(_4{}));
    static_assert(std::is_same_v<decltype(view.engine()), ViewEngine<int*>&>);
    static_assert(std::is_same_v<decltype(owned.engine()), ArrayEngine<int, 4>&>);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
