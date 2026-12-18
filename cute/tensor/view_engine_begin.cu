/* demo-meta
{
  "id": "cute.tensor.view_engine_begin",
  "learned": false,
  "title": "ViewEngine::begin - 读取借用存储迭代器",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ViewEngine::begin": "返回借用型引擎内部保存的迭代器引用."
  },
  "knowledge_points": [
    "通过 engine().begin() 取回原数组指针, 写入元素会修改张量视图."
  ],
  "prerequisites": [
    "cute.tensor.tensor_engine"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int storage[4]{};
    auto view = make_tensor(storage + 0, make_shape(_4{}));
    auto ptr = view.engine().begin();
    assert(ptr == storage);
    ptr[2] = 17;
    assert(view(2) == 17);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
