/* demo-meta
{
  "id": "cute.tensor.view_engine",
  "learned": false,
  "title": "ViewEngine - 保存借用型迭代器",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ViewEngine": "借用外部存储的引擎类型, 复制引擎只复制迭代器."
  },
  "knowledge_points": [
    "两个 Tensor 由同一 ViewEngine 构造, 修改其中一个会写回原始数组和另一个视图."
  ],
  "prerequisites": [
    "cute.tensor.tensor",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int values[4]{};
    ViewEngine<int*> storage{values};
    auto map = make_layout(make_shape(_2{}, _2{}));
    Tensor first(storage, map);
    Tensor second(storage, map);
    first(1, 1) = 19;
    assert(second(1, 1) == 19 && values[3] == 19);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
