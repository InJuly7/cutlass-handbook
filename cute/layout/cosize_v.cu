/* demo-meta
{
  "id": "cute.layout.cosize_v",
  "learned": false,
  "title": "cosize_v - 按类型确定存储跨度",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cosize_v": "在编译期读取静态布局的偏移跨度, 可直接用作数组长度."
  },
  "knowledge_points": [
    "2x3 的两行起点相隔 4, 最后一个元素偏移为 6, 总跨度为 7.",
    "各线程分配 7 个元素的私有数组, 可直接写入布局最后一个偏移 6."
  ],
  "prerequisites": [
    "cute.layout.layout",
    "cute.layout.cosize"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    using L = cute::Layout<Shape<_2, _3>, Stride<_4, _1>>;
    int storage[cosize_v<L>]{};
    static_assert(cosize_v<L> == cosize(L{}));
    static_assert(sizeof(storage) == 7 * sizeof(int));
    storage[L{}(1, 2)] = int(threadIdx.x);
    assert(storage[6] == int(threadIdx.x));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
