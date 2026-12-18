/* demo-meta
{
  "id": "cute.tensor.array_aligned",
  "learned": false,
  "title": "array_aligned - 按布局和字节对齐分配存储",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "array_aligned": "模板参数依次给出元素类型, 元素个数与字节对齐."
  },
  "knowledge_points": [
    "7 个 float 需要 28 字节有效容量. 对齐到 16 字节后对象大小为 32 字节."
  ],
  "prerequisites": [
    "cute.layout.cosize_v",
    "cute.tensor.data"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/container/array_aligned.hpp>

using namespace cute;

__global__ void probe() {
    using L = cute::Layout<Shape<_2, _3>, Stride<_4, _1>>;
    using Storage = array_aligned<float, cosize_v<L>, 16>;
    static_assert(alignof(Storage) == 16 && sizeof(Storage) == 32);
    Storage buffer{};
    auto x = make_tensor(buffer.data(), L{});
    x(1, 2) = 5;
    assert(buffer.data()[6] == 5);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
