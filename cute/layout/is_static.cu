/* demo-meta
{
  "id": "cute.layout.is_static",
  "learned": false,
  "title": "is_static - 检查长度是否编码在类型中",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "is_static": "判断类型是否为静态描述, 常用于要求编译期已知的布局."
  },
  "knowledge_points": [
    "两个形状数值相同. 用 int 表示行数后, 即使值是常量 3, 类型也不再是静态形状."
  ],
  "prerequisites": [
    "cute.layout.make_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto fixed = make_shape(_3{}, _4{});
    auto dynamic = make_shape(3, _4{});
    static_assert(is_static<decltype(fixed)>::value);
    static_assert(!is_static<decltype(dynamic)>::value);
    assert(fixed == dynamic);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
