/* demo-meta
{
  "id": "cute.layout.layout",
  "learned": false,
  "title": "cute::Layout - 显式指定布局类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::Layout": "用形状类型和步长类型描述从坐标到偏移的映射. 静态布局可以默认构造."
  },
  "knowledge_points": [
    "形状 (2,3) 配步长 (3,1), 类型与 make_layout 推导的结果一致."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.stride_type",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

__global__ void probe() {
    using L = cute::Layout<Shape<_2, _3>, Stride<_3, _1>>;
    auto inferred = make_layout(make_shape(_2{}, _3{}), make_stride(_3{}, _1{}));
    static_assert(std::is_same_v<L, decltype(inferred)>);
    static_assert(L{}(1, 2) == 5);
    int row = threadIdx.x % 2;
    assert(L{}(row, 2) == 3 * row + 2);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
