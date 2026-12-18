/* demo-meta
{
  "id": "cute.tensor.compose",
  "learned": false,
  "title": "Layout::compose - 为布局应用新的索引映射",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Layout::compose": "在现有布局上组合新的索引映射, 可以逐模式传入布局和通配符."
  },
  "knowledge_points": [
    "内布局先把 3 映射为 6, 外布局再映射为 12.",
    "逐模式组合时第 0 轴隔项取值, 第 1 轴原样保留."
  ],
  "prerequisites": [
    "cute.layout.composition",
    "cute.tensor.underscore"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto outer = make_layout(_8{}, _2{});
    auto inner = make_layout(_4{}, _2{});
    auto result = outer.compose(inner);
    assert(result(3) == outer(inner(3)) && result(3) == 12);
    auto matrix = make_layout(make_shape(_8{}, _2{}));
    auto each = matrix.compose(make_layout(_4{}, _2{}), _);
    assert(each(3, 1) == matrix(6, 1));
}


int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
