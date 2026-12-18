/* demo-meta
{
  "id": "cute.layout.depth",
  "learned": false,
  "title": "depth - 形状的嵌套层数",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "depth": "返回整数元组或布局的最大嵌套深度; 单个整数为 0."
  },
  "knowledge_points": [
    "整数, 平坦形状, 嵌套形状的深度依次为 0, 1, 2."
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    static_assert(depth(_4{}) == 0);
    auto flat = make_shape(2, 4);
    auto nested = make_shape(make_shape(2, 3), 4);
    static_assert(depth(flat) == 1 && depth(nested) == 2);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
