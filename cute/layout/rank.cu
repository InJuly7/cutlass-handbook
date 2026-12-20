/* demo-meta
{
  "id": "cute.layout.rank",
  "learned": true,
  "title": "rank - 最外层有几个轴",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "rank": "返回最外层轴的数量"
  },
  "knowledge_points": [
    "嵌套的 (2,3) 在最外层只算一轴."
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
    // Layout Shape (2, 3, 4)
    static_assert(rank(make_shape(2, 3, 4)) == 3);
    // Layout Shape ((2, 3), 4)
    static_assert(rank(make_shape(make_shape(2, 3), 4)) == 2);
    int lanes = blockDim.x;
    assert(rank(make_shape(lanes, 2)) == 2);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
