/* demo-meta
{
  "id": "cutlass.epilogue.tuple",
  "learned": false,
  "title": "cute::tuple · 组合不同类型的参数",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::tuple": "按位置存放异构数据, 可以用 get 访问某一项."
  },
  "knowledge_points": [
    "元组中的两项分别是整数和浮点数."
  ],
  "prerequisites": [
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    cute::tuple<int, float> args{3, 0.5f};
    assert(get<0>(args) == 3 && get<1>(args) == 0.5f);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
