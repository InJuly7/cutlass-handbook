/* demo-meta
{
  "id": "cute.layout.take",
  "learned": false,
  "title": "take - 截取连续的轴",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "take": "保留下标属于半开区间 [B,E) 的项, 不包含 E."
  },
  "knowledge_points": [
    "对 (M,N,K) 取 [0,2) 得到 (M,N), 取 [1,3) 得到 (N,K)."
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
    constexpr auto dims = make_shape(16, 8, 32);
    static_assert(take<0, 2>(dims) == make_shape(16, 8));
    static_assert(take<1, 3>(dims) == make_shape(8, 32));
    auto runtime = make_shape(16, 8, int(blockDim.x));
    assert((take<1, 3>(runtime) == make_shape(8, 32)));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
