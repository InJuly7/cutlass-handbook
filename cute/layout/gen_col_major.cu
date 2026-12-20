/* demo-meta
{
  "id": "cute.layout.gen_col_major",
  "learned": true,
  "title": "GenColMajor - 列主序",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GenColMajor": "为形状生成首轴连续的紧凑步长"
  },
  "knowledge_points": [
    "3x4 的步长是 (1,3), 坐标 (1,2) 落在偏移 7."
  ],
  "prerequisites": [
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    // GenColMajor --> Stride(1, s0)
    // layout(x, y) = x + 3y
    constexpr auto layout = make_layout(make_shape(_3{}, _4{}), GenColMajor{});
    static_assert(stride<0>(layout) == 1);
    static_assert(stride<1>(layout) == 3);
    static_assert(layout(1, 2) == 7);
    int lane = threadIdx.x;
    auto matrix = make_layout(make_shape(4, 8), GenColMajor{});
    assert(matrix(lane % 4, lane / 4) == lane);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
