/* demo-meta
{
  "id": "cute.layout.gen_row_major",
  "learned": true,
  "title": "GenRowMajor - 行主序",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GenRowMajor": "为形状生成末轴连续的紧凑步长"
  },
  "knowledge_points": [
    "3x4 的步长是 (4,1), 坐标 (1,2) 落在偏移 6."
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
    // GenRowMajor --> Stride(s1, 1)
    // layout(x, y) = 4x + y
    constexpr auto layout = make_layout(make_shape(_3{}, _4{}), GenRowMajor{});
    static_assert(stride<0>(layout) == 4);
    static_assert(stride<1>(layout) == 1);
    static_assert(layout(1, 2) == 6);
    int lane = threadIdx.x;
    // matrix(x, y) = 8x + y
    auto matrix = make_layout(make_shape(4, 8), GenRowMajor{});
    assert(matrix(lane / 8, lane % 8) == lane);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
