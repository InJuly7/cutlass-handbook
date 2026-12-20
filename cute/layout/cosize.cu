/* demo-meta
{
  "id": "cute.layout.cosize",
  "learned": true,
  "title": "cosize - 偏移覆盖多少格",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cosize": "度量布局覆盖的偏移跨度, 包含中间空位. 对这里的非空, 非负步长布局, 它等于最大元素偏移加 1"
  },
  "knowledge_points": [
    "同为 3x4, 行步长 4 时连续占 12 格. 行步长 5 时跳过偏移 4 和 9, 最后偏移 13, 共需 14 格.",
    "行步长 0 时三行共用 4 格. cosize 可以小于, 等于或大于 size."
  ],
  "prerequisites": [
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto shape = make_shape(_3{}, _4{});
    // packed (3, 4):(4, 1), packed(x, y) = 4x + y
    constexpr auto packed = make_layout(shape, make_stride(_4{}, _1{}));
    // padded (3, 4):(5, 1), padded(x, y) = 5x + y
    constexpr auto padded = make_layout(shape, make_stride(_5{}, _1{}));
    // shared (3, 4):(0, 1), shared(x, y) = y
    constexpr auto shared = make_layout(shape, make_stride(_0{}, _1{}));
    // max_offset + 1 = packed(2, 3) + 1 = 12
    static_assert(size(packed) == 12 && cosize(packed) == 12);
    // max_offset + 1 = padded(2, 3) + 1 = 14
    static_assert(size(padded) == 12 && cosize(padded) == 14);
    // max_offset + 1 = shared(2, 3) + 1 = 4
    static_assert(size(shared) == 12 && cosize(shared) == 4);
    static_assert(padded(2, 3) + 1 == cosize(padded));
    static_assert(shared(0, 3) == shared(2, 3));
    // dynamic (2, 32):(33, 1), dynamic(x, y) = 33x + y
    auto dynamic = make_layout(make_shape(2, int(blockDim.x)), make_stride(33, 1));
    // max_offset + 1 = dynamic(1, 31) + 1 = 65
    assert(size(dynamic) == 64 && cosize(dynamic) == 65);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
