/* demo-meta
{
  "id": "cute.tensor.domain_offset",
  "learned": false,
  "title": "domain_offset · 从共享缓冲区切到某条序列的起点",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "domain_offset": "从给定坐标移动张量视图的原点, 保留视图形状. 有效访问范围由调用者控制."
  },
  "knowledge_points": [
    "原点移动到 (2, 0) 后, 用 local_tile 只访问剩余的两行. 读写仍作用在原来的存储."
  ],
  "prerequisites": [
    "cute.tensor.local_tile",
    "cute.tensor.data"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int values[12];
    for (int i = 0; i < 12; ++i) values[i] = i;
    auto grid = make_layout(make_shape(_4{}, _3{}), make_stride(_3{}, _1{}));
    auto batch = make_tensor(values + 0, grid);
    auto sequence = domain_offset(make_coord(2, 0), batch);
    assert(sequence.data() == &values[6]);
    static_assert(size<0>(sequence) == 4 && size<1>(sequence) == 3);
    auto tail = local_tile(sequence, make_shape(_2{}, _3{}), make_coord(0, 0));
    for (int row = 0; row < 2; ++row)
        for (int col = 0; col < 3; ++col)
            assert(tail(row, col) == batch(row + 2, col));
    tail(1, 2) = 21;
    assert(batch(3, 2) == 21);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
