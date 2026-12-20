/* demo-meta
{
  "id": "cute.layout.logical_divide",
  "learned": false,
  "title": "logical_divide - 拆分布局的轴",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "logical_divide": "按块长拆分轴, 同时保留块内和块间的索引"
  },
  "knowledge_points": [
    "logical_divide 把长度 4 的首维拆成两个 2",
    "make_layout 分别组合行列, 注意原首维的低位给列"
  ],
  "prerequisites": [
    "cute.layout.size",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto acc = make_layout(make_shape(_4{}, _2{}, _3{}));
    auto parts = logical_divide(acc, make_shape(_2{}));
    auto rows = make_layout(get<0, 1>(parts), get<1>(parts));
    auto cols = make_layout(get<0, 0>(parts), get<2>(parts));
    auto view = make_layout(rows, cols);
    static_assert(size<0>(view) == 4 && size<1>(view) == 6);
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 6; ++c) {
            assert(view(r, c) == acc(2 * (r % 2) + c % 2, r / 2, c / 2));
        }
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
