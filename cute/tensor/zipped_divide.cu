/* demo-meta
{
  "id": "cute.tensor.zipped_divide",
  "learned": false,
  "title": "zipped_divide - 把块内坐标与块编号分成两个模式",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "zipped_divide": "将多个轴的块内坐标归到同一模式, 将块间编号归到第二个模式."
  },
  "knowledge_points": [
    "将 4x6 视图按 2x3 切成四块. 用两个坐标元组逐项核对原始偏移.",
    "Tensor 重载返回借用同一存储的分块视图, 修改第 (1,0) 块内 (1,2) 会写回源坐标 (3,2)."
  ],
  "prerequisites": [
    "cute.layout.logical_divide",
    "cute.tensor.local_tile",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;
__global__ void probe() {
    auto layout = make_layout(make_shape(_4{}, _6{}));
    auto divided = zipped_divide(layout, make_shape(_2{}, _3{}));
    static_assert(rank(divided) == 2 && size<0>(divided) == 6 && size<1>(divided) == 4);
    for (int bm = 0; bm < 2; ++bm)
        for (int bn = 0; bn < 2; ++bn)
            for (int m = 0; m < 2; ++m)
                for (int n = 0; n < 3; ++n)
                    assert(divided(make_coord(m,n),make_coord(bm,bn)) == layout(2*bm+m,3*bn+n));

    {
        int storage[24]{};
        auto view = make_tensor(storage+0, make_shape(_4{}, _6{}));
        auto tiles = zipped_divide(view, make_shape(_2{}, _3{}));
        tiles(make_coord(1,2), make_coord(1,0)) = 19;
        assert(view(3,2) == 19 && storage[11] == 19);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
