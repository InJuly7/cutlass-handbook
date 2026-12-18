/* demo-meta
{
  "id": "cute.layout.zipped_product",
  "learned": false,
  "title": "zipped_product - 将逐模式乘积的块坐标归组",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "zipped_product": "对每个模式做逻辑乘积, 再把块内模式归为一组, 把块间模式归为另一组."
  },
  "knowledge_points": [
    "2x2 的块与两个 2 长度的分块布局构成 4x4 元素; 坐标按块内与块间两组输入.",
    "按模式 tiler 可将两个块内坐标放入第一组, 两块间坐标放入第二组. 对块内 (1,3) 和块间 (2,1), 偏移为 5+3+20+30=58."
  ],
  "prerequisites": [
    "cute.layout.logical_product",
    "cute.layout.rank",
    "cute.layout.make_tuple",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto block = make_layout(make_shape(_2{}, _2{}));
    auto tiles = make_layout(make_shape(_2{}, _2{}));
    auto result = zipped_product(block, tiles);
    static_assert(rank(result) == 2);
    assert(result(make_tuple(1, 1), make_tuple(1, 1)) == 15);

    {
        auto base = make_layout(make_shape(_2{}, _5{}), make_stride(_5{}, _1{}));
        auto per_mode = make_tuple(make_layout(_3{}, _5{}), make_layout(_4{}, _6{}));
        auto result = zipped_product(base, per_mode);
        assert(result(make_tuple(1,3), make_tuple(2,1)) == 58);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
