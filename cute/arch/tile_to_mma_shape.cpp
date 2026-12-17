/* demo-meta
{
  "id": "cute.arch.tile_to_mma_shape",
  "learned": false,
  "title": "tile_to_mma_shape · 由 UMMA 分片形状构造共享内存布局",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "tile_to_mma_shape": "以 MMA 内部的两维坐标和外部重复数为输入, 展开原子布局后恢复同一层次."
  },
  "knowledge_points": [
    "用两个 M 重复块和两个 K 重复块构造布局, 逐坐标核对分块视图的物理偏移."
  ],
  "prerequisites": [
    "cute.arch.layout_k_sw128",
    "cute.arch.tile_to_shape",
    "cute.layout.size",
    "cute.layout.shape_of",
    "cute.layout.get",
    "cute.tensor.local_tile"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm100.hpp>

int main() {
    using namespace cute;
    using Atom = UMMA::Layout_K_SW128_Atom<cutlass::half_t>;
    auto mma = make_shape(make_shape(_8{}, _16{}), _2{}, _4{});
    auto layout = UMMA::tile_to_mma_shape(Atom{}, mma);
    auto flat = tile_to_shape(Atom{}, make_shape(_16{}, _64{}));
    static_assert(shape(layout) == mma);
    static_assert(size(layout) == size(flat));
    for (int mb = 0; mb < 2; ++mb)
        for (int kb = 0; kb < 4; ++kb)
            for (int m = 0; m < 8; ++m)
                for (int k = 0; k < 16; ++k)
                    assert(layout(make_coord(m,k),mb,kb) == flat(8*mb+m,16*kb+k));
}
