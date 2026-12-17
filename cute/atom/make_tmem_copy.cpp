/* demo-meta
{
  "id": "cute.atom.make_tmem_copy",
  "learned": false,
  "title": "make_tmem_copy · 将 TMEM view 分解为复制计划",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tmem_copy": "根据访问 atom 和 TMEM 布局生成 TiledCopy, 为每个线程给出 TMEM 源及寄存器目标的分片."
  },
  "knowledge_points": [
    "检查 128×4 累加器的 4 个 warp. 同一 warp 共享源地址组, 各 lane 对应不同的目标行. 主机只演算映射."
  ],
  "prerequisites": [
    "cute.atom.sm100_tmem_load_32dp32b1x",
    "cute.tensor.make_tmem_ptr",
    "cute.atom.copy_atom",
    "cute.atom.tile_size",
    "cute.atom.partition_s",
    "cute.atom.partition_d",
    "cute.tensor.make_identity_tensor",
    "cute.atom.get_slice"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm100.hpp>

using namespace cute;

int main() {
    constexpr int data_path_stride = 1 << 16;
    auto dims = make_shape(_128{}, _4{});
    auto layout = make_layout(dims, make_stride(Int<data_path_stride>{}, _1{}));
    auto accum = make_tensor(make_tmem_ptr<float>(), layout);
    auto coords = make_identity_tensor(dims);
    auto op = SM100_TMEM_LOAD_32dp32b1x{};
    auto plan = make_tmem_copy(op, accum);
    auto from_atom = make_tmem_copy(Copy_Atom<decltype(op), float>{}, accum);
    static_assert(size(plan) == 128 && tile_size<0>(plan) == 128 && tile_size<1>(plan) == 1);
    static_assert(std::is_same_v<decltype(plan), decltype(from_atom)>);
    for (int lane = 0; lane < size(plan); ++lane) {
        auto slice = plan.get_slice(lane);
        auto src = slice.partition_S(accum);
        auto dst = slice.partition_D(coords);
        assert(raw_pointer_cast(src.data()) == uint32_t((lane / 32) * 32 * data_path_stride));
        for (int col = 0; col < 4; ++col) {
            auto coord = dst(col);
            assert(get<0>(coord) == lane && get<1>(coord) == col);
        }
    }
}
