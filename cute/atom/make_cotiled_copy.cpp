/* demo-meta
{
  "id": "cute.atom.make_cotiled_copy",
  "learned": false,
  "title": "make_cotiled_copy · 从内存偏移反推复制原子的线程位置",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_cotiled_copy": "从内存偏移反推复制原子的线程位置"
  },
  "knowledge_points": [
    "把每 lane 的线程偏移附着到 8×4 行连续的布局. 检查 32 个单元素分片合起来覆盖整个 tile."
  ],
  "prerequisites": [
    "cute.atom.copy_atom",
    "cute.atom.universal_copy",
    "cute.atom.partition_s",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Atom = Copy_Atom<UniversalCopy<int>, int>;
    int buffer[32];
    for (int i = 0; i < 32; ++i) buffer[i] = i + 17;
    auto data_layout = make_layout(make_shape(_8{}, _4{}), make_stride(_4{}, _1{}));
    auto order = make_layout(make_shape(_32{}, _1{}), make_stride(_1{}, _0{}));
    auto tiled = make_cotiled_copy(Atom{}, order, data_layout);
    auto tensor = make_tensor(buffer + 0, data_layout);
    for (int lane = 0; lane < 32; ++lane) {
        auto lane_values = tiled.get_slice(lane).partition_S(tensor);
        assert(size(lane_values) == 1 && lane_values(0) == lane + 17);
    }
}
