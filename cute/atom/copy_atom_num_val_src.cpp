/* demo-meta
{
  "id": "cute.atom.copy_atom_num_val_src",
  "learned": false,
  "title": "Copy_Atom::NumValSrc · 读取单次复制的源向量宽度",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "Copy_Atom::NumValSrc": "以源元素数表示每个原子线程的操作宽度"
  },
  "knowledge_points": [
    "16 字节操作以 half_t 为复制元素时读取 8 个值。",
    "TiledCopy 继承原子的宽度。32 个线程的分工在此仍保留每个原子线程 8 个源值。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy"
  ]
}
*/
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Copy_Atom = cute::Copy_Atom<UniversalCopy<cute::uint128_t>, cutlass::half_t>;
    static_assert(Copy_Atom::NumValSrc == 8);
    auto threads = make_layout(make_shape(_8{}, _4{}));
    auto values = make_layout(make_shape(_1{}, _8{}));
    auto copy = make_tiled_copy(Copy_Atom{}, threads, values);
    static_assert(size(copy) == 32 && decltype(copy)::NumValSrc == 8);
}
