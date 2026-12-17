/* demo-meta
{
  "id": "cutlass.transform.tile_access_iterator_access_type",
  "learned": false,
  "title": "PredicatedTileAccessIterator::AccessType · 读取一次向量访问的元素类型和对齐",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileAccessIterator::AccessType": "读取一次向量访问的元素类型和对齐"
  },
  "knowledge_points": [
    "模板传入两个 int 的对齐访问类型。验证它占 8 字节，并可从四元素线程向量中拆成两次访问。"
  ],
  "prerequisites": [
    "cutlass.transform.predicated_tile_access_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<128, 1>;
    using Layout = cutlass::layout::PitchLinear;
    using Mapping = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32, 4>;
    using Vector = cutlass::AlignedArray<int, 2>;
    using PredicatedTileAccessIterator = cutlass::transform::threadblock::PredicatedTileAccessIterator<
        Tile, int, Layout, 1, Mapping, Vector>;
    using Access = PredicatedTileAccessIterator::AccessType;
    static_assert(std::is_same_v<Access, Vector>);
    static_assert(Access::kElements == 2 && sizeof(Access) == 8 && alignof(Access) == 8);
    static_assert(PredicatedTileAccessIterator::kAccessesPerVector == 2);
}
