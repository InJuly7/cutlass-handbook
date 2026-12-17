/* demo-meta
{
  "id": "cutlass.transform.make_predicated_tile_access_iterator_desc",
  "learned": false,
  "title": "MakePredicatedTileAccessIteratorDesc · 从布局和线程映射生成访问迭代器描述符",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "MakePredicatedTileAccessIteratorDesc": "从布局和线程映射生成访问迭代器描述符"
  },
  "knowledge_points": [
    "用相同的 64×8 线程映射分别配置两个推进轴。描述符保留元素位宽、迭代次数和步距。"
  ],
  "prerequisites": [
    "cutlass.transform.predicated_tile_access_iterator_desc",
    "cutlass.layout.pitch_linear_layout",
    "cutlass.layout.pitch_linear_shape",
    "cutlass.transform.pitch_linear_warp_raked_thread_map"
  ]
}
*/
#include <cassert>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator_params.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<64, 8>;
    using Lanes = cutlass::layout::PitchLinearShape<8, 4>;
    using Layout = cutlass::layout::PitchLinear;
    using Mapping = cutlass::transform::PitchLinearWarpRakedThreadMap<Tile, 32, Lanes, 8>;
    using Strided = cutlass::transform::threadblock::MakePredicatedTileAccessIteratorDesc<Tile, int, Layout, 1, Mapping>;
    using Contiguous = cutlass::transform::threadblock::MakePredicatedTileAccessIteratorDesc<Tile, int, Layout, 0, Mapping>;
    auto s = Strided{}();
    auto c = Contiguous{}();
    assert(s.advance_rank == 1 && c.advance_rank == 0);
    assert(s.element_size_bits == 32 && s.threadblock_shape.contiguous() == 64);
    assert(s.threadmap_iterations.strided() == 2 && s.threadmap_delta.strided() == 4);
}
