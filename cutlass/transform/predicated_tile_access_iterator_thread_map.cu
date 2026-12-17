/* demo-meta
{
  "id": "cutlass.transform.predicated_tile_access_iterator_thread_map",
  "learned": false,
  "title": "PredicatedTileAccessIterator::ThreadMap · 取回按向量访问的输入线程图",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileAccessIterator::ThreadMap": "取回按向量访问的输入线程图"
  },
  "knowledge_points": [
    "从输入迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。"
  ],
  "prerequisites": [
    "cutlass.transform.predicated_tile_access_iterator"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<32, 1>;
    using Map = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32>;
    using PredicatedTileAccessIterator =
        cutlass::transform::threadblock::PredicatedTileAccessIterator<
            Tile, int, cutlass::layout::PitchLinear, 1, Map, cutlass::AlignedArray<int, 1>>;
    static_assert(std::is_same_v<PredicatedTileAccessIterator::ThreadMap, Map>);
}
