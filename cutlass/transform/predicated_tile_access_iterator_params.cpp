/* demo-meta
{
  "id": "cutlass.transform.predicated_tile_access_iterator_params",
  "learned": false,
  "title": "PredicatedTileAccessIteratorParams · 预计算移到下一次访问及下一 tile 的字节增量",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileAccessIteratorParams": "预计算移到下一次访问及下一 tile 的字节增量"
  },
  "knowledge_points": [
    "以 32 位元素和 40 元素 pitch 比较沿两个轴推进时的字节数，包括从最后一次访问跳到下一 tile。"
  ],
  "prerequisites": [
    "cutlass.transform.predicated_tile_access_iterator_desc"
  ]
}
*/
#include <cassert>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator_params.h>

int main() {
    using Descriptor = cutlass::transform::threadblock::PredicatedTileAccessIteratorDesc;
    using Parameters = cutlass::transform::threadblock::PredicatedTileAccessIteratorParams;
    Descriptor descriptor(32, 1, {32, 4}, {1, 2}, {32, 2});
    Parameters strided(40, descriptor);
    assert(strided.stride_ == 40 && strided.inc_strided_ == 320);
    assert(strided.inc_advance_ == 640 && strided.inc_next_ == 320);
    descriptor.advance_rank = 0;
    Parameters contiguous(40, descriptor);
    assert(contiguous.inc_advance_ == 128 && contiguous.inc_next_ == -192);
}
