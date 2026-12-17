/* demo-meta
{
  "id": "cutlass.transform.predicated_tile_access_iterator_desc",
  "learned": false,
  "title": "PredicatedTileAccessIteratorDesc · 保存访问迭代器计算指针增量所需的形状",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileAccessIteratorDesc": "保存访问迭代器计算指针增量所需的形状"
  },
  "knowledge_points": [
    "显式给出元素位宽、推进轴、线程块范围、每线程迭代次数和访问间距，并核对三个坐标字段。"
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator_params.h>

int main() {
    using Descriptor = cutlass::transform::threadblock::PredicatedTileAccessIteratorDesc;
    Descriptor descriptor(32, 1, {32, 4}, {1, 2}, {32, 2});
    assert(descriptor.element_size_bits == 32 && descriptor.advance_rank == 1);
    assert(descriptor.threadblock_shape.contiguous() == 32);
    assert(descriptor.threadblock_shape.strided() == 4);
    assert(descriptor.threadmap_iterations.strided() == 2 && descriptor.threadmap_delta.strided() == 2);
}
