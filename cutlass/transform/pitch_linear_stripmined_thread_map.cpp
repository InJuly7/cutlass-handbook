/* demo-meta
{
  "id": "cutlass.transform.pitch_linear_stripmined_thread_map",
  "learned": false,
  "title": "PitchLinearStripminedThreadMap · 按连续轴优先为一个 warp 分配向量访问",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PitchLinearStripminedThreadMap": "按连续轴优先为一个 warp 分配向量访问"
  },
  "knowledge_points": [
    "把 64×2 分给 32 个线程，每次访问 2 个值，核对起点以及每线程两次跨步轴访问。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_shape"
  ]
}
*/
#include <cassert>
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<64, 2>;
    using Map = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32, 2>;
    static_assert(Map::Iterations::kContiguous == 1 && Map::Iterations::kStrided == 2);
    static_assert(Map::Delta::kStrided == 1);
    for (int lane = 0; lane < 32; ++lane) {
        auto origin = Map::initial_offset(lane);
        assert(origin.contiguous() == 2 * lane && origin.strided() == 0);
    }
}
