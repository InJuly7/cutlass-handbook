/* demo-meta
{
  "id": "cutlass.transform.pitch_linear_warp_raked_thread_map",
  "learned": false,
  "title": "PitchLinearWarpRakedThreadMap · 用二维 lane 网格分配向量访问",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PitchLinearWarpRakedThreadMap": "用二维 lane 网格分配向量访问"
  },
  "knowledge_points": [
    "一个 warp 以 8×4 排列领取 8 元素向量。逐一核对 32 个线程的起始坐标和下一行组的步幅。",
    "用两列、四行的访问网格验证 Iterations::kCount。主循环按每线程的 8 次向量访问分配拷贝。"
  ],
  "prerequisites": [
    "cutlass.layout.pitch_linear_shape"
  ]
}
*/
#include <cassert>
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<64, 8>;
    using Lanes = cutlass::layout::PitchLinearShape<8, 4>;
    using Map = cutlass::transform::PitchLinearWarpRakedThreadMap<Tile, 32, Lanes, 8>;
    static_assert(Map::Iterations::kContiguous == 1 && Map::Iterations::kStrided == 2);
    static_assert(Map::Delta::kStrided == 4);
    for (int lane = 0; lane < 32; ++lane) {
        auto offset = Map::initial_offset(lane);
        assert(offset.contiguous() == (lane % 8) * 8 && offset.strided() == lane / 8);
    }

    using WideTile = cutlass::layout::PitchLinearShape<128, 32>;
    using WideLanes = cutlass::layout::PitchLinearShape<4, 8>;
    using WideMap = cutlass::transform::PitchLinearWarpRakedThreadMap<WideTile, 32, WideLanes, 16>;
    static_assert(WideMap::Iterations::kContiguous == 2);
    static_assert(WideMap::Iterations::kStrided == 4);
    static_assert(WideMap::Iterations::kCount == 8);
}
