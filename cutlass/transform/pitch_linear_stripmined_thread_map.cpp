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
    "把 64×2 分给 32 个线程，每次访问 2 个值，核对起点以及每线程两次跨步轴访问。",
    "连续轴向量数超过一个 warp 时，每线程按两列向量、三行遍历 128×3 tile。Iterations::kCount 给出 6 次向量访问，逐一核对覆盖。"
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

    using WideTile = cutlass::layout::PitchLinearShape<128, 3>;
    using WideMap = cutlass::transform::PitchLinearStripminedThreadMap<WideTile, 32, 2>;
    using Iterations = WideMap::Iterations;
    static_assert(Iterations::kContiguous == 2 && Iterations::kStrided == 3);
    static_assert(Iterations::kCount == 6);

    int visits[3][64] = {};
    for (int lane = 0; lane < 32; ++lane) {
        auto origin = WideMap::initial_offset(lane);
        for (int s = 0; s < Iterations::kStrided; ++s) {
            for (int c = 0; c < Iterations::kContiguous; ++c) {
                int row = origin.strided() + s * WideMap::Delta::kStrided;
                int column = origin.contiguous() + c * WideMap::Delta::kContiguous;
                assert(row >= 0 && row < 3 && column >= 0 && column < 128 && column % 2 == 0);
                ++visits[row][column / 2];
            }
        }
    }
    for (auto const& row : visits) {
        for (int count : row) assert(count == 1);
    }

}
