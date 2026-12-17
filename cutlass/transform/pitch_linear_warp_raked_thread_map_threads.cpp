/* demo-meta
{
  "id": "cutlass.transform.pitch_linear_warp_raked_thread_map_threads",
  "learned": false,
  "title": "PitchLinearWarpRakedThreadMap::kThreads · 读取 warp-raked 线程图的参与线程数",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PitchLinearWarpRakedThreadMap::kThreads": "读取 warp-raked 线程图的参与线程数"
  },
  "knowledge_points": [
    "对同一 tile 构造单 warp 和四 warp 的线程图，核对公开线程数分别是 32 和 128。"
  ],
  "prerequisites": [
    "cutlass.transform.pitch_linear_warp_raked_thread_map_elements_per_access"
  ]
}
*/
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<128, 32>;
    using Lanes = cutlass::layout::PitchLinearShape<8, 4>;
    using PitchLinearWarpRakedThreadMap = cutlass::transform::PitchLinearWarpRakedThreadMap<Tile, 32, Lanes, 8>;
    using FourWarps = cutlass::transform::PitchLinearWarpRakedThreadMap<Tile, 128, Lanes, 8>;
    static_assert(PitchLinearWarpRakedThreadMap::kThreads == 32);
    static_assert(FourWarps::kThreads == 128);
}
