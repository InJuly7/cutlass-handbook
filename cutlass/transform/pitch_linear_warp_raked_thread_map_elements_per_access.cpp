/* demo-meta
{
  "id": "cutlass.transform.pitch_linear_warp_raked_thread_map_elements_per_access",
  "learned": false,
  "title": "PitchLinearWarpRakedThreadMap::kElementsPerAccess · 读取每次向量访问的元素数",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "PitchLinearWarpRakedThreadMap::kElementsPerAccess": "读取一次向量访问覆盖的元素数"
  },
  "knowledge_points": [
    "FP16 线程图每次访问 8 个元素，UINT8 线程图每次访问 16 个元素，两种访问各占 16 字节。"
  ],
  "prerequisites": [
    "cutlass.transform.pitch_linear_warp_raked_thread_map",
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cstdint>
#include <cutlass/half.h>
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<128, 32>;
    using Lanes = cutlass::layout::PitchLinearShape<8, 4>;
    using AMap = cutlass::transform::PitchLinearWarpRakedThreadMap<Tile, 32, Lanes, 8>;
    using PitchLinearWarpRakedThreadMap = cutlass::transform::PitchLinearWarpRakedThreadMap<Tile, 32, Lanes, 16>;

    static_assert(AMap::kElementsPerAccess == 8);
    static_assert(PitchLinearWarpRakedThreadMap::kElementsPerAccess == 16);
    static_assert(AMap::kElementsPerAccess * sizeof(cutlass::half_t) == 16);
    static_assert(PitchLinearWarpRakedThreadMap::kElementsPerAccess * sizeof(std::uint8_t) == 16);
}
