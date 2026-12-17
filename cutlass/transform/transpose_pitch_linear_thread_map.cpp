/* demo-meta
{
  "id": "cutlass.transform.transpose_pitch_linear_thread_map",
  "learned": false,
  "title": "TransposePitchLinearThreadMap · 重排交错布局的线程访问",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cpp",
  "lesson": "primitive",
  "primitives": {
    "TransposePitchLinearThreadMap": "交换既有线程映射的连续轴与跨步轴访问次数，并用新 lane 网格计算偏移"
  },
  "knowledge_points": [
    "转置前每线程访问两个连续向量。转换为共享内存线程映射后，每线程访问两个跨步向量。",
    "一个 warp 从 32×1 改成 8×4 的 lane 网格，核对每个 lane 的初始坐标与跨步方向增量。"
  ],
  "prerequisites": [
    "cutlass.transform.pitch_linear_warp_raked_thread_map"
  ]
}
*/
#include <cassert>
#include <cutlass/transform/pitch_linear_thread_map.h>

int main() {
    using Tile = cutlass::layout::PitchLinearShape<256, 1>;
    using SourceLanes = cutlass::layout::PitchLinearShape<32, 1>;
    using TargetLanes = cutlass::layout::PitchLinearShape<8, 4>;
    using Source = cutlass::transform::PitchLinearWarpRakedThreadMap<Tile, 32, SourceLanes, 4>;
    using Target = cutlass::transform::TransposePitchLinearThreadMap<Source, TargetLanes>;

    static_assert(Source::Iterations::kContiguous == 2 && Source::Iterations::kStrided == 1);
    static_assert(Target::Iterations::kContiguous == 1 && Target::Iterations::kStrided == 2);
    static_assert(Target::Iterations::kCount == Source::Iterations::kCount);
    static_assert(Target::Delta::kStrided == 4);
    for (int lane = 0; lane < 32; ++lane) {
        auto offset = Target::initial_offset(lane);
        assert(offset.contiguous() == (lane % 8) * 4 && offset.strided() == lane / 8);
    }
}
