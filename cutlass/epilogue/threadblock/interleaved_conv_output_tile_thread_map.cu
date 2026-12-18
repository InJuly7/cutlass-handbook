/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.interleaved_conv_output_tile_thread_map",
  "learned": false,
  "title": "InterleavedConvOutputTileThreadMap · 为交错卷积输出分配 lane 坐标",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "InterleavedConvOutputTileThreadMap": "以八行、四个向量访问为单位组织 warp 的输出映射。"
  },
  "knowledge_points": [
    "核对 32×32 中的每个元素恰好被一个 lane 覆盖。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/tensor_ref.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator.h>
namespace E = cutlass::epilogue::threadblock;
using Map=E::InterleavedConvOutputTileThreadMap<cutlass::MatrixShape<1,1>,cutlass::MatrixShape<4,1>,32,8,8>;
int main() {
    int visits[32][32]{};
    for (int lane=0;lane<Map::kThreads;++lane) {
        const auto origin=Map::initial_offset(lane);
        for (int r=0;r<Map::Iterations::kRow;++r)
            for (int c=0;c<Map::kElementsPerAccess;++c)
                ++visits[origin.row()+r*Map::Delta::kRow][origin.column()+c];
    }
    for (auto &row:visits) for (int value:row) assert(value==1);
}
