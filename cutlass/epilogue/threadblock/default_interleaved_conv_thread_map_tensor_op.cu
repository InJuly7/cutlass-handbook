/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.default_interleaved_conv_thread_map_tensor_op",
  "learned": false,
  "title": "DefaultInterleavedConvThreadMapTensorOp · 由卷积输出形状选择线程映射",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultInterleavedConvThreadMapTensorOp": "由 CTA 与 warp 形状、交错通道数计算输出线程映射。"
  },
  "knowledge_points": [
    "核对单 warp 的实际类型具有四次行迭代和一次列迭代。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.interleaved_conv_output_tile_thread_map",
    "cutlass.gemm.gemm_shape"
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
using ConvTile = cutlass::gemm::GemmShape<32,32,32>;
using Map=typename E::DefaultInterleavedConvThreadMapTensorOp<ConvTile,ConvTile,1,int8_t,8,32>::Type;
int main() {
    static_assert(Map::kThreads==32);
    static_assert(Map::Iterations::kRow==4 && Map::Iterations::kColumn==1);
    static_assert(Map::Delta::kRow==8 && Map::Delta::kColumn==32);
    const auto offset=Map::initial_offset(31);
    assert(offset.row()==7 && offset.column()==24);
}
