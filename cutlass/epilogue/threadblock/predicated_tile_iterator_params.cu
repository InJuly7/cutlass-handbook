/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.predicated_tile_iterator_params",
  "learned": false,
  "title": "PredicatedTileIteratorParams · 由 epilogue 输出线程图计算字节推进量",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileIteratorParams": "由 epilogue 输出线程图计算字节推进量"
  },
  "knowledge_points": [
    "用 640 字节 pitch 对照行、组和整 tile 推进量，确认组增量扣除已完成的行访问。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.v2.output_tile_thread_layout",
    "cutlass.epilogue.threadblock.make_output_tile_thread_map_desc",
    "cute.layout.stride"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator_params.h>

using Block = cutlass::gemm::GemmShape<128, 128, 32>;
using Warp = cutlass::gemm::GemmShape<64, 64, 32>;
using Mapping = cutlass::epilogue::threadblock::OutputTileThreadLayout<Block, Warp, float, 4, 1>;

int main() {
    auto descriptor = cutlass::epilogue::threadblock::make_OutputTileThreadMapDesc<Mapping>();
    constexpr int pitch = 640;
    cutlass::epilogue::threadblock::PredicatedTileIteratorParams parameters(pitch, descriptor);
    assert(parameters.stride == pitch);
    assert(parameters.increment_row == pitch * Mapping::Delta::kRow);
    assert(parameters.increment_group ==
           pitch * (Mapping::Delta::kGroup - (Mapping::Iterations::kRow - 1) * Mapping::Delta::kRow));
    assert(parameters.advance_tile ==
           pitch * descriptor.shape.group * descriptor.shape.row * descriptor.shape.cluster * descriptor.shape.tile);
}
