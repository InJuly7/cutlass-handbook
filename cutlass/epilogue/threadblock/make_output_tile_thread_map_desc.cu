/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.make_output_tile_thread_map_desc",
  "learned": false,
  "title": "make_OutputTileThreadMapDesc · 把 epilogue 的线程映射实例化为可传递的描述",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_OutputTileThreadMapDesc": "把 epilogue 的线程映射实例化为可传递的描述"
  },
  "knowledge_points": [
    "从 CTA 输出线程图取得总线程数、每次访问的元素数和行方向步距。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.v2.output_tile_thread_layout"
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
    assert(descriptor.threads == 128 && descriptor.elements_per_access == 4);
    assert(descriptor.delta.row == Mapping::Delta::kRow);
    assert(descriptor.iterations.row == Mapping::Iterations::kRow);
}
