/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_tile_optimal_thread_map_threads",
  "learned": false,
  "title": "OutputTileOptimalThreadMap::kThreads · 读取尾处理输出线程图的参与线程数",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OutputTileOptimalThreadMap::kThreads": "读取尾处理输出线程图的参与线程数"
  },
  "knowledge_points": [
    "固定 32×32 warp tile，分别用 32×32 和 64×64 的 CTA tile，核对输出线程图为每个 warp 分配 32 个线程。"
  ],
  "prerequisites": [
    "cutlass.epilogue.threadblock.output_tile_optimal_thread_map_delta"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>

int main() {
    using Warp = cutlass::gemm::GemmShape<32, 32, 32>;
    using Cta = cutlass::gemm::GemmShape<64, 64, 32>;
    using Single = cutlass::epilogue::threadblock::OutputTileThreadLayout<Warp, Warp, float, 4, 1>;
    using Quad = cutlass::epilogue::threadblock::OutputTileThreadLayout<Cta, Warp, float, 4, 1>;
    using OutputTileOptimalThreadMap = Single::Base;
    static_assert(OutputTileOptimalThreadMap::kThreads == 32);
    static_assert(Quad::Base::kThreads == 128);
}
