/* demo-meta
{
  "id": "cutlass.gemm.v2.threadblock_swizzle_stream_k",
  "learned": false,
  "title": "ThreadblockSwizzleStreamK · 把一个输出 tile 的 K 迭代分给多个 CTA",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ThreadblockSwizzleStreamK": "把一个输出 tile 的 K 迭代分给多个 CTA"
  },
  "knowledge_points": [
    "固定切分因子为 4，验证两个输出 tile 各分成四个工作区间，网格对齐到一个 16 SM 的波次，并对照单 SM 的数据并行分派。"
  ],
  "prerequisites": [
    "cutlass.gemm.universal_mode"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle_streamk.h>

int main() {
    using Mode = cutlass::gemm::GemmUniversalMode;
    using Schedule = cutlass::gemm::threadblock::ThreadblockSwizzleStreamK;
    Schedule split(Mode::kGemm, {32, 64, 256}, {32, 32, 32}, 4, 1, 16, 16, 2, 2, 4, 4);
    Schedule data_parallel(Mode::kGemm, {32, 64, 256}, {32, 32, 32}, 1, 1, 16, 1, 2, 2, 4, 4);
    assert(split.tiled_shape().m() == 1 && split.tiled_shape().n() == 2);
    assert(split.iters_per_tile() == 8 && split.sk_tiles == 2);
    assert(split.sk_blocks_per_region() == 4 && split.sk_regions() == 2);
    assert(split.get_grid_dims().x == 16 && data_parallel.get_grid_dims().x == 2);
    assert(data_parallel.sk_tiles == 0 && data_parallel.dp_blocks == 2);
}
