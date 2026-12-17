/* demo-meta
{
  "id": "cutlass.gemm.sm100_scheduler_params",
  "learned": false,
  "title": "PersistentTileSchedulerSm100Params · 按 cluster 形状生成 SM100 调度参数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PersistentTileSchedulerSm100Params": "按 cluster 形状生成 SM100 调度参数"
  },
  "knowledge_points": [
    "从合法的 CTA 网格构造参数，核对 M 轴被分成三个 cluster，将 swizzle 设为 1 时除数置零。"
  ],
  "prerequisites": [
    "cutlass.runtime.kernel_info",
    "cutlass.gemm.raster_order_options",
    "cutlass.gemm.initialize"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/tile_scheduler_params.h>

using namespace cute;
namespace ks = cutlass::gemm::kernel::detail;

int main() {
    using Params = ks::PersistentTileSchedulerSm100Params;
    Params config{};
    cutlass::KernelHardwareInfo hardware{};
    config.initialize(dim3(6,4,2),{2,1,1},hardware,1,Params::RasterOrderOptions::AlongM);
    assert(config.problem_tiles_m_ == 3 && config.problem_tiles_n_ == 4);
    assert(config.problem_tiles_l_ == 2 && config.divmod_swizzle_size_.divisor == 0);
}
