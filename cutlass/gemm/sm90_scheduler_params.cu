/* demo-meta
{
  "id": "cutlass.gemm.sm90_scheduler_params",
  "learned": false,
  "title": "PersistentTileSchedulerSm90Params · SM90 持久调度保存的网格状态",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PersistentTileSchedulerSm90Params": "读取 SM90 持久调度的网格状态"
  },
  "knowledge_points": [
    "默认构造的参数中没有待处理 CTA，也没有准备好的 cluster 网格。实际网格由主机初始化后写入。"
  ],
  "prerequisites": [],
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
    using Params = ks::PersistentTileSchedulerSm90Params;
    Params config{};
    assert(config.blocks_per_problem_ == 0);
    assert(config.problem_tiles_m_ == 0 && config.problem_tiles_n_ == 0);
    assert(config.problem_tiles_l_ == 0);
    assert(config.cluster_shape_m_ == 0 && config.cluster_shape_n_ == 0);
}
