/* demo-meta
{
  "id": "cutlass.gemm.v2.rank_2k_grouped_problem_visitor",
  "learned": false,
  "title": "Rank2KGroupedProblemVisitor · 为同一个 tile 序号分别计算上三角和下三角地址",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Rank2KGroupedProblemVisitor": "为同一个 tile 序号分别计算上三角和下三角地址"
  },
  "knowledge_points": [
    "一个 warp 检查 64×32 tile 的非方形映射，核对两个 FillMode 的宏 tile 转置和实际列偏移。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.rank_2k_grouped_size_helper",
    "cutlass.gemm.v2.grouped_problem_visitor_host_precompute",
    "cutlass.layout.fill_mode"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/rank_2k_grouped_problem_visitor.h>

using Tile = cutlass::gemm::GemmShape<64, 32, 8>;

using Mode = cutlass::gemm::kernel::GroupScheduleMode;
template<cutlass::FillMode Fill>
using Visit = cutlass::gemm::kernel::Rank2KGroupedProblemVisitor<Tile, Mode::kDeviceOnly, 32, 32, Fill>;

__global__ void coords(int* result) {
    using Lower = Visit<cutlass::FillMode::kLower>;
    using Upper = Visit<cutlass::FillMode::kUpper>;
    __shared__ Lower::SharedStorage lower_storage;
    __shared__ Upper::SharedStorage upper_storage;
    Lower lower({}, lower_storage, 0);
    Upper upper({}, upper_storage, 0);
    int lane = threadIdx.x;
    int tile = lane % 6;
    auto l = lower.threadblock_offset(tile);
    auto u = upper.threadblock_offset(tile);
    result[lane] = 1000 * l.m() + 100 * l.n() + 10 * u.m() + u.n();
}

int main() {
    int* result;
    auto status = cudaMallocManaged(&result, 32 * sizeof(int));
    assert(status == cudaSuccess);
    coords<<<1, 32>>>(result);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    int expected[6]{0, 101, 1002, 1103, 1212, 1313};
    for (int lane = 0; lane < 32; ++lane) assert(result[lane] == expected[lane % 6]);
    status = cudaFree(result);
    assert(status == cudaSuccess);
}
