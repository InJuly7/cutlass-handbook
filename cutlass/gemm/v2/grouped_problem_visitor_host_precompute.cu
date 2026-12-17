/* demo-meta
{
  "id": "cutlass.gemm.v2.grouped_problem_visitor_host_precompute",
  "learned": false,
  "title": "GroupedProblemVisitor · 主机预计算分组调度，设备按 CTA 预取 tile 序列",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GroupedProblemVisitor": "主机预计算分组调度，设备按 CTA 预取 tile 序列"
  },
  "knowledge_points": [
    "用 2 个单 warp CTA 遍历 7 个 tile。预取深度为 2，核对交错分派、跨组切换、最后不完整的一批及提前停止。"
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord",
    "cutlass.gemm.v2.grouped_problem_size_helper",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.group_schedule",
    "cutlass.gemm.v2.grouped_problem_info",
    "cutlass.gemm.get_workspace_size"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/gemm_grouped_problem_visitor.h>

using Tile = cutlass::gemm::GemmShape<32, 64, 8>;
using Geometry = cutlass::gemm::kernel::detail::GemmGroupedProblemSizeHelper<Tile, false>;

using Mode = cutlass::gemm::kernel::GroupScheduleMode;
using Visit = cutlass::gemm::kernel::GroupedProblemVisitor<Geometry, Tile, Mode::kHostPrecompute, 2, 32>;
constexpr int blocks = 2, groups = 3, tiles = 7;

__global__ void dispatch(Visit::Params params, int* result) {
    __shared__ Visit::SharedStorage storage;
    Visit visitor(params, storage, blockIdx.x);
    while (visitor.next_tile()) {
        if (threadIdx.x == 0)
            result[visitor.tile_index()] = 10 * visitor.problem_index() + visitor.threadblock_idx();
        visitor.advance(gridDim.x);
    }
}

int main() {
    cutlass::gemm::GemmCoord* problems;
    int* result;
    Visit::ProblemInfo* schedule;
    auto status = cudaMallocManaged(&problems, groups * sizeof(*problems));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&result, tiles * sizeof(*result));
    assert(status == cudaSuccess);
    problems[0] = {31, 63, 16};
    problems[1] = {63, 65, 16};
    problems[2] = {32, 67, 16};
    auto bytes = Visit::get_workspace_size(problems, groups, blocks);
    assert(bytes == 8 * sizeof(Visit::ProblemInfo));
    status = cudaMallocManaged(&schedule, bytes);
    assert(status == cudaSuccess);
    for (int i = 0; i < 8; ++i) schedule[i] = Visit::ProblemInfo{};
    for (int i = 0; i < tiles; ++i) result[i] = -1;
    Visit::host_precompute(problems, groups, blocks, schedule);
    assert(schedule[0].problem_idx == 0 && schedule[4].problem_idx == 1);
    assert(schedule[3].problem_start == 5);
    dispatch<<<blocks, 32>>>({problems, groups, schedule, tiles}, result);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    int expected[tiles]{0, 10, 11, 12, 13, 20, 21};
    for (int i = 0; i < tiles; ++i) assert(result[i] == expected[i]);
    status = cudaFree(schedule);
    assert(status == cudaSuccess);
    status = cudaFree(result);
    assert(status == cudaSuccess);
    status = cudaFree(problems);
    assert(status == cudaSuccess);
}
