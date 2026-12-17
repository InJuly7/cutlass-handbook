/* demo-meta
{
  "id": "cutlass.gemm.v2.base_grouped_problem_visitor",
  "learned": false,
  "title": "BaseGroupedProblemVisitor · 保存分组问题和 CTA 的 tile 位置",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "BaseGroupedProblemVisitor": "保存分组问题和 CTA 的 tile 位置"
  },
  "knowledge_points": [
    "在一个 warp 上核对当前问题形状、初始 tile 序号以及按网格大小推进后的全局和组内序号。"
  ],
  "prerequisites": [
    "cutlass.layout.gemm_coord",
    "cutlass.gemm.v2.grouped_problem_size_helper",
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/gemm_grouped_problem_visitor.h>

using Tile = cutlass::gemm::GemmShape<32, 64, 8>;
using Geometry = cutlass::gemm::kernel::detail::GemmGroupedProblemSizeHelper<Tile, false>;

using Base = cutlass::gemm::kernel::BaseGroupedProblemVisitor<Geometry, Tile>;

__global__ void inspect(int* answer) {
    cutlass::gemm::GemmCoord problems[1]{{31, 65, 13}};
    Base visitor({problems, 1}, 2);
    auto problem = visitor.problem_size();
    auto grid = Base::grid_shape(problem);
    bool shape_ok = problem.k() == 13 && grid.m() == 1 && grid.n() == 2;
    bool initial = visitor.problem_index() == 0 && visitor.tile_index() == 2;
    visitor.advance(3);
    answer[threadIdx.x] = shape_ok && initial && visitor.tile_index() == 5 && visitor.threadblock_idx() == 5;
}

int main() {
    int* answer;
    auto status = cudaMallocManaged(&answer, 32 * sizeof(int));
    assert(status == cudaSuccess);
    inspect<<<1, 32>>>(answer);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) assert(answer[lane] == 1);
    status = cudaFree(answer);
    assert(status == cudaSuccess);
}
