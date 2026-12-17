/* demo-meta
{
  "id": "cutlass.gemm.v2.grouped_problem_visitor",
  "learned": false,
  "title": "GemmGroupedProblemVisitor · 在设备端把全局 tile 序号映射到分组问题",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmGroupedProblemVisitor": "在设备端把全局 tile 序号映射到分组问题"
  },
  "knowledge_points": [
    "一个 warp 遍历两个问题的三个 tile，逐个核对问题下标、问题内 tile 下标和遍历终止。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.grouped_problem_size_helper",
    "cutlass.gemm.group_schedule"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/gemm_grouped_problem_visitor.h>

using Tile = cutlass::gemm::GemmShape<32, 32, 8>;
using Visitor = cutlass::gemm::kernel::GemmGroupedProblemVisitor<
    Tile, cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly, 32, 32>;

__global__ void validate(int* results, const cutlass::gemm::GemmCoord* shapes) {
    __shared__ Visitor::SharedStorage storage;
    Visitor visitor({shapes, 2}, storage, 0);
    for (int i = 0; i < 3; ++i) {
        bool has_tile = visitor.next_tile();
        if (threadIdx.x == 0 && has_tile)
            results[i] = 10 * visitor.problem_index() + visitor.threadblock_idx();
        visitor.advance(1);
    }
    bool finished = !visitor.next_tile();
    if (threadIdx.x == 0) results[3] = finished;
}

int main() {
    cutlass::gemm::GemmCoord* shapes;
    int* results;
    auto status = cudaMallocManaged(&shapes, 2 * sizeof(*shapes));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&results, 4 * sizeof(*results));
    assert(status == cudaSuccess);
    shapes[0] = {31, 32, 8};
    shapes[1] = {33, 32, 8};
    for (int i = 0; i < 4; ++i) results[i] = -1;
    validate<<<1, 32>>>(results, shapes);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(results[0] == 0 && results[1] == 10 && results[2] == 11 && results[3] == 1);
    status = cudaFree(results);
    assert(status == cudaSuccess);
    status = cudaFree(shapes);
    assert(status == cudaSuccess);
}
