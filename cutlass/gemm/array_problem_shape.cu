/* demo-meta
{
  "id": "cutlass.gemm.array_problem_shape",
  "learned": false,
  "title": "ArrayProblemShape · 保存指针数组 GEMM 的共同形状",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ArrayProblemShape": "所有批次共享一组 MNKL，groups 固定为 1，L 是批次数。"
  },
  "knowledge_points": [
    "对三批相同形状的 GEMM 同时核对主机和单 warp 的设备读取。"
  ],
  "prerequisites": [
    "cutlass.gemm.group_problem_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>

using Shape = cute::Shape<int, int, int, int>;
using Problem = cutlass::gemm::ArrayProblemShape<Shape>;

__global__ void verify(Problem problem) {
    auto [m, n, k, l] = problem.get_problem_shape();
    assert(m == 64 && n == 128 && k == 32 && l == 3);
}

int main() {
    const Problem problem{Shape{64, 128, 32, 3}};
    assert(problem.groups() == 1);
    assert(problem.is_host_problem_shape_available());
    auto [m, n, k, l] = problem.get_host_problem_shape(0);
    assert(m == 64 && n == 128 && k == 32 && l == 3);
    verify<<<1, 32>>>(problem);
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
