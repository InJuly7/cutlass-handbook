/* demo-meta
{
  "id": "cutlass.gemm.moe_problem_shape",
  "learned": false,
  "title": "MoEProblemShape · 按专家 token 数给出 GEMM 形状",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MoEProblemShape": "保存矩阵的最大形状和各专家的 token 数。每个专家以自己的 token 数替换 N。"
  },
  "knowledge_points": [
    "核对两个专家的 N 值，清除主机 token 表后核对返回的最大形状。"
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

int main() {
    using Shape = cute::Shape<int, int, int>;
    int tokens[]{3, 11};
    cutlass::gemm::MoEProblemShape<Shape> problem{24, 32, 16, 2, tokens, tokens};
    assert(problem.groups() == 2);
    const auto first = problem.get_host_problem_shape(0);
    const auto second = problem.get_problem_shape(1);
    assert(cute::get<0>(first) == 24 && cute::get<1>(first) == 3 && cute::get<2>(first) == 16);
    assert(cute::get<0>(second) == 24 && cute::get<1>(second) == 11 && cute::get<2>(second) == 16);

    problem.tokens_per_expert_host = nullptr;
    const auto fallback = problem.get_host_problem_shape(0);
    assert(cute::get<0>(fallback) == 24 && cute::get<1>(fallback) == 32 && cute::get<2>(fallback) == 16);
}
