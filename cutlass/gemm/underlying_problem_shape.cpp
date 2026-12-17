/* demo-meta
{
  "id": "cutlass.gemm.underlying_problem_shape",
  "learned": false,
  "title": "UnderlyingProblemShape · 声明分组 GEMM 中一个问题的形状类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "UnderlyingProblemShape": "从分组形状取出单个问题的类型，用于声明主机镜像和设备形状缓冲区。"
  },
  "knowledge_points": [
    "用同一个底层类型存储两个不同的 MNK，核对主机镜像读出各组对应的值。"
  ],
  "prerequisites": [
    "cutlass.gemm.group_problem_shape"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>

int main() {
    using Group = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
    using Entry = Group::UnderlyingProblemShape;
    const Entry host[] = {{64, 128, 32}, {96, 192, 64}};
    const Group group{2, nullptr, host};
    assert(group.is_host_problem_shape_available());
    assert(cute::get<0>(group.get_host_problem_shape(0)) == 64);
    assert(cute::get<0>(group.get_host_problem_shape(1)) == 96);
    assert(cute::get<2>(group.get_host_problem_shape(1)) == 64);
}
