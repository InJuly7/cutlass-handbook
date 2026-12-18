/* demo-meta
{
  "id": "cute.atom.default_copy",
  "learned": false,
  "title": "DefaultCopy - 用默认复制策略处理动态步长",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultCopy": "选择对地址和动态步长没有额外向量对齐前提的自动复制策略."
  },
  "knowledge_points": [
    "从步长 2 的视图复制到偏移一格, 步长 2 的视图, 核对目标及空隙."
  ],
  "prerequisites": [
    "cute.algorithm.copy",
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

__global__ void probe() {
    using namespace cute;
    int input[]{5,99,7,99,9,99}, output[6]{};
    int step = 2;
    auto view = make_layout(make_shape(_3{}), make_stride(step));
    auto src = make_tensor(input + 0, view);
    auto dst = make_tensor(output + 1, view);
    copy(cute::DefaultCopy{}, src, dst);
    assert(output[1] == 5 && output[3] == 7 && output[5] == 9);
    assert(output[0] == 0 && output[2] == 0 && output[4] == 0);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
