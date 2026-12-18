/* demo-meta
{
  "id": "cute.tensor.counting_iterator",
  "learned": false,
  "title": "counting_iterator - 用整数序列代替实际数组",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "counting_iterator": "保存起始整数; 解引用和偏移计算产生整数值, 无需为每个位置分配数据."
  },
  "knowledge_points": [
    "以 42 为起点的 (4,8) 张量, lane i 读取 42+i."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto seq = make_tensor(counting_iterator<int>(42), make_shape(4, 8));
    int lane = threadIdx.x;
    assert(seq(lane) == 42 + lane);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
