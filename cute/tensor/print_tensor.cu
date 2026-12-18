/* demo-meta
{
  "id": "cute.tensor.print_tensor",
  "learned": false,
  "title": "print_tensor · 按逻辑坐标查看数值",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "print_tensor": "按张量的逻辑轴输出元素. 第二个参数为 false 时省略类型和布局信息."
  },
  "knowledge_points": [
    "同一段连续内存按列主序解释, 首行应为 1,3,5, 次行为 2,4,6."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/util/print_tensor.hpp>

using namespace cute;

__global__ void probe() {
    int values[] = {1, 2, 3, 4, 5, 6};
    auto x = make_tensor(values + 0, make_shape(_2{}, _3{}));
    if (threadIdx.x == 0) {
        print_tensor(x);
        print_tensor(x, false);
    }
    assert(x(0, 2) == 5 && x(1, 0) == 2);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
