/* demo-meta
{
  "id": "cute.layout.print_layout",
  "learned": false,
  "title": "print_layout - 打印坐标到偏移的表格",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "print_layout": "将秩为 2 的布局按行列坐标打印为偏移表."
  },
  "knowledge_points": [
    "形状 (2,3), 步长 (4,1) 的两行分别显示 0 1 2 和 4 5 6; 只让 lane 0 输出."
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/util/print_tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto map = make_layout(make_shape(_2{}, _3{}), make_stride(_4{}, _1{}));
    assert(map(1,2) == 6);
    if (threadIdx.x == 0) print_layout(map);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
