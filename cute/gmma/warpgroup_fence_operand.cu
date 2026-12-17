/* demo-meta
{
  "id": "cute.gmma.warpgroup_fence_operand",
  "learned": false,
  "title": "warpgroup_fence_operand · 约束编译器对累加值的排序",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "warpgroup_fence_operand": "用读写操作数约束保持寄存器访问次序. 矩阵乘的完成仍需 warpgroup_wait."
  },
  "knowledge_points": [
    "分别对 float 与 32 位字调用, 核对值保持不变.",
    "张量重载对片段中的每个寄存器值建立同样的编译器约束. 这里检查片段不被改写."
  ],
  "prerequisites": [
    "cute.gmma.warpgroup_wait",
    "cute.tensor.make_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

using namespace cute;

__global__ void probe() {
    float acc = float(threadIdx.x);
    uint32_t word = threadIdx.x + 1;
    warpgroup_fence_operand(acc);
    warpgroup_fence_operand(word);
    assert(acc == float(threadIdx.x) && word == threadIdx.x + 1);

    auto fragment = make_tensor<float>(make_shape(_2{}));
    fragment(0) = acc;
    fragment(1) = 2.f;
    warpgroup_fence_operand(fragment);
    assert(fragment(0) == acc && fragment(1) == 2.f);
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
