/* demo-meta
{
  "id": "cutlass.numeric.identity_activation",
  "learned": false,
  "title": "cutlass::epilogue::thread::Identity - 在尾处理传递数值而不应用激活",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::epilogue::thread::Identity": "在尾处理传递数值而不应用激活"
  },
  "knowledge_points": [
    "比较两个元素的输出和输入, 包括负值. 尾处理可以用同一套激活模板选择恒等操作."
  ],
  "prerequisites": [
    "cutlass.numeric.array"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/thread/activation.h>

__global__ void probe() {
    using Vec = cutlass::Array<float,2>;
    const Vec x{-float(threadIdx.x + 1), float(threadIdx.x + 2)};
    const auto out=cutlass::epilogue::thread::Identity<Vec>{}(x);
    assert(out[0]==x[0] && out[1]==x[1]);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
