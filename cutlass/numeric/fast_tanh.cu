/* demo-meta
{
  "id": "cutlass.numeric.fast_tanh",
  "learned": false,
  "title": "cutlass::fast_tanh - 计算设备端近似双曲正切",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::fast_tanh": "Hopper 上的 float 版本使用近似指令, 结果可用容差与主机双曲正切比较."
  },
  "knowledge_points": [
    "一个 warp 同时计算 -0.5, 0 和 0.5, 验证容差, 奇对称与零点."
  ],
  "prerequisites": [],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cuda_runtime.h>
#include <cutlass/fast_math.h>

__global__ void evaluate(float* output) {
    int i = int(threadIdx.x);
    if (i < 3)
        output[i] = cutlass::fast_tanh(0.5f * float(i - 1));
}

int main() {
    float output[3]{}, *result = nullptr;
    auto allocation = cudaMalloc(&result, sizeof(output));
    assert(allocation == cudaSuccess);
    evaluate<<<1, 32>>>(result);
    auto status = cudaMemcpy(output, result, sizeof(output), cudaMemcpyDeviceToHost);
    auto released = cudaFree(result);
    assert(status == cudaSuccess && released == cudaSuccess);
    assert(std::fabs(output[2] - std::tanh(0.5f)) < 1e-5f);
    assert(std::fabs(output[0] + output[2]) < 1e-6f);
    assert(output[1] == 0.0f);
}
