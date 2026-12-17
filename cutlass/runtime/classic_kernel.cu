/* demo-meta
{
  "id": "cutlass.runtime.classic_kernel",
  "learned": false,
  "title": "cutlass::Kernel · 将经典 CUTLASS Operator 包装成 CUDA 入口",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::Kernel": "以 Operator::Params 接收启动参数，并把动态共享内存交给 Operator 的调用运算符。"
  },
  "knowledge_points": [
    "传入基值并分配一个 warp 的 SharedStorage，核对各 lane 经共享内存交换的 32 个结果。"
  ],
  "prerequisites": [
    "cutlass.runtime.device_kernel"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/device_kernel.h>

struct WarpCopy {
    struct Params {
        int* output;
        int base;
    };

    struct SharedStorage {
        int values[32];
    };

    __device__ void operator()(const Params& params, SharedStorage& shared) const {
        const int lane = threadIdx.x;
        shared.values[lane] = params.base + lane;
        __syncwarp();
        params.output[lane] = shared.values[(lane + 1) % 32];
    }
};

int main() {
    int* output = nullptr;
    if (cudaMallocManaged(&output, 32 * sizeof(int)) != cudaSuccess) return 1;

    const WarpCopy::Params params{output, 100};
    cutlass::Kernel<WarpCopy><<<1, 32, sizeof(WarpCopy::SharedStorage)>>>(params);
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) {
        for (int lane = 0; lane < 32; ++lane) {
            assert(output[lane] == 100 + (lane + 1) % 32);
        }
    }
    const auto release = cudaFree(output);
    return status == cudaSuccess && release == cudaSuccess ? 0 : 1;
}
