/* demo-meta
{
  "id": "cutlass.runtime.kernel2",
  "learned": false,
  "title": "cutlass::Kernel2 · 调用算子的静态设备入口",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::Kernel2": "将启动参数和动态共享内存包装成算子的 Params 与 SharedStorage, 再调用静态 invoke."
  },
  "knowledge_points": [
    "用一个 warp 写共享内存, 同步后按相邻 lane 读取, 核对静态 invoke 收到的参数与共享存储."
  ],
  "prerequisites": [
    "cutlass.runtime.device_kernel"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/device_kernel.h>

struct Exchange {
    struct Params {
        int* result;
        int base;
    };

    struct SharedStorage {
        int lanes[32];
    };

    __device__ static void invoke(Params const& args, SharedStorage& shared) {
        int lane = threadIdx.x;
        shared.lanes[lane] = args.base + lane;
        __syncwarp();
        args.result[lane] = shared.lanes[lane ^ 1];
    }
};

int main() {
    int* result;
    auto status = cudaMallocManaged(&result, 32 * sizeof(int));
    assert(status == cudaSuccess);
    cutlass::Kernel2<Exchange><<<1, 32, sizeof(Exchange::SharedStorage)>>>({result, 13});
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) assert(result[lane] == 13 + (lane ^ 1));
    status = cudaFree(result);
    assert(status == cudaSuccess);
}
