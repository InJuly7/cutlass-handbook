/* demo-meta
{
  "id": "cutlass.runtime.kernel_launch",
  "learned": false,
  "title": "cutlass::kernel_launch - 用主机包装器提交 CUTLASS operator",
  "standard": "c++17",
  "section": "cutlass/runtime",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::kernel_launch": "以网格, 线程块, 动态共享内存和 stream 提交 device_kernel. 由参数决定是否启用程序化依赖启动."
  },
  "knowledge_points": [
    "在同一非默认 stream 分别运行两种启动方式. 核对 operator 收到的参数和动态共享内存均有效."
  ],
  "prerequisites": [
    "cutlass.runtime.device_kernel"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <initializer_list>
#include <cutlass/kernel_launch.h>

struct Exchange {
    struct ArchTag { static constexpr int kMinComputeCapability = 90; };
    static constexpr int MaxThreadsPerBlock = 32;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    struct Params { int* values; int base; };

    __device__ void operator()(Params const& args, char* storage) const {
        auto* scratch = reinterpret_cast<int*>(storage);
        int lane = threadIdx.x;
        scratch[lane] = args.base + lane;
        __syncwarp();
        args.values[lane] = scratch[lane ^ 1];
    }
};

void check(cudaError_t result) { assert(result == cudaSuccess); }

int main() {
    int* output;
    cudaStream_t stream;
    check(cudaMallocManaged(&output, 32 * sizeof(int)));
    check(cudaStreamCreate(&stream));
    for (bool allow_pdl : {false, true}) {
        int base = allow_pdl ? 19 : 11;
        auto launch = cutlass::kernel_launch<Exchange>(dim3(1), dim3(32), 32 * sizeof(int),
            stream, Exchange::Params{output, base}, allow_pdl);
        assert(launch == decltype(launch)::kSuccess);
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < 32; ++i) assert(output[i] == base + (i ^ 1));
    }
    check(cudaStreamDestroy(stream));
    check(cudaFree(output));
}
