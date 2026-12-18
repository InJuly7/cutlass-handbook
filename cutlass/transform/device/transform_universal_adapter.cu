/* demo-meta
{
  "id": "cutlass.transform.device.transform_universal_adapter",
  "learned": false,
  "title": "TransformUniversalAdapter · 用设备适配器启动数据变换",
  "standard": "c++17",
  "section": "cutlass/transform/device",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TransformUniversalAdapter": "把变换算子的 Arguments 转为设备 Params，并统一处理工作区、初始化和启动。"
  },
  "knowledge_points": [
    "定义一个单 warp 加偏置的变换，核对零工作区和 32 个输出。"
  ],
  "prerequisites": [
    "cutlass.gemm.sm80",
    "cutlass.runtime.device_kernel",
    "cutlass.gemm.status",
    "cutlass.epilogue.underlying",
    "cutlass.gemm.can_implement",
    "cutlass.gemm.get_workspace_size",
    "cutlass.gemm.initialize",
    "cutlass.gemm.run",
    "cutlass.gemm.cuda_host_adapter"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/transform/device/transform_universal_adapter.hpp>

struct BiasTransform {
    using ArchTag = cutlass::arch::Sm80;
    static constexpr int MaxThreadsPerBlock = 32;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int SharedStorageSize = 0;
    struct Arguments { const int* input; int* output; int bias; };
    struct Params { const int* input; int* output; int bias; };

    static cutlass::Status can_implement(const Arguments& args) {
        return args.input && args.output ? cutlass::Status::kSuccess : cutlass::Status::kErrorInvalidProblem;
    }
    static size_t get_workspace_size(const Arguments&) { return 0; }
    static cutlass::Status initialize_workspace(const Arguments&, void*, cudaStream_t, cutlass::CudaHostAdapter*) {
        return cutlass::Status::kSuccess;
    }
    static Params to_underlying_arguments(const Arguments& args, void*) {
        return {args.input, args.output, args.bias};
    }
    static dim3 get_grid_shape(const Params&) { return {1, 1, 1}; }
    static dim3 get_block_shape() { return {32, 1, 1}; }

    __device__ void operator()(const Params& args, char*) const {
        const int index = threadIdx.x;
        args.output[index] = args.input[index] + args.bias;
    }
};

int main() {
    int* values = nullptr;
    if (cudaMallocManaged(&values, 64 * sizeof(int)) != cudaSuccess) return 1;
    for (int i = 0; i < 32; ++i) values[i] = 3 * i;
    int* output = values + 32;
    using Transform = cutlass::transform::device::TransformUniversalAdapter<BiasTransform>;
    const Transform::Arguments args{values, output, 5};
    Transform transform;
    assert(Transform::can_implement(args) == cutlass::Status::kSuccess);
    assert(Transform::get_workspace_size(args) == 0);
    assert(transform.initialize(args) == cutlass::Status::kSuccess);
    assert(transform.run() == cutlass::Status::kSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(output[i] == 3 * i + 5);
    return cudaFree(values) == cudaSuccess ? 0 : 1;
}
