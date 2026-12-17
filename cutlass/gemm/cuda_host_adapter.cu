/* demo-meta
{
  "id": "cutlass.gemm.cuda_host_adapter",
  "learned": false,
  "title": "CudaHostAdapter · 转发主机侧的 CUDA 操作",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "CudaHostAdapter": "库可以通过抽象适配器接入调用方的启动、TMA 映射和显存填充后端。"
  },
  "knowledge_points": [
    "实现一个仅支持单字节填充的适配器，通过基类入口调用并检查 4 个设备字节。"
  ],
  "prerequisites": [
    "cutlass.gemm.status"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cuda_runtime.h>
#include <cutlass/cuda_host_adapter.hpp>

class ByteFillAdapter final : public cutlass::CudaHostAdapter {
    using Result = cutlass::Status;

public:
    Result query_occupancy(int32_t*, int32_t*, int32_t, int32_t, int32_t) const override {
        return Result::kErrorNotSupported;
    }
    Result launch(dim3, dim3, size_t, cudaStream_t, void**, int32_t) const override {
        return Result::kErrorNotSupported;
    }
    Result launch(dim3, dim3, dim3, size_t, cudaStream_t, void**, int32_t) const override {
        return Result::kErrorNotSupported;
    }
    Result launch(dim3, dim3, dim3, dim3, size_t, cudaStream_t, void**, int32_t) const override {
        return Result::kErrorNotSupported;
    }

#if defined(CUDA_HOST_ADAPTER_TENSORMAP_ENABLED)
    CUresult tensorMapEncodeIm2col(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
        const cuuint64_t*, const cuuint64_t*, const int*, const int*, cuuint32_t, cuuint32_t,
        const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
        CUtensorMapFloatOOBfill) const override {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUresult tensorMapEncodeTiled(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
        const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
        CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill)
        const override {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUresult tensorMapReplaceAddress(CUtensorMap*, void*) const override {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
#endif

protected:
    Result memsetDeviceImpl(void* destination, const void* value, size_t width, size_t count,
                            cudaStream_t stream) const override {
        if (width != sizeof(uint8_t)) {
            return Result::kErrorNotSupported;
        }
        const auto byte = *static_cast<const uint8_t*>(value);
        return cudaMemsetAsync(destination, byte, count, stream) == cudaSuccess
            ? Result::kSuccess : Result::kErrorInternal;
    }
};

int main() {
    uint8_t* bytes;
    auto status = cudaMallocManaged(&bytes, 4);
    assert(status == cudaSuccess);
    ByteFillAdapter backend;
    const cutlass::CudaHostAdapter& adapter = backend;
    const auto result = adapter.memsetDevice(bytes, uint8_t{42}, 4, nullptr);
    assert(result == cutlass::Status::kSuccess);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 4; ++i) {
        assert(bytes[i] == 42);
    }
    status = cudaFree(bytes);
    assert(status == cudaSuccess);
}
