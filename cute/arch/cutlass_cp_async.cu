/* demo-meta
{
  "id": "cute.arch.cutlass_cp_async",
  "learned": false,
  "title": "cutlass::arch::cp_async · 按谓词从全局内存异步复制到共享内存",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::arch::cp_async": "用模板参数指定字节数与缓存策略。谓词为假时，目标保留原值。"
  },
  "knowledge_points": [
    "一个 warp 分别使用 Always 与 Global 复制 16 字节。提交并等待后，核对有效 lane 的首末分量及无效 lane 的哨兵值。"
  ],
  "prerequisites": [
    "cute.arch.cache_operation",
    "cute.arch.cutlass_cp_async_wait"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cuda_runtime.h>
#include <cutlass/arch/memory_sm80.h>

__global__ void verify(const int4* input) {
    __shared__ int4 always[32];
    __shared__ int4 global[32];
    const int lane = threadIdx.x;
    const bool enabled = (lane % 2 == 0);
    always[lane] = make_int4(-1, -1, -1, -1);
    global[lane] = make_int4(-1, -1, -1, -1);
    __syncwarp();
    cutlass::arch::cp_async<16, cutlass::arch::CacheOperation::Always>(&always[lane], &input[lane], enabled);
    cutlass::arch::cp_async<16, cutlass::arch::CacheOperation::Global>(&global[lane], &input[lane], enabled);
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    const int first = enabled ? lane : -1;
    const int last = enabled ? lane + 3 : -1;
    assert(always[lane].x == first && always[lane].w == last);
    assert(global[lane].x == first && global[lane].w == last);
}

int main() {
    int4* input = nullptr;
    if (cudaMallocManaged(&input, 32 * sizeof(int4)) != cudaSuccess) return 1;
    for (int i = 0; i < 32; ++i) input[i] = make_int4(i, i + 1, i + 2, i + 3);
    verify<<<1, 32>>>(input);
    const auto status = cudaDeviceSynchronize();
    const auto release = cudaFree(input);
    return status == cudaSuccess && release == cudaSuccess ? 0 : 1;
}
