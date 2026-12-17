/* demo-meta
{
  "id": "cutlass.pipeline.pipeline_tma_store",
  "learned": false,
  "title": "PipelineTmaStore · 复用环形共享槽并等待 TMA 写回",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PipelineTmaStore": "复用环形共享槽并等待 TMA 写回"
  },
  "knowledge_points": [
    "连续写出五个 tile, 循环复用两个共享槽. 等待所有批次后核对五段全局内存."
  ],
  "prerequisites": [
    "cutlass.pipeline.producer_commit",
    "cutlass.pipeline.producer_tail",
    "cute.tma.bulk_copy_s2g"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/pipeline/pipeline.hpp>

__global__ void verify(int* output) {
    alignas(16) __shared__ int storage[2][4];
    using Pipe = cutlass::PipelineTmaStore<2>;
    Pipe::PipelineState state;
    Pipe pipe;
    if (threadIdx.x == 0) {
        for (int tile = 0; tile < 5; ++tile) {
            pipe.producer_acquire(state);
            auto& slot = storage[state.index()];
            for (int i = 0; i < 4; ++i) slot[i] = 10 * tile + i;
            cute::tma_store_fence();
            cute::SM90_BULK_COPY_S2G::copy(slot, output + 4 * tile, sizeof(slot));
            pipe.producer_commit(state);
            ++state;
        }
        pipe.producer_tail(state);
    }
}

int main() {
    int* output;
    auto status = cudaMallocManaged(&output, 20 * sizeof(int));
    assert(status == cudaSuccess);
    for (int i = 0; i < 20; ++i) output[i] = -1;
    verify<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 20; ++i) assert(output[i] == 10 * (i / 4) + i % 4);
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
