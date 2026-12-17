/* demo-meta
{
  "id": "cutlass.transform.predicated_vector_access_iterator",
  "learned": false,
  "title": "PredicatedVectorAccessIterator · 从向量中取得带边界谓词的读地址",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedVectorAccessIterator": "从向量中取得带边界谓词的读地址"
  },
  "knowledge_points": [
    "验证每四个 lane 共享同一列向量分工，逻辑长度 20 的偏置向量中仅有效的二元访问可读。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/arch/memory.h>
#include <cutlass/matrix_shape.h>
#include <cutlass/tensor_view.h>
#include <cutlass/transform/threadblock/predicated_vector_access_iterator.h>

using Tile = cutlass::MatrixShape<8, 32>;
using Row = cutlass::layout::RowMajor;
using Access = cutlass::transform::threadblock::PredicatedVectorAccessIterator<Tile, Tile, float, Row, 2>;

__global__ void gather(const float* input, float* output) {
    int lane = threadIdx.x;
    Access access(input, {1, 20}, lane, 0);
    for (int step = 0; step < Access::kIterations; ++step) {
        if (access.valid() && lane < 4) {
            auto pair = *access.get();
            int i = step * 8 + lane * 2;
            output[i] = pair[0];
            output[i + 1] = pair[1];
        }
        ++access;
    }
}

int main() {
    float* input;
    float* output;
    auto status = cudaMallocManaged(&input, 32 * sizeof(float));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&output, 32 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) {
        input[i] = float(i + 3);
        output[i] = -1.f;
    }
    gather<<<1, 32>>>(input, output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) assert(output[i] == (i < 20 ? input[i] : -1.f));
    status = cudaFree(output);
    assert(status == cudaSuccess);
    status = cudaFree(input);
    assert(status == cudaSuccess);
}
