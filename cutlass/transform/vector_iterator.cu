/* demo-meta
{
  "id": "cutlass.transform.vector_iterator",
  "learned": false,
  "title": "VectorIterator · 把向量访问聚合为每个 lane 的寄存器片段",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VectorIterator": "把向量访问聚合为每个 lane 的寄存器片段"
  },
  "knowledge_points": [
    "将 20 个有效值从偏置向量载入，按访问顺序重组成完整输出并核对屏蔽位置填零。"
  ],
  "prerequisites": [
    "cutlass.layout.matrix_shape",
    "cutlass.transform.predicated_vector_access_iterator"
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
#include <cutlass/transform/threadblock/vector_iterator.h>

using Tile = cutlass::MatrixShape<8, 32>;
using Row = cutlass::layout::RowMajor;
using Access = cutlass::transform::threadblock::PredicatedVectorAccessIterator<Tile, Tile, float, Row, 2>;

using Iterator = cutlass::transform::threadblock::VectorIterator<Access>;

__global__ void gather(const float* input, float* output) {
    int lane = threadIdx.x;
    Iterator iterator(input, {1, 20}, lane, 0);
    Iterator::Fragment fragment{};
    iterator.load(fragment);
    if (lane < 4) {
        for (int step = 0; step < Iterator::kIterations; ++step) {
            int i = step * 8 + lane * 2;
            output[i] = fragment[step * 2];
            output[i + 1] = fragment[step * 2 + 1];
        }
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
    for (int i = 0; i < 32; ++i) assert(output[i] == (i < 20 ? input[i] : 0.f));
    status = cudaFree(output);
    assert(status == cudaSuccess);
    status = cudaFree(input);
    assert(status == cudaSuccess);
}
