/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.output_predicated_tile_iterator",
  "learned": false,
  "title": "cutlass::epilogue::threadblock::PredicatedTileIterator · 按 epilogue 线程图只写有效的输出矩阵区域",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::epilogue::threadblock::PredicatedTileIterator": "按 epilogue 线程图只写有效的输出矩阵区域"
  },
  "knowledge_points": [
    "用一个 warp 写入 32×32 输出 tile 的 29×30 区域，核对保留边缘的哨兵值。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.v2.output_tile_thread_layout"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/arch/memory.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitor_2x.hpp>
#include <cutlass/epilogue/threadblock/predicated_tile_iterator.h>

using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Row = cutlass::layout::RowMajor;
using Mapping = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 2, 1>;

using Iterator = cutlass::epilogue::threadblock::PredicatedTileIterator<Mapping, float>;

__global__ void write(float* output) {
    Iterator::Params params{Row(32)};
    Iterator iterator(params, output, {29, 30}, threadIdx.x);
    Iterator::Fragment fragment{};
    for (int i = 0; i < Iterator::Fragment::kElements; ++i) fragment[i] = 7.f;
    for (int i = 0; i < Iterator::kIterations; ++i) {
        iterator.store(fragment);
        ++iterator;
    }
}

int main() {
    float* output;
    auto status = cudaMallocManaged(&output, 1024 * sizeof(float));
    assert(status == cudaSuccess);
    for (int i = 0; i < 1024; ++i) output[i] = -1.f;
    write<<<1, 32>>>(output);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 1024; ++i) assert(output[i] == (i / 32 < 29 && i % 32 < 30 ? 7.f : -1.f));
    status = cudaFree(output);
    assert(status == cudaSuccess);
}
