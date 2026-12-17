/* demo-meta
{
  "id": "cutlass.epilogue.threadblock.shared_load_iterator",
  "learned": false,
  "title": "SharedLoadIterator · 依输出线程映射读取 epilogue 的共享内存片段",
  "standard": "c++17",
  "section": "cutlass/epilogue/threadblock",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SharedLoadIterator": "依输出线程映射读取 epilogue 的共享内存片段"
  },
  "knowledge_points": [
    "将紧凑输出映射所需的共享 tile 写入已知值，逐 lane 比较片段在共享内存中的坐标和值。"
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
#include <cutlass/epilogue/threadblock/shared_load_iterator.h>

using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Row = cutlass::layout::RowMajor;
using Mapping = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, Tile, float, 2, 1>;

using Compact = Mapping::CompactedThreadMap;
using Iterator = cutlass::epilogue::threadblock::SharedLoadIterator<Compact, float>;

__global__ void gather(int* result) {
    alignas(16) __shared__ float tile[1024];
    int lane = threadIdx.x;
    for (int i = lane; i < 1024; i += 32) tile[i] = float(i + 11);
    __syncwarp();
    Iterator iterator({tile, Row(32)}, lane);
    Iterator::Fragment fragment{};
    iterator.load(fragment);
    auto start = Compact::initial_offset(lane);
    bool match = true;
    int index = 0;
    for (int cluster = 0; cluster < Compact::Iterations::kCluster; ++cluster) {
        for (int group = 0; group < Compact::Iterations::kGroup; ++group) {
            for (int row = 0; row < Compact::Iterations::kRow; ++row) {
                int y = start.row() + cluster * Compact::Delta::kCluster +
                        group * Compact::Delta::kGroup + row * Compact::Delta::kRow;
                for (int col = 0; col < Compact::Iterations::kColumn; ++col) {
                    int x = start.column() + col * Compact::Delta::kColumn;
                    for (int item = 0; item < 2; ++item)
                        match &= fragment[index++] == float(32 * y + x + item + 11);
                }
            }
        }
    }
    result[lane] = match;
}

int main() {
    int* result;
    auto status = cudaMallocManaged(&result, 32 * sizeof(int));
    assert(status == cudaSuccess);
    gather<<<1, 32>>>(result);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) assert(result[lane] == 1);
    status = cudaFree(result);
    assert(status == cudaSuccess);
}
