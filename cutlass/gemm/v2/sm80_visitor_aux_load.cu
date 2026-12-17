/* demo-meta
{
  "id": "cutlass.gemm.v2.sm80_visitor_aux_load",
  "learned": false,
  "title": "VisitorAuxLoad · 由尾处理线程图按步载入辅助矩阵片段",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VisitorAuxLoad": "由尾处理线程图按步载入辅助矩阵片段"
  },
  "knowledge_points": [
    "以 40 元素行跨距读一个 32×32 辅助矩阵，逐 lane 核对首个四元片段的行列坐标和值。"
  ],
  "prerequisites": [
    "cutlass.numeric.array",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.v2.output_tile_thread_layout",
    "cute.layout.stride_type",
    "cute.layout.make_shape",
    "cutlass.epilogue.ev_visit"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cstdint>
#include <cute/tensor.hpp>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

namespace visits = cutlass::epilogue::threadblock;

using Tile = cutlass::gemm::GemmShape<32, 32, 32>;
using Mapping = visits::OutputTileThreadLayout<Tile, Tile, float, 4, 1>;

using Node = visits::VisitorAuxLoad<Mapping, float, cute::Stride<int64_t, cute::_1, int64_t>>;

__global__ void load_aux(float* auxiliary, int* success) {
    int lane = threadIdx.x;
    Node::Params params{auxiliary, 0.f, {40, cute::_1{}, 1280}};
    Node::SharedStorage storage;
    Node node(params, storage);
    auto callbacks = node.get_callbacks({0, 0, 0}, lane, cute::make_shape(32, 32, 1));
    callbacks.begin_step(0);
    cutlass::Array<float, 4> accumulator{};
    auto fragment = callbacks.visit(0, 0, 0, 0, accumulator);
    auto offset = Mapping::initial_offset(lane);
    bool match = true;
    for (int i = 0; i < 4; ++i) match &= fragment[i] == float(100 * offset.row() + offset.column() + i);
    success[lane] = match;
}

int main() {
    float* auxiliary;
    int* success;
    auto status = cudaMallocManaged(&auxiliary, 1280 * sizeof(float));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&success, 32 * sizeof(int));
    assert(status == cudaSuccess);
    for (int i = 0; i < 1280; ++i) auxiliary[i] = float(100 * (i / 40) + i % 40);
    load_aux<<<1, 32>>>(auxiliary, success);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) assert(success[lane] == 1);
    status = cudaFree(success);
    assert(status == cudaSuccess);
    status = cudaFree(auxiliary);
    assert(status == cudaSuccess);
}
