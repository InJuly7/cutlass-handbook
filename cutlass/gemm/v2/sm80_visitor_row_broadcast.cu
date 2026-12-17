/* demo-meta
{
  "id": "cutlass.gemm.v2.sm80_visitor_row_broadcast",
  "learned": false,
  "title": "VisitorRowBroadcast · 沿 M 轴广播一个随 N 变化的行向量",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VisitorRowBroadcast": "沿 M 轴广播一个随 N 变化的行向量"
  },
  "knowledge_points": [
    "单 warp 对照各 lane 的列坐标，核对连续四个元素，并验证空指针时用默认值填满片段。"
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

using Node = visits::VisitorRowBroadcast<Mapping, float, cute::Stride<cute::_0, cute::_1, cute::_0>>;

__global__ void broadcast(const float* input, int* success) {
    int lane = threadIdx.x;
    auto offset = Mapping::initial_offset(lane);
    Node::SharedStorage storage;
    cutlass::Array<float, 4> accumulator{};
    Node::Params loaded{input, -7.f, {}};
    Node reader(loaded, storage);
    auto read = reader.get_callbacks({0, 0, 0}, lane, cute::make_shape(32, 32, 1));
    read.begin_epilogue();
    auto fragment = read.visit(0, 0, 0, 0, accumulator);
    Node::Params empty{nullptr, -7.f, {}};
    Node fallback(empty, storage);
    auto fallback_callbacks = fallback.get_callbacks({0, 0, 0}, lane, cute::make_shape(32, 32, 1));
    fallback_callbacks.begin_epilogue();
    auto default_fragment = fallback_callbacks.visit(0, 0, 0, 0, accumulator);
    bool same = true;
    for (int i = 0; i < 4; ++i) same &= fragment[i] == float(offset.column() + i + 3) && default_fragment[i] == -7.f;
    success[lane] = same;
}

int main() {
    float* input;
    int* success;
    auto status = cudaMallocManaged(&input, 32 * sizeof(float));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&success, 32 * sizeof(int));
    assert(status == cudaSuccess);
    for (int i = 0; i < 32; ++i) input[i] = float(i + 3);
    broadcast<<<1, 32>>>(input, success);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) assert(success[lane] == 1);
    status = cudaFree(success);
    assert(status == cudaSuccess);
    status = cudaFree(input);
    assert(status == cudaSuccess);
}
