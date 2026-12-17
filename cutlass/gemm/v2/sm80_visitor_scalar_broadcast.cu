/* demo-meta
{
  "id": "cutlass.gemm.v2.sm80_visitor_scalar_broadcast",
  "learned": false,
  "title": "VisitorScalarBroadcast · 向尾处理片段广播按批次选择的标量",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VisitorScalarBroadcast": "向尾处理片段广播按批次选择的标量"
  },
  "knowledge_points": [
    "对同一个 warp 分别读取两个批次的标量，核对每 lane 的四个元素都使用该批次值。"
  ],
  "prerequisites": [
    "cutlass.numeric.array",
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

using Node = visits::VisitorScalarBroadcast<float, cute::Stride<cute::_0, cute::_0, cute::_1>>;

__global__ void broadcast(const float* scalars, float* result) {
    int lane = threadIdx.x;
    Node::Params params{{-3.f}, {scalars}, {}};
    Node::SharedStorage storage;
    Node node(params, storage);
    cutlass::Array<float, 4> accumulator{};
    for (int batch = 0; batch < 2; ++batch) {
        auto callbacks = node.get_callbacks({0, 0, batch}, lane, cute::make_shape(32, 32, 2));
        auto fragment = callbacks.visit(0, 0, 0, 0, accumulator);
        for (int i = 0; i < 4; ++i) result[batch * 128 + lane * 4 + i] = fragment[i];
    }
}

int main() {
    float* values;
    auto status = cudaMallocManaged(&values, 258 * sizeof(float));
    assert(status == cudaSuccess);
    values[0] = 5.f;
    values[1] = 11.f;
    broadcast<<<1, 32>>>(values, values + 2);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 256; ++i) assert(values[2 + i] == values[i / 128]);
    status = cudaFree(values);
    assert(status == cudaSuccess);
}
