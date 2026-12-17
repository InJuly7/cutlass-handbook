/* demo-meta
{
  "id": "cutlass.gemm.v2.sm80_visitor_compute",
  "learned": false,
  "title": "VisitorCompute · 用可配置的逐元素函数合并尾处理片段",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VisitorCompute": "用可配置的逐元素函数合并尾处理片段"
  },
  "knowledge_points": [
    "将整数及半精度输入转换为 FP32，做加法后再转回 FP16，对一个 warp 的 128 个输出逐项核对。"
  ],
  "prerequisites": [
    "cutlass.numeric.array",
    "cutlass.epilogue.round_style",
    "cutlass.numeric.half_t",
    "cute.layout.make_shape",
    "cutlass.epilogue.plus",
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

using Node = visits::VisitorCompute<cutlass::plus, cutlass::half_t, float,
                                    cutlass::FloatRoundStyle::round_to_nearest>;

__global__ void check_fragments(float* values) {
    int lane = threadIdx.x;
    Node node;
    auto callbacks = node.get_callbacks({0, 0, 0}, lane, cute::make_shape(32, 32, 1));
    cutlass::Array<float, 4> accumulator{};
    cutlass::Array<int, 4> first{lane, lane + 1, lane + 2, lane + 3};
    using Half = cutlass::half_t;
    cutlass::Array<Half, 4> second{};
    for (int i = 0; i < 4; ++i) second[i] = Half(float(i) + 0.5f);
    auto result = callbacks.visit(0, 0, 0, 0, accumulator, first, second);
    for (int i = 0; i < 4; ++i) values[lane * 4 + i] = float(result[i]);
}

int main() {
    float* values;
    auto status = cudaMallocManaged(&values, 128 * sizeof(float));
    assert(status == cudaSuccess);
    check_fragments<<<1, 32>>>(values);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int i = 0; i < 128; ++i) assert(values[i] == float(i / 4 + 2 * (i % 4)) + 0.5f);
    status = cudaFree(values);
    assert(status == cudaSuccess);
}
