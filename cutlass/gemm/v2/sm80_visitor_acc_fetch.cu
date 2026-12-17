/* demo-meta
{
  "id": "cutlass.gemm.v2.sm80_visitor_acc_fetch",
  "learned": false,
  "title": "VisitorAccFetch · 将累加器片段作为尾处理树的输入",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "VisitorAccFetch": "将累加器片段作为尾处理树的输入"
  },
  "knowledge_points": [
    "一个 warp 逐线程构造累加值，用 VisitorAccFetch 的访问回调验证片段原样返回。"
  ],
  "prerequisites": [
    "cutlass.numeric.array",
    "cutlass.epilogue.ev_visit"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/gemm/gemm.h>
#include <cutlass/numeric_conversion.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/threadblock/default_thread_map_tensor_op.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

__global__ void verify() {
    using Op = cutlass::epilogue::threadblock::VisitorAccFetch;
    Op::Callbacks callback;
    const cutlass::Array<float,2> accum{float(threadIdx.x),5.f};
    const auto result=callback.visit(0,0,0,0,accum);
    assert(result[0]==float(threadIdx.x) && result[1]==5.f);
}
int main() {
    verify<<<1,32>>>();
    auto code=cudaDeviceSynchronize();
    assert(code==cudaSuccess);
}
