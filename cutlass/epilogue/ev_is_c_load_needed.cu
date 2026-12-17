/* demo-meta
{
  "id": "cutlass.epilogue.ev_is_c_load_needed",
  "learned": false,
  "title": "is_C_load_needed · 判断尾处理是否需要源矩阵 C",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "is_C_load_needed": "判断尾处理是否需要源矩阵 C"
  },
  "knowledge_points": [
    "用同一访客的 float 与 void 实例对比, 验证 C 存在时返回真、缺省时返回假."
  ],
  "prerequisites": [
    "cutlass.epilogue.src_fetch"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;

__global__ void verify() {
    fusion::Sm90SrcFetch<float> enabled;
    fusion::Sm90SrcFetch<void> disabled;
    assert(enabled.is_C_load_needed());
    assert(!disabled.is_C_load_needed());
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
