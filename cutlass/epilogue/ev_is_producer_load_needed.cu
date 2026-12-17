/* demo-meta
{
  "id": "cutlass.epilogue.ev_is_producer_load_needed",
  "learned": false,
  "title": "is_producer_load_needed · 判断访客是否需要生产者加载阶段",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "is_producer_load_needed": "判断访客是否需要生产者加载阶段"
  },
  "knowledge_points": [
    "对比仅使用累加器的叶节点和读取 C 的叶节点. 源矩阵缺省时也无需生产者加载."
  ],
  "prerequisites": [
    "cutlass.epilogue.acc_fetch",
    "cutlass.epilogue.ev_is_c_load_needed"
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
    fusion::Sm90AccFetch acc;
    fusion::Sm90SrcFetch<float> source;
    fusion::Sm90SrcFetch<void> absent;
    assert(!acc.is_producer_load_needed());
    assert(source.is_producer_load_needed());
    assert(!absent.is_producer_load_needed());
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
