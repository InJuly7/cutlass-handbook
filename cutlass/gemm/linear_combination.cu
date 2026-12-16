/* demo-meta
{
  "id": "cutlass.gemm.linear_combination",
  "learned": false,
  "title": "LinearCombination · 每次处理的元素数",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "LinearCombination": "描述按缩放系数组合累加值与旧输出的尾处理操作"
  },
  "knowledge_points": [
    "模板中的 8 指定一次处理 8 个半精度输出."
  ],
  "prerequisites": [
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cassert>
#include <new>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/util/device_memory.h>

using namespace cutlass;
using namespace cutlass::gemm;
using H = half_t;
using End = epilogue::thread::LinearCombination<H, 8, float, float>;

int main() {
    static_assert(End::kCount == 8);
}
