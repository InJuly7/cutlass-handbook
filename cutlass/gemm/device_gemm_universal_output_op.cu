/* demo-meta
{
  "id": "cutlass.gemm.device_gemm_universal_output_op",
  "learned": false,
  "title": "GemmUniversal::EpilogueOutputOp · 从设备接口取得输出算子",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GemmUniversal::EpilogueOutputOp": "从设备接口取得输出算子"
  },
  "knowledge_points": [
    "设备包装器公开其尾处理类型。这组 FP32 SIMT 参数使用每次计算一个元素的线性组合。"
  ],
  "prerequisites": [
    "cutlass.gemm.gemm_universal",
    "cutlass.gemm.linear_combination"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm_universal.h>
#include <cutlass/util/device_memory.h>

using Row = cutlass::layout::RowMajor;
using GemmUniversal = cutlass::gemm::device::GemmUniversal<float, Row, float, Row, float, Row>;

int main() {
    using Selected = GemmUniversal::EpilogueOutputOp;
    static_assert(std::is_same_v<Selected, cutlass::epilogue::thread::LinearCombination<float, 1, float, float>>);
}
