/* demo-meta
{
  "id": "cutlass.gemm.device_gemm_output_op",
  "learned": false,
  "title": "Gemm::EpilogueOutputOp · 从设备接口取得输出算子",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "Gemm::EpilogueOutputOp": "从设备接口取得输出算子"
  },
  "knowledge_points": [
    "设备包装器公开其尾处理类型。这组 FP32 SIMT 参数使用每次计算一个元素的线性组合。"
  ],
  "prerequisites": [
    "cutlass.gemm.device_gemm",
    "cutlass.gemm.linear_combination"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cassert>
#include <cutlass/gemm/device/gemm.h>

using Col = cutlass::layout::ColumnMajor;
using Gemm = cutlass::gemm::device::Gemm<float, Col, float, Col, float, Col>;

int main() {
    using Selected = Gemm::EpilogueOutputOp;
    static_assert(std::is_same_v<Selected, cutlass::epilogue::thread::LinearCombination<float, 1, float, float>>);
}
