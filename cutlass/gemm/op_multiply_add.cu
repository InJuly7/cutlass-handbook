/* demo-meta
{
  "id": "cutlass.gemm.op_multiply_add",
  "learned": false,
  "title": "OpMultiplyAdd · 指定普通乘加运算类别",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OpMultiplyAdd": "作为编译期标签传给模板, 选择普通乘加形式."
  },
  "knowledge_points": [
    "操作类别可以从设备 GEMM 的公开 Operator 类型取得."
  ],
  "prerequisites": [
    "cutlass.gemm.device_gemm"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/gemm.h>

using namespace cute;

int main() {
    using Col = cutlass::layout::ColumnMajor;
    using Gemm = cutlass::gemm::device::Gemm<float, Col, float, Col, float, Col>;
    static_assert(std::is_same_v<typename Gemm::Operator, cutlass::arch::OpMultiplyAdd>);
}
