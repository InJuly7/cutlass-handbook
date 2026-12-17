/* demo-meta
{
  "id": "cutlass.gemm.op_class_simt",
  "learned": false,
  "title": "OpClassSimt · 为经典 GEMM 选择 SIMT 路径",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OpClassSimt": "为经典 GEMM 选择 SIMT 路径"
  },
  "knowledge_points": [
    "向同一个设备 GEMM 模板传入 SIMT 及 TensorOp 标签，分别核对输出的运算类别和默认指令分块。"
  ],
  "prerequisites": [
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.sm80",
    "cute.tensor.tensor",
    "cutlass.gemm.device_gemm",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/device/gemm.h>

int main() {
    using Row = cutlass::layout::RowMajor;
    using Simt = cutlass::gemm::device::Gemm<float, Row, float, Row, float, Row, float,
                                           cutlass::arch::OpClassSimt, cutlass::arch::Sm80>;
    using Half = cutlass::half_t;
    using Tensor = cutlass::gemm::device::Gemm<Half, Row, Half, Row, float, Row, float,
                                             cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80>;
    static_assert(std::is_same_v<Simt::OperatorClass, cutlass::arch::OpClassSimt>);
    static_assert(Simt::InstructionShape::kM == 1 && Simt::InstructionShape::kN == 1);
    static_assert(Tensor::InstructionShape::kM == 16 && Tensor::InstructionShape::kN == 8);
}
