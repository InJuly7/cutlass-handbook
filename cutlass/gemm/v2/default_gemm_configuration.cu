/* demo-meta
{
  "id": "cutlass.gemm.v2.default_gemm_configuration",
  "learned": false,
  "title": "DefaultGemmConfiguration · 读取架构和类型对应的默认分块",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmConfiguration": "读取架构和类型对应的默认分块"
  },
  "knowledge_points": [
    "SM80 的 FP16 tensor-op GEMM 选择向量对齐和线程块形状。检查对齐能容纳半精度向量，且 K tile 能整除指令的 K。"
  ],
  "prerequisites": [
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.sm80",
    "cutlass.numeric.half_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/default_gemm_configuration.h>

int main() {
    using Config = cutlass::gemm::device::DefaultGemmConfiguration<cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80,cutlass::half_t,cutlass::half_t,float,float>;
    static_assert(Config::kAlignmentA==8 && Config::kAlignmentB==8);
    static_assert(Config::ThreadblockShape::kK % Config::InstructionShape::kK == 0);
}
