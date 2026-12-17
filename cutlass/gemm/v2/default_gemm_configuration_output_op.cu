/* demo-meta
{
  "id": "cutlass.gemm.v2.default_gemm_configuration_output_op",
  "learned": false,
  "title": "DefaultGemmConfiguration::EpilogueOutputOp · 读取架构的默认输出算子",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmConfiguration::EpilogueOutputOp": "读取架构的默认输出算子"
  },
  "knowledge_points": [
    "SM80 FP16 TensorOp 且输出为 FP32 时，默认输出算子每次处理四个元素，使用 FP32 累加并计算缩放。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_configuration",
    "cutlass.gemm.linear_combination"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/device/default_gemm_configuration.h>

int main() {
    using DefaultGemmConfiguration = cutlass::gemm::device::DefaultGemmConfiguration<
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::half_t, cutlass::half_t, float, float>;
    using Selected = DefaultGemmConfiguration::EpilogueOutputOp;
    using Expected = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
    static_assert(std::is_same_v<Selected, Expected>);
}
