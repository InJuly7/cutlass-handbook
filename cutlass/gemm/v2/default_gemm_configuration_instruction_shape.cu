/* demo-meta
{
  "id": "cutlass.gemm.v2.default_gemm_configuration_instruction_shape",
  "learned": false,
  "title": "DefaultGemmConfiguration::InstructionShape · 读取默认配置的单条乘加指令的 MNK 分块",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "DefaultGemmConfiguration::InstructionShape": "读取默认配置的单条乘加指令的 MNK 分块"
  },
  "knowledge_points": [
    "核对 SM80 SIMT FP32 与 TensorOp FP16 的实际默认形状。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_gemm_configuration",
    "cutlass.gemm.op_class_simt",
    "cutlass.gemm.gemm_shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/device/default_gemm_configuration.h>
using namespace cutlass;
namespace G=cutlass::gemm;
using SimtConfig=G::device::DefaultGemmConfiguration<arch::OpClassSimt,arch::Sm80,float,float,float,float>;
using HalfConfig=G::device::DefaultGemmConfiguration<arch::OpClassTensorOp,arch::Sm80,half_t,half_t,float,float>;
int main() {
    using DefaultGemmConfiguration=SimtConfig;
    static_assert(std::is_same_v<typename DefaultGemmConfiguration::InstructionShape,G::GemmShape<1,1,1>>);
    static_assert(std::is_same_v<typename HalfConfig::InstructionShape,G::GemmShape<16,8,16>>);
}
