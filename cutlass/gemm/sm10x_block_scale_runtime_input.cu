/* demo-meta
{
  "id": "cutlass.gemm.sm10x_block_scale_runtime_input",
  "learned": false,
  "title": "sm10x_block_scale_runtime_input_t · 选择运行期块缩放格式类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "sm10x_block_scale_runtime_input_t": "按输入元素类型和运行期格式标志公开硬件数据格式参数类型。"
  },
  "knowledge_points": [
    "运行期格式开启时，E4M3 选择 MXF8F6F4Format，E2M1 选择 MXF4Format。",
    "关闭运行期格式时，两种元素类型均得到 void*。"
  ],
  "prerequisites": [
    "cute.arch.float_e4m3",
    "cutlass.numeric.float_e2m1_t"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>

#include <cutlass/numeric_types.h>
#include <cutlass/detail/collective.hpp>

using cutlass::gemm::collective::detail::sm10x_block_scale_runtime_input_t;

int main() {
    using Fp8 = cutlass::float_e4m3_t;
    using Fp4 = cutlass::float_e2m1_t;
    using Runtime8 = sm10x_block_scale_runtime_input_t<Fp8, true>::Type;
    using Runtime4 = sm10x_block_scale_runtime_input_t<Fp4, true>::Type;
    static_assert(std::is_same_v<Runtime8, cute::UMMA::MXF8F6F4Format>);
    static_assert(std::is_same_v<Runtime4, cute::UMMA::MXF4Format>);
    static_assert(std::is_same_v<sm10x_block_scale_runtime_input_t<Fp8, false>::Type, void*>);
    static_assert(std::is_same_v<sm10x_block_scale_runtime_input_t<Fp4, false>::Type, void*>);
}
