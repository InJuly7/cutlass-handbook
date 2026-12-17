/* demo-meta
{
  "id": "cutlass.gemm.is_sm100_mma_f8f6f4",
  "learned": false,
  "title": "is_sm100_mma_f8f6f4 · 识别 SM100 的 F8/F6/F4 MMA",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "is_sm100_mma_f8f6f4": "根据 MMA 归约轴长度和两个输入元素类型判断是否走 F8/F6/F4 路径。"
  },
  "knowledge_points": [
    "实际 K=32 MMA 和支持的两个输入类型通过检查。替换一个输入类型为 FP16，或单独将归约轴改为 16，均返回 false。"
  ],
  "prerequisites": [
    "cute.arch.sm100_mma_f8f6f4_ss",
    "cute.arch.float_e4m3",
    "cute.atom.make_tiled_mma",
    "cutlass.numeric.half_t",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cutlass/detail/collective.hpp>
#include <cutlass/numeric_types.h>

using cutlass::gemm::collective::detail::is_sm100_mma_f8f6f4;

struct ShapeWithShortK {
    using Shape_MNK = cute::Shape<cute::_16, cute::_8, cute::_16>;
};

int main() {
    using Input = cutlass::float_e4m3_t;
    constexpr auto Major = cute::UMMA::Major::K;
    using Operation = cute::SM100_MMA_F8F6F4_SS<Input, Input, float, 64, 64, Major, Major>;
    using Mma = decltype(cute::make_tiled_mma(Operation{}));
    static_assert(is_sm100_mma_f8f6f4<Mma, Input, Input>());
    static_assert(!is_sm100_mma_f8f6f4<Mma, Input, cutlass::half_t>());
    static_assert(!is_sm100_mma_f8f6f4<ShapeWithShortK, Input, Input>());
}
