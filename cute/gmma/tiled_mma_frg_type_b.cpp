/* demo-meta
{
  "id": "cute.gmma.tiled_mma_frg_type_b",
  "learned": false,
  "title": "TiledMMA::FrgTypeB · 检查 B 片段的存储形式",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::FrgTypeB": "读取由 MMA traits 决定的 B 片段类型"
  },
  "knowledge_points": [
    "Hopper GMMA 的 SS 与 RS 都通过描述符读取 B，改变 A 的来源不会改变 B 的片段类型。",
    "SM100 SS 与 TS 的 B 继续使用共享内存描述符。SM120 的 E2M1 操作以 uint8_t 保存 B 片段。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.gmma.mma_64x16x16_f32f16f16_ss",
    "cute.gmma.mma_64x16x16_f32f16f16_rs",
    "cute.arch.descriptor_iterator",
    "cute.atom.tiled_mma",
    "cute.arch.umma_major",
    "cute.arch.sm100_mma_f16bf16_ss",
    "cute.arch.sm100_mma_f16bf16_ts",
    "cute.arch.sm120_16x8x32_tn"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Shared = GMMA::MMA_64x16x16_F32F16F16_SS<GMMA::Major::K, GMMA::Major::K>;
    using Register = GMMA::MMA_64x16x16_F32F16F16_RS<GMMA::Major::K, GMMA::Major::K>;
    {
        using TiledMMA = decltype(make_tiled_mma(MMA_Atom<Shared>{}));
        static_assert(std::is_base_of_v<GMMA::DescriptorIterator, TiledMMA::FrgTypeB>);
    }
    {
        using TiledMMA = decltype(make_tiled_mma(MMA_Atom<Register>{}));
        static_assert(std::is_base_of_v<GMMA::DescriptorIterator, TiledMMA::FrgTypeB>);
    }
    {
        using BF16 = cutlass::bfloat16_t;
        using FP4 = cutlass::float_e2m1_t;
        constexpr auto Major = cute::UMMA::Major::K;
        using Smem = SM100_MMA_F16BF16_SS<BF16, BF16, float, 64, 64, Major, Major>;
        using Tmem = SM100_MMA_F16BF16_TS<BF16, BF16, float, 64, 64, Major, Major>;
        using Regs = SM120_16x8x32_TN<FP4, FP4, float>;
        {
            using TiledMMA = decltype(make_tiled_mma(MMA_Atom<Smem>{}));
            static_assert(std::is_base_of_v<UMMA::DescriptorIterator, TiledMMA::FrgTypeB>);
        }
        {
            using TiledMMA = decltype(make_tiled_mma(MMA_Atom<Tmem>{}));
            static_assert(std::is_base_of_v<UMMA::DescriptorIterator, TiledMMA::FrgTypeB>);
        }
        {
            using TiledMMA = decltype(make_tiled_mma(MMA_Atom<Regs>{}));
            static_assert(std::is_same_v<TiledMMA::FrgTypeB, uint8_t>);
        }
    }
}
