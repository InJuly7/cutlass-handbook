/* demo-meta
{
  "id": "cute.gmma.tiled_mma_frg_type_a",
  "learned": false,
  "title": "TiledMMA::FrgTypeA · 检查 Hopper A 片段的存储形式",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::FrgTypeA": "检查 Hopper A 片段的存储形式"
  },
  "knowledge_points": [
    "SS 的 A 是共享内存描述符，RS 的 A 保存寄存器元素。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.gmma.mma_64x16x16_f32f16f16_ss",
    "cute.gmma.mma_64x16x16_f32f16f16_rs",
    "cute.arch.descriptor_iterator",
    "cute.atom.tiled_mma"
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
        static_assert(std::is_base_of_v<GMMA::DescriptorIterator, TiledMMA::FrgTypeA>);
    }
    {
        using TiledMMA = decltype(make_tiled_mma(MMA_Atom<Register>{}));
        static_assert(!std::is_base_of_v<GMMA::DescriptorIterator, TiledMMA::FrgTypeA>);
    }
}
