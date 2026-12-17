/* demo-meta
{
  "id": "cute.gmma.tiled_mma_frg_type_b",
  "learned": false,
  "title": "TiledMMA::FrgTypeB · 检查 Hopper B 片段的存储形式",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "TiledMMA::FrgTypeB": "检查 Hopper B 片段的存储形式"
  },
  "knowledge_points": [
    "Hopper GMMA 的 SS 与 RS 都通过描述符读取 B，改变 A 的来源不会改变 B 的片段类型。"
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
        static_assert(std::is_base_of_v<GMMA::DescriptorIterator, TiledMMA::FrgTypeB>);
    }
    {
        using TiledMMA = decltype(make_tiled_mma(MMA_Atom<Register>{}));
        static_assert(std::is_base_of_v<GMMA::DescriptorIterator, TiledMMA::FrgTypeB>);
    }
}
