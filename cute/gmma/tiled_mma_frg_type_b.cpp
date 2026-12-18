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
    "Hopper GMMA 的 SS 与 RS 都通过描述符读取 B，改变 A 的来源不会改变 B 的片段类型。"
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.arch.gmma_n8",
    "cute.gmma.rs_tf32",
    "cute.arch.descriptor_iterator",
    "cute.atom.tiled_mma",
    "cute.gmma.shared_operands",
    "cute.gmma.warpgroup_fence_operand",
    "cute.tensor.make_identity_tensor",
    "cute.arch.layout_mn_inter_atom",
    "cute.atom.partition_fragment_a",
    "cutlass.numeric.bf16",
    "cute.layout.size",
    "cute.arch.gmma_fma",
    "cute.atom.a_registers",
    "cute.atom.c_registers",
    "cute.atom.b_registers",
    "cute.atom.d_registers",
    "cutlass.numeric.float_e2m1_t"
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
