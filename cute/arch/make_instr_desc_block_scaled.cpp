/* demo-meta
{
  "id": "cute.arch.make_instr_desc_block_scaled",
  "learned": false,
  "title": "make_instr_desc_block_scaled · 构造块缩放 UMMA 指令描述符",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_instr_desc_block_scaled": "构造块缩放 UMMA 指令描述符"
  },
  "knowledge_points": [
    "配置 E2M1 数据和 E8M0 缩放因子. 核对格式、形状与初始缩放 ID."
  ],
  "prerequisites": [
    "cute.arch.umma_instr_descriptor_block_scaled",
    "cute.arch.umma_major",
    "cutlass.numeric.float_e2m1_t",
    "cutlass.numeric.float_ue8m0_t"
  ]
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    auto d = make_instr_desc_block_scaled<cutlass::float_e2m1_t, cutlass::float_e2m1_t,
        float, cutlass::float_ue8m0_t, 128, 128, cute::UMMA::Major::K, cute::UMMA::Major::K>();
    assert(d.a_format_ == 1 && d.b_format_ == 1 && d.scale_format_ == 1);
    assert(d.m_dim_ == 8 && d.n_dim_ == 16 && d.a_sf_id_ == 0 && d.b_sf_id_ == 0);
}
