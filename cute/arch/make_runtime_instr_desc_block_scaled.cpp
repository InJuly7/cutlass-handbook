/* demo-meta
{
  "id": "cute.arch.make_runtime_instr_desc_block_scaled",
  "learned": false,
  "title": "make_runtime_instr_desc_block_scaled · 从缩放 TMEM 地址补入运行时缩放 ID",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_runtime_instr_desc_block_scaled": "从缩放 TMEM 地址补入运行时缩放 ID"
  },
  "knowledge_points": [
    "构造最高两位不同的两个缩放地址, 验证 A 与 B 的 ID 写入各自位域, 其余配置保留."
  ],
  "prerequisites": [
    "cute.arch.make_instr_desc_block_scaled"
  ]
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    auto d = make_instr_desc_block_scaled<cutlass::float_e2m1_t, cutlass::float_e2m1_t,
        float, cutlass::float_ue8m0_t, 128, 128, cute::UMMA::Major::K, cute::UMMA::Major::K>();
    auto packed = make_runtime_instr_desc_block_scaled(d, 0x80000123u, 0x40000321u);
    auto high = uint32_t(packed >> 32);
    assert(((high >> 29) & 3u) == 2 && ((high >> 4) & 3u) == 1);
    assert((high & ~(0x60000030u)) == static_cast<uint32_t>(d) && uint32_t(packed) == 0);
}
