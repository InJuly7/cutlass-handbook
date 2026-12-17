/* demo-meta
{
  "id": "cute.arch.umma_instr_descriptor",
  "learned": false,
  "title": "InstrDescriptor · 存放 UMMA 指令的 32 位配置",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "InstrDescriptor": "存放 UMMA 指令的 32 位配置"
  },
  "knowledge_points": [
    "设置 M、N 和输出格式字段, 核对它们落在 32 位指令配置的指定位置."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    InstrDescriptor d{};
    d.c_format_ = 1;
    d.m_dim_ = 64 / 16;
    d.n_dim_ = 128 / 8;
    assert(static_cast<uint32_t>(d) == 0x04200010u);
}
