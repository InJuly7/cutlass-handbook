/* demo-meta
{
  "id": "cute.arch.umma_instr_descriptor_block_scaled",
  "learned": false,
  "title": "InstrDescriptorBlockScaled · 存放含缩放因子配置的 UMMA 指令描述符",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "InstrDescriptorBlockScaled": "存放含缩放因子配置的 UMMA 指令描述符"
  },
  "knowledge_points": [
    "分别设置 A 和 B 缩放因子 ID 及缩放格式, 检查它们各占独立的位域."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    InstrDescriptorBlockScaled d{};
    d.a_sf_id_ = 2;
    d.b_sf_id_ = 3;
    d.scale_format_ = 1;
    assert(static_cast<uint32_t>(d) == 0x40800030u);
}
