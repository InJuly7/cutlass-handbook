/* demo-meta
{
  "id": "cute.arch.make_runtime_instr_desc",
  "learned": false,
  "title": "make_runtime_instr_desc · 将指令配置放入运行时操作数",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_runtime_instr_desc": "将指令配置放入运行时操作数"
  },
  "knowledge_points": [
    "密集指令的 32 位配置放入 uint64_t 高半部, 低半部为零."
  ],
  "prerequisites": [
    "cute.arch.make_instr_desc"
  ]
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    auto d = make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float,
                             64, 64, cute::UMMA::Major::K, cute::UMMA::Major::K>();
    auto runtime = make_runtime_instr_desc(d);
    assert(uint32_t(runtime >> 32) == static_cast<uint32_t>(d));
    assert(uint32_t(runtime) == 0);
}
