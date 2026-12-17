/* demo-meta
{
  "id": "cute.arch.make_instr_desc",
  "learned": false,
  "title": "make_instr_desc · 构造普通 UMMA 指令描述符",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_instr_desc": "构造普通 UMMA 指令描述符"
  },
  "knowledge_points": [
    "从 BF16 输入、FP32 输出、64×128 指令形状及两个输入主轴生成配置, 逐项核对位域."
  ],
  "prerequisites": [
    "cute.arch.umma_instr_descriptor",
    "cute.arch.umma_major",
    "cutlass.numeric.bf16"
  ]
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    auto d = make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float,
                             64, 128, cute::UMMA::Major::K, cute::UMMA::Major::MN>();
    assert(d.a_format_ == 1 && d.b_format_ == 1 && d.c_format_ == 1);
    assert(d.m_dim_ == 4 && d.n_dim_ == 16 && d.a_major_ == 0 && d.b_major_ == 1);
}
