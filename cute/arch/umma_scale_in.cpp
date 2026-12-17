/* demo-meta
{
  "id": "cute.arch.umma_scale_in",
  "learned": false,
  "title": "cute::UMMA::ScaleIn · 指定 UMMA 输入的正负号",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::UMMA::ScaleIn": "指定 UMMA 输入的正负号"
  },
  "knowledge_points": [
    "核对 One 和 Neg 的编码, 供构造指令描述符时分别选择 A 和 B 的乘数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    static_assert(static_cast<unsigned>(cute::UMMA::ScaleIn::One) == 0);
    static_assert(static_cast<unsigned>(cute::UMMA::ScaleIn::Neg) == 1);
}
