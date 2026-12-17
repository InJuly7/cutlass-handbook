/* demo-meta
{
  "id": "cute.arch.umma_saturate",
  "learned": false,
  "title": "cute::UMMA::Saturate · 指定 UMMA 整数累加的饱和开关",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::UMMA::Saturate": "指定 UMMA 整数累加的饱和开关"
  },
  "knowledge_points": [
    "核对 False 和 True 的两个编码. 整数累加描述符使用该位表示饱和模式."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    static_assert(static_cast<unsigned>(cute::UMMA::Saturate::False) == 0);
    static_assert(static_cast<unsigned>(cute::UMMA::Saturate::True) == 1);
}
