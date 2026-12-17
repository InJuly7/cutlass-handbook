/* demo-meta
{
  "id": "cute.arch.umma_major",
  "learned": false,
  "title": "cute::UMMA::Major · 选择 UMMA 操作数的连续轴",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "cute::UMMA::Major": "为共享内存矩阵描述符区分沿 K 连续与沿非归约轴连续。"
  },
  "knowledge_points": [
    "核对 K 和 MN 两个方向的不同描述符编码。"
  ],
  "prerequisites": []
}
*/
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using Major = cute::UMMA::Major;
    static_assert(Major::K != Major::MN);
}
