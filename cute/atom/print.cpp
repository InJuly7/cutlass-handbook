/* demo-meta
{
  "id": "cute.atom.print",
  "learned": false,
  "title": "print · 查看乘加布局",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "print": "输出对象的结构信息. 对 TiledMMA 可查看线程布局、覆盖描述和指令形状."
  },
  "knowledge_points": [
    "输出中的 ThrLayoutVMNK 包含 32 个线程, 指令形状为 16×8×16. 不执行乘加."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    print(mma);
    static_assert(size(mma) == 32);
}
