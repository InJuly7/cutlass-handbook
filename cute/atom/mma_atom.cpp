/* demo-meta
{
  "id": "cute.atom.mma_atom",
  "learned": false,
  "title": "MMA_Atom - 把乘加操作封装为原子",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "MMA_Atom": "把单条乘加操作封装为基本单元"
  },
  "knowledge_points": [
    "直接传入乘加操作和先实例化 MMA_Traits 都能生成乘加原子. 直接传操作的类型继承显式 traits 版本."
  ],
  "prerequisites": [
    "cute.atom.mma_traits"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>

int main() {
    using namespace cute;
    using Op = SM80_16x8x16_F16F16F16F16_TN;
    using Direct = MMA_Atom<Op>;
    using Explicit = MMA_Atom<MMA_Traits<Op>>;
    static_assert(std::is_base_of_v<Explicit, Direct>);
}
