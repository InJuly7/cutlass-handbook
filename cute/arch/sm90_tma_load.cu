/* demo-meta
{
  "id": "cute.arch.sm90_tma_load",
  "learned": false,
  "title": "SM90_TMA_LOAD · TMA 读入",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_LOAD": "描述从全局内存读到共享内存的操作"
  },
  "knowledge_points": [
    "这里仅构造操作标签, 不会产生内存传输."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <type_traits>

using namespace cute;

int main() {
    static_assert(std::is_empty_v<SM90_TMA_LOAD>);
}
