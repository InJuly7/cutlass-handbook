/* demo-meta
{
  "id": "cute.arch.sm90_tma_store",
  "learned": false,
  "title": "SM90_TMA_STORE · TMA 写出",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM90_TMA_STORE": "描述从共享内存写回全局内存的操作"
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
    static_assert(std::is_empty_v<SM90_TMA_STORE>);
}
