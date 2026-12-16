/* demo-meta
{
  "id": "cute.arch.cp_async_load",
  "learned": false,
  "title": "SM80_CP_ASYNC_CACHEALWAYS · 异步复制的访问宽度",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "SM80_CP_ASYNC_CACHEALWAYS": "发起全局到共享内存的异步复制"
  },
  "knowledge_points": [
    "int4 作为访问类型时, 一次搬运 16 字节. 这里只核对指令类型, 提交与等待见组合实验."
  ],
  "prerequisites": [
    "cute.atom.d_registers",
    "cute.arch.s_registers"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using Load = SM80_CP_ASYNC_CACHEALWAYS<int4>;
    static_assert(sizeof(Load::SRegisters) == 16);
    static_assert(sizeof(Load::DRegisters) == 16);
}
