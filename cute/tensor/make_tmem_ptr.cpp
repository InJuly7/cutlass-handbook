/* demo-meta
{
  "id": "cute.tensor.make_tmem_ptr",
  "learned": false,
  "title": "make_tmem_ptr · 用字地址构造 TMEM 指针",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "make_tmem_ptr": "把 TMEM 的整数地址解释为指定元素类型的指针. 指针偏移按元素位宽换算成 TMEM 字地址."
  },
  "knowledge_points": [
    "同一起始地址上, 4 个 float 和 8 个 half 的偏移都为 4 个 TMEM 字."
  ],
  "prerequisites": [
    "cute.tensor.raw_pointer_cast",
    "cutlass.numeric.half_t"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    constexpr uint32_t base = 0x00030020;
    auto fp32 = make_tmem_ptr<float>(base);
    auto fp16 = make_tmem_ptr<cutlass::half_t>(base);
    assert(raw_pointer_cast(fp32) == base && raw_pointer_cast(fp16) == base);
    assert(raw_pointer_cast(fp32 + 4) == base + 4);
    assert(raw_pointer_cast(fp16 + 8) == base + 4);
}
