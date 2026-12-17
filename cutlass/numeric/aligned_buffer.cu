/* demo-meta
{
  "id": "cutlass.numeric.aligned_buffer",
  "learned": false,
  "title": "AlignedBuffer · 保留静态容量和起始地址对齐",
  "standard": "c++17",
  "section": "cutlass/numeric",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "AlignedBuffer": "以指定字节对齐保存固定数量的元素，按逻辑元素位宽计算所占存储。"
  },
  "knowledge_points": [
    "核对默认和显式对齐，并验证 5 个 4 位元素需要 3 字节的逻辑存储。"
  ],
  "prerequisites": [
    "cutlass.numeric.uint4"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <cutlass/aligned_buffer.h>
#include <cutlass/integer_subbyte.h>

int main() {
    using Default = cutlass::AlignedBuffer<int, 5>;
    using Packed = cutlass::AlignedBuffer<cutlass::uint4b_t, 5, 32>;
    static_assert(alignof(Default) == 16);
    static_assert(alignof(Packed) == 32);
    static_assert(Packed::kCount == 5 && Packed::kBytes == 3);

    Packed buffer;
    assert(reinterpret_cast<std::uintptr_t>(buffer.raw_data()) % alignof(Packed) == 0);
}
