/* demo-meta
{
  "id": "cute.tensor.recast_ptr",
  "learned": false,
  "title": "recast_ptr · 更换指针所解释的元素类型",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "recast_ptr": "更换指针所解释的元素类型"
  },
  "knowledge_points": [
    "普通指针保留 const，亚字节目标获得按半字节步进的迭代器，GMEM 和 SMEM 包装保留地址空间类型。"
  ],
  "prerequisites": [
    "cutlass.numeric.uint4",
    "cute.tensor.make_gmem_ptr",
    "cute.tensor.make_smem_ptr",
    "cute.tensor.raw_pointer_cast"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cute/pointer.hpp>

int main() {
    const std::uint32_t word = 0x12345678;
    const auto* bytes = cute::recast_ptr<unsigned char>(&word);
    static_assert(std::is_same_v<decltype(bytes), unsigned char const*>);
    assert(static_cast<void const*>(bytes) == static_cast<void const*>(&word));
    assert(cute::recast_ptr<std::uint32_t>(nullptr) == nullptr);

    std::uint8_t packed{};
    auto nibbles = cute::recast_ptr<cutlass::uint4b_t>(&packed);
    *nibbles = cutlass::uint4b_t(3);
    *(nibbles + 1) = cutlass::uint4b_t(12);
    assert(packed == 0xc3);

    auto global = cute::recast_ptr<unsigned char>(cute::make_gmem_ptr(&word));
    auto shared = cute::recast_ptr<unsigned char>(cute::make_smem_ptr(&word));
    static_assert(std::is_same_v<decltype(global), decltype(cute::make_gmem_ptr(bytes))>);
    static_assert(std::is_same_v<decltype(shared), decltype(cute::make_smem_ptr(bytes))>);
    assert(cute::raw_pointer_cast(global) == bytes && cute::raw_pointer_cast(shared) == bytes);
}
