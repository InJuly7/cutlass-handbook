/* demo-meta
{
  "id": "cute.arch.gmma_descriptor_reg32",
  "learned": false,
  "title": "GmmaDescriptor::reg32_ - 访问 GMMA 描述符的低高 32 位",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GmmaDescriptor::reg32_": "访问 GMMA 描述符的低高 32 位"
  },
  "knowledge_points": [
    "把 64 位描述符拆成两个 32 位字, 修改低字中的共享地址偏移, 验证高字和布局类型保持不变."
  ],
  "prerequisites": [
    "cute.arch.gmma_descriptor"
  ]
}
*/
#include <cassert>
#include <cstdint>
#include <type_traits>
#include <cute/arch/mma_sm90_desc.hpp>

__global__ void probe() {
    using GmmaDescriptor = cute::GmmaDescriptor;
    static_assert(std::extent_v<decltype(GmmaDescriptor::reg32_)> == 2);
    GmmaDescriptor desc;
    desc.bitfield.start_address_ = 2;
    desc.bitfield.stride_byte_offset_ = 128;
    desc.bitfield.layout_type_ = 1;
    assert(desc.reg32_[0] == 2);
    const uint32_t high = desc.reg32_[1];
    assert(high == 0x40000080u);
    desc.reg32_[0] += 4;
    assert(desc.bitfield.start_address_ == 6);
    assert(desc.reg32_[1] == high && desc.bitfield.layout_type_ == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
