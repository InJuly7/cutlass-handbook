/* demo-meta
{
  "id": "cute.arch.descriptor_iterator",
  "learned": false,
  "title": "cute::SM90::GMMA::DescriptorIterator - 移动 Hopper GMMA 共享操作数描述符",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::SM90::GMMA::DescriptorIterator": "解引用得到硬件描述符. 偏移沿其低 32 位表示递增."
  },
  "knowledge_points": [
    "对同一个起点描述符做两次位置计算, 核对地址单位为 16 字节且高位的步长字段保持一致."
  ],
  "prerequisites": [
    "cute.arch.gmma_descriptor",
    "cute.arch.gmma_descriptor_reg32"
  ]
}
*/
#include <cassert>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

__global__ void probe() {
    cute::GmmaDescriptor descriptor{};
    descriptor.bitfield.start_address_ = 128;
    descriptor.bitfield.stride_byte_offset_ = 64;

    const cute::SM90::GMMA::DescriptorIterator iterator{descriptor};
    const auto original = *iterator;
    const auto shifted = iterator[3];
    assert(original.bitfield.start_address_ == 128);
    assert((shifted.bitfield.start_address_ - original.bitfield.start_address_) * 16 == 48);
    assert(shifted.bitfield.stride_byte_offset_ == original.bitfield.stride_byte_offset_);
    assert(shifted.reg32_[1] == original.reg32_[1]);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
