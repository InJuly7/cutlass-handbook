/* demo-meta
{
  "id": "cute.arch.gmma_descriptor",
  "learned": false,
  "title": "GmmaDescriptor - 字节偏移的编码单位",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GmmaDescriptor": "编码共享内存操作数的起点, 步长和排列方式"
  },
  "knowledge_points": [
    "GmmaDescriptor 的起点和步长以 16 字节为单位",
    "B128 布局下 8 行 FP8 数据共 1024 字节, 编码步长为 64"
  ],
  "prerequisites": [
    "cute.arch.float_e4m3",
    "cute.arch.layout_k_sw128",
    "cute.arch.layout_type"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cutlass/float8.h>

__global__ void probe() {
    using Format = cute::SM90::GMMA::LayoutType;
    constexpr unsigned start = 2048;
    constexpr unsigned stride = 8 * 128 * sizeof(cutlass::float_e4m3_t);
    static_assert(start % 16 == 0 && stride % 16 == 0);
    cute::GmmaDescriptor desc;
    desc.bitfield.start_address_ = start / 16;
    desc.bitfield.leading_byte_offset_ = 0;
    desc.bitfield.stride_byte_offset_ = stride / 16;
    desc.bitfield.base_offset_ = 0;
    desc.bitfield.layout_type_ = static_cast<unsigned>(Format::B128);
    assert(desc.bitfield.start_address_ == 128);
    assert(desc.bitfield.stride_byte_offset_ == 64);
    assert(desc.bitfield.layout_type_ == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
