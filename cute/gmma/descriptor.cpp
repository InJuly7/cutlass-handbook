/* demo-meta
{
  "id": "cute.gmma.descriptor",
  "learned": false,
  "title": "解读 K 连续的共享内存描述符",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "host",
  "tags": [
    "DeepGEMM",
    "descriptor"
  ],
  "knowledge_points": [
    "GmmaDescriptor 的起点和步长以 16 字节为单位",
    "B128 布局下 8 行 FP8 数据共 1024 字节, 编码步长为 64"
  ],
  "prerequisites": [
    "cute.gmma.fp8",
    "cutlass.pipeline.bytes"
  ],
  "references": [
    "https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/mma/sm90.cuh#L194-L209",
    "https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/mma/sm90.cuh#L245-L259"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cutlass/float8.h>

int main() {
    using Format = cute::SM90::GMMA::LayoutType;
    // 模拟已经转换为共享内存空间的字节地址, 不传入主机指针.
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
