/* demo-meta
{
  "id": "cute.arch.umma_smem_descriptor",
  "learned": false,
  "title": "SmemDescriptor · 描述 UMMA 共享内存矩阵",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "SmemDescriptor": "描述 UMMA 共享内存矩阵"
  },
  "knowledge_points": [
    "检查 64 位描述符的 16 字节地址单位、两个步长字段以及最高 3 位的布局编码."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/arch/mma_sm100_desc.hpp>

int main() {
    using namespace cute::UMMA;
    SmemDescriptor d{};
    d.start_address_ = 0x120 / 16;
    d.leading_byte_offset_ = 0x40 / 16;
    d.stride_byte_offset_ = 0x200 / 16;
    d.layout_type_ = 2;
    assert(static_cast<uint64_t>(d) == 0x4000002000040012ULL);
}
