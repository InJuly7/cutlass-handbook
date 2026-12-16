/* demo-meta
{
  "id": "cute.layout.swizzle",
  "learned": false,
  "title": "用 XOR 重排共享内存地址",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "host",
  "tags": [
    "lei",
    "swizzle"
  ],
  "knowledge_points": [
    "composition 先算布局再变换偏移",
    "Swizzle<2,0,2> 把行号异或到列号, 验证映射无碰撞"
  ],
  "prerequisites": [
    "cute.layout.transpose"
  ],
  "references": [
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L708-L721"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    auto base = make_layout(make_shape(_4{}, _4{}), GenRowMajor{});
    auto layout = composition(Swizzle<2, 0, 2>{}, base);
    bool seen[16]{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            int offset = layout(i, j);
            assert(offset == 4 * i + (i ^ j));
            assert(!seen[offset]);
            seen[offset] = true;
        }
    // 是否减少 bank 冲突还取决于线程访问模式和元素宽度.
}
