/* demo-meta
{
  "id": "cute.algorithm.auto_vector",
  "learned": false,
  "title": "AutoVectorizingCopyWithAssumedAlignment - 声明复制可利用的对齐",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "AutoVectorizingCopyWithAssumedAlignment": "将对齐假设按位传给复制算法, 让它在布局允许时选择向量访问. 调用者保证实际地址对齐."
  },
  "knowledge_points": [
    "两个数组都按 16 字节对齐. 128 表示位数, 验证 8 个元素的复制结果, 不推断实际指令宽度."
  ],
  "prerequisites": [
    "cute.algorithm.copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    alignas(16) int src[] = {0,1,2,3,4,5,6,7};
    alignas(16) int dst[8]{};
    auto x = make_tensor(src + 0, make_shape(_8{}));
    auto y = make_tensor(dst + 0, make_shape(_8{}));
    copy(AutoVectorizingCopyWithAssumedAlignment<128>{}, x, y);
    for (int i = 0; i < 8; ++i) assert(dst[i] == src[i]);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
