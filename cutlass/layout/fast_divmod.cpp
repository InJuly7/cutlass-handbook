/* demo-meta
{
  "id": "cutlass.layout.fast_divmod",
  "learned": false,
  "title": "FastDivmod · 把线性编号拆成商和余数",
  "standard": "c++17",
  "section": "cutlass/layout",
  "kind": "host",
  "lesson": "primitive",
  "primitives": {
    "FastDivmod": "为固定正除数预计算参数, 之后可重复使用同一个对象求商和余数."
  },
  "knowledge_points": [
    "以 5 为一组, 编号 13 对应第 2 组的第 3 项. divmod 返回商并写回余数."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/fast_math.h>

using namespace cute;

int main() {
    cutlass::FastDivmod split(5);
    for (int i = 0; i < 20; ++i) {
        int q, r;
        split(q, r, i);
        assert(q == i / 5 && r == i % 5);
    }
    int rem;
    int group = split.divmod(rem, 13);
    assert(group == 2 && rem == 3);
}
