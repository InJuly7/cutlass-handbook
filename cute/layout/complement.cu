/* demo-meta
{
  "id": "cute.layout.complement",
  "learned": false,
  "title": "complement - 补齐布局覆盖的偏移",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "complement": "构造互补布局, 使原布局与互补布局相加覆盖指定连续偏移范围."
  },
  "knowledge_points": [
    "原布局 (2):(2) 访问 0, 2; 补到范围 4 后, 互补布局提供 0, 1. 组合覆盖 0~3.",
    "目标范围可用形状表达, (2,2) 的元素总数 4 对应同一互补偏移."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto even = make_layout(_2{}, _2{});
    auto rest = complement(even, _4{});
    static_assert(size(rest) == 2);
    assert(rest(0) == 0 && rest(1) == 1);
    for (int i=0; i<2; ++i)
        for (int j=0; j<2; ++j)
            assert(even(i) + rest(j) == 2*i+j);

    {
        auto by_shape = complement(even, make_shape(_2{}, _2{}));
        assert(size(by_shape) == 2 && by_shape(1) == 1);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
