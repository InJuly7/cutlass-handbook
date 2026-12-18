/* demo-meta
{
  "id": "cute.layout.composition",
  "learned": false,
  "title": "composition - 组合两个布局",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "composition": "组合两个映射, 先用右侧布局算索引, 再交给左侧布局"
  },
  "knowledge_points": [
    "交换前两轴, 第三轴不动. 对所有坐标验证组合后的 (c,t,s) 与原来的 (t,c,s) 偏移相等."
  ],
  "prerequisites": [
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto kv = make_layout(make_shape(_4{}, _8{}, _2{}),
                          make_stride(_8{}, _1{}, _32{}));
    auto trans = make_layout(make_shape(_8{}, _4{}, _2{}),
                             make_stride(_4{}, _1{}, _32{}));
    auto view = composition(kv, trans);
    for (int s = 0; s < 2; ++s)
        for (int c = 0; c < 8; ++c)
            for (int t = 0; t < 4; ++t)
                assert(view(c,t,s) == kv(t,c,s));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
