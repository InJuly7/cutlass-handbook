/* demo-meta
{
  "id": "cute.layout.upcast",
  "learned": false,
  "title": "upcast - 把布局转换为宽元素单位",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "upcast": "按元素宽度比调整布局, 压缩连续轴并以新元素字节宽度表示其他轴的步长."
  },
  "knowledge_points": [
    "连续轴的长度除以 2, 跨行步长按新单位除以 2, 广播步长保持 0."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.size",
    "cute.layout.stride"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

__global__ void probe() {
    using namespace cute;
    constexpr auto narrow = make_layout(make_shape(_8{}, _3{}, _2{}),
                                        make_stride(_1{}, _12{}, _0{}));
    constexpr auto wide = upcast<2>(narrow);
    static_assert(size<0>(wide) == 4 && size<1>(wide) == 3 && size<2>(wide) == 2);
    static_assert(stride<0>(wide) == 1 && stride<1>(wide) == 6 && stride<2>(wide) == 0);
    static_assert(2 * wide(_3{}, _2{}, _1{}) == narrow(_6{}, _2{}, _1{}));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
