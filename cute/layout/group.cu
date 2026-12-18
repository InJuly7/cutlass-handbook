/* demo-meta
{
  "id": "cute.layout.group",
  "learned": false,
  "title": "cute::group - 把相邻布局模式收进一个坐标",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::group": "将半开区间 [B,E) 的模式组合成一个顶层模式, 同时保留对应形状和步长."
  },
  "knowledge_points": [
    "把原布局头两轴合成嵌套坐标, 核对 rank 变化与相同物理地址."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.rank",
    "cute.layout.make_tuple"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

__global__ void probe() {
    using namespace cute;
    constexpr auto original = make_layout(make_shape(_2{}, _3{}, _4{}),
                                          make_stride(_2{}, _4{}, _16{}));
    constexpr auto grouped = cute::group<0, 2>(original);
    static_assert(rank(grouped) == 2);
    static_assert(grouped(make_tuple(make_tuple(_1{}, _2{}), _3{})) ==
                  original(_1{}, _2{}, _3{}));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
