/* demo-meta
{
  "id": "cute.layout.append",
  "learned": false,
  "title": "append - 在尾部追加模式或补齐秩",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "append": "在元组或布局尾部添加模式; 指定目标秩时补齐缺少的模式."
  },
  "knowledge_points": [
    "把二维形状补成三维时, 新增的批次长度为 1. 已有三个轴时不追加.",
    "布局重载同时追加形状和步长. (3):(1) 与 (4):(3) 追加后映射 (2,3) 到 11; 再追加一轴得到偏移 23."
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto dims = append<3>(make_shape(4, 8), 1);
    static_assert(dims == make_shape(4, 8, 1));
    static_assert(append<3>(dims, 9) == dims);

    {
        auto a = make_layout(_3{}, _1{});
        auto b = make_layout(_4{}, _3{});
        auto both = append(a, b);
        assert(both(2, 3) == 11);
        auto padded = append<3>(both, make_layout(_2{}, _12{}));
        assert(padded(2, 3, 1) == 23);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
