/* demo-meta
{
  "id": "cute.layout.logical_product",
  "learned": false,
  "title": "logical_product - 将基础布局按互补偏移复制到多个块",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "logical_product": "将基础布局按互补偏移复制到多个块"
  },
  "knowledge_points": [
    "两个块里的元素都保持步长 2. 互补偏移 1 填入第一个块留下的空位.",
    "每个轴独立乘积, 两个顶层模式分别接收 (块内,块间) 坐标. 对块内 (1,3) 和块间 (2,1), 偏移为 5+3+20+30=58."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.layout.make_tuple",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr auto block = make_layout(_2{},_2{});
    constexpr auto tiler = make_layout(_2{});
    constexpr auto combined = logical_product(block,tiler);
    static_assert(combined(0,0) == 0 && combined(1,0) == 2);
    static_assert(combined(0,1) == 1 && combined(1,1) == 3);

    {
        auto base = make_layout(make_shape(_2{}, _5{}), make_stride(_5{}, _1{}));
        auto per_mode = make_tuple(make_layout(_3{}, _5{}), make_layout(_4{}, _6{}));
        auto result = logical_product(base, per_mode);
        assert(result(make_tuple(1,2), make_tuple(3,1)) == 58);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
