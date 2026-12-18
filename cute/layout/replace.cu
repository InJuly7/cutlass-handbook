/* demo-meta
{
  "id": "cute.layout.replace",
  "learned": false,
  "title": "cute::replace - 替换形状或步长的一个轴",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::replace": "按编译期下标替换一个轴, 保留其他轴的值和结构."
  },
  "knowledge_points": [
    "替换第二轴的嵌套形状, 核对两侧的静态轴保持原值.",
    "布局重载替换整个模式的形状与步长; 将第二轴换成 (4):(5) 后, (1,3) 对应偏移 16, 原布局保持原值."
  ],
  "prerequisites": [
    "cute.layout.make_shape",
    "cute.layout.make_layout"
  ]
}
*/
#include <cassert>
#include <cute/layout.hpp>

__global__ void probe() {
    constexpr auto initial = cute::make_shape(cute::_2{}, cute::_3{}, cute::_4{});
    constexpr auto nested = cute::make_shape(cute::_5{}, cute::_6{});
    constexpr auto replaced = cute::replace<1>(initial, nested);
    static_assert(replaced == cute::make_shape(cute::_2{}, nested, cute::_4{}));
    static_assert(initial == cute::make_shape(cute::_2{}, cute::_3{}, cute::_4{}));

    {
        using namespace cute;
        auto map = make_layout(make_shape(_2{}, _3{}), make_stride(_1{}, _2{}));
        auto changed = cute::replace<1>(map, make_layout(_4{}, _5{}));
        assert(changed(1, 3) == 16 && map(1, 2) == 5);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
