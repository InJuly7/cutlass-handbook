/* demo-meta
{
  "id": "cute.layout.make_tuple",
  "learned": false,
  "title": "make_tuple - 保留异构值的元组类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_tuple": "构造 CuTe 异构元组. 静态整数保留其类型, 运行期整数保留值."
  },
  "knowledge_points": [
    "读取由静态常量, 普通整数和嵌套元组构成的三个位置."
  ],
  "prerequisites": [
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/layout.hpp>

__global__ void probe() {
    using namespace cute;
    int step = 7;
    auto params = cute::make_tuple(_2{}, step, cute::make_tuple(_3{}, _4{}));
    static_assert(std::is_same_v<std::decay_t<decltype(get<0>(params))>, _2>);
    assert(get<1>(params) == 7);
    assert(get<1>(get<2>(params)) == 4);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
