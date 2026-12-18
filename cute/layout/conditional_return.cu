/* demo-meta
{
  "id": "cute.layout.conditional_return",
  "learned": false,
  "title": "conditional_return · 按布局条件选择不同返回类型",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "conditional_return": "用编译期布尔条件选择一个返回值, 允许两个分支拥有不同的类型."
  },
  "knowledge_points": [
    "为零步长选择静态零, 为普通步长保留运行时整数. 核对选出的值与类型."
  ],
  "prerequisites": [
    "cute.layout.int",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/layout.hpp>

using namespace cute;
__global__ void probe() {
    int dynamic_step = 7;
    auto broadcast = conditional_return<true>(_0{}, dynamic_step);
    auto strided = conditional_return<false>(_0{}, dynamic_step);
    static_assert(std::is_same_v<decltype(broadcast), _0>);
    static_assert(std::is_same_v<decltype(strided), int>);
    assert(broadcast == 0 && strided == 7);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
