/* demo-meta
{
  "id": "cute.layout.make_arithmetic_tuple",
  "learned": false,
  "title": "make_arithmetic_tuple · 直接构造支持逐轴运算的坐标",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_arithmetic_tuple": "从各个坐标值构造 ArithmeticTuple, 支持编译期和运行期值的逐轴加减."
  },
  "knowledge_points": [
    "使用静态整数与运行期整数构造两个坐标, 检查相加后各轴的实际值."
  ],
  "prerequisites": [
    "cute.layout.get",
    "cute.layout.int"
  ]
}
*/
#include <cassert>
#include <cute/numeric/arithmetic_tuple.hpp>

__global__ void probe() {
    using namespace cute;
    int row = 3;
    auto base = make_arithmetic_tuple(row, _4{});
    auto delta = make_arithmetic_tuple(_2{}, _1{});
    auto moved = base + delta;
    assert(get<0>(moved) == 5);
    static_assert(decltype(get<1>(moved))::value == 5);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
