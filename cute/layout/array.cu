/* demo-meta
{
  "id": "cute.layout.array",
  "learned": false,
  "title": "cute::array - 固定长度容器也支持零元素模式",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::array": "固定长度容器也支持零元素模式"
  },
  "knowledge_points": [
    "读取普通 CuTe 数组的元素和长度. 零长度数组可参与模板实例化, begin 和 end 相等."
  ],
  "prerequisites": []
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    constexpr cute::array<int,3> values{4,7,9};
    static_assert(values[1] == 7 && values.size() == 3);
    cute::array<int,0> empty{};
    assert(empty.size() == 0 && empty.begin() == empty.end());
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
