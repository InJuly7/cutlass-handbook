/* demo-meta
{
  "id": "cute.util.for_each",
  "learned": false,
  "title": "cute::for_each - 将同一操作应用到元组的各轴",
  "standard": "c++17",
  "section": "cute/util",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::for_each": "遍历元组的顶层元素, 并按顺序调用传入的函数."
  },
  "knowledge_points": [
    "分别核对每次调用收到的值和调用次数."
  ],
  "prerequisites": [
    "cute.layout.make_tuple"
  ]
}
*/
#include <cassert>
#include <cute/algorithm/tuple_algorithms.hpp>

__global__ void probe() {
    constexpr auto extents = cute::make_tuple(2, 5, 7);
    const int expected[] = {2, 5, 7};
    int visited = 0;
    cute::for_each(extents, [&](int value) {
        assert(value == expected[visited]);
        ++visited;
    });
    assert(visited == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
