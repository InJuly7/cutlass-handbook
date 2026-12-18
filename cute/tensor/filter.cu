/* demo-meta
{
  "id": "cute.tensor.filter",
  "learned": false,
  "title": "cute::filter - 消去广播和退化轴",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cute::filter": "过滤零步长模式, 去掉长度为一的模式并合并相邻的连续模式. Tensor 重载保留同一底层存储."
  },
  "knowledge_points": [
    "对比布局和张量重载, 核对有效偏移及视图写回."
  ],
  "prerequisites": [
    "cute.layout.coalesce",
    "cute.tensor.make_tensor",
    "cute.layout.rank",
    "cute.layout.size"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

__global__ void probe() {
    using namespace cute;
    constexpr auto original = make_layout(make_shape(_3{}, _2{}, _1{}),
                                          make_stride(_0{}, _2{}, _5{}));
    constexpr auto active = cute::filter(original);
    static_assert(rank(active) == 1 && size(active) == 2);
    static_assert(active(0) == 0 && active(1) == 2);
    int storage[] = {10, 20, 30};
    auto src = make_tensor(storage + 0, original);
    auto view = cute::filter(src);
    assert(view(0) == 10 && view(1) == 30);
    view(1) = 40;
    assert(storage[2] == 40);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
