/* demo-meta
{
  "id": "cute.tensor.recast",
  "learned": false,
  "title": "recast · 改变访问单位",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "recast": "用新的元素类型解释同一段存储, 相应调整连续轴长度和步长"
  },
  "knowledge_points": [
    "recast 沿连续轴把 8 个 half 合成一个访问单位",
    "local_partition 在新单位上分工, 不能继续用原元素数作边界"
  ],
  "prerequisites": [
    "cute.tensor.local_partition",
    "cutlass.numeric.half_t",
    "cute.tensor.uint128",
    "cute.tensor.data"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    alignas(16) cutlass::half_t data[4 * 16]{};
    auto layout = make_layout(make_shape(_4{}, _16{}), GenRowMajor{});
    auto q = make_tensor(data + 0, layout);
    auto words = recast<cute::uint128_t>(q);
    static_assert(size<0>(words) == 4 && size<1>(words) == 2);
    auto threads = make_layout(make_shape(_2{}, _2{}), GenRowMajor{});
    for (int t = 0; t < 4; ++t) {
        auto part = local_partition(words, threads, t);
        static_assert(size<0>(part) == 2 && size<1>(part) == 1);
        assert(static_cast<void*>(part.data()) ==
               static_cast<void*>(data + (t/2)*16 + (t%2)*8));
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
