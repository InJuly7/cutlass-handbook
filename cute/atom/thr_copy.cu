/* demo-meta
{
  "id": "cute.atom.thr_copy",
  "learned": false,
  "title": "ThrCopy - 显式表达复制计划中某个线程的视图",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ThrCopy": "以整体 TiledCopy 与线程索引为类型参数, 从线程视角获取源或目标分片."
  },
  "knowledge_points": [
    "构造线程 2 的视图, 核对它与 get_slice(2) 表示同一类型和分片."
  ],
  "prerequisites": [
    "cute.atom.tiled_copy_type",
    "cute.atom.partition_d"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

__global__ void probe() {
    using namespace cute;
    auto tile = make_shape(_2{}, _2{});
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>,int>{}, make_layout(tile), make_layout(_1{}));
    using Thread = ThrCopy<decltype(plan), int>;
    static_assert(std::is_same_v<Thread, decltype(plan.get_slice(2))>);
    auto coords = make_identity_tensor(tile);
    auto dest = Thread{2}.partition_D(coords);
    assert(get<0>(dest(0)) == 0 && get<1>(dest(0)) == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
