/* demo-meta
{
  "id": "cute.atom.get_thread_slice",
  "learned": false,
  "title": "get_thread_slice - 按编号取得复制对象",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_thread_slice": "按线程编号取得复制对象, 用它分别划分源和目标."
  },
  "knowledge_points": [
    "在此复制计划中, 两个入口对同一编号返回相同类型的线程对象."
  ],
  "prerequisites": [
    "cute.atom.get_slice"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <type_traits>

using namespace cute;

__global__ void probe() {
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(_4{}), make_layout(_2{}));

    auto a = plan.get_thread_slice(2);
    auto b = plan.get_slice(2);
    static_assert(std::is_same_v<decltype(a), decltype(b)>);
    assert(a.thr_idx_ == b.thr_idx_);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
