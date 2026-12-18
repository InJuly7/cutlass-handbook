/* demo-meta
{
  "id": "cute.atom.get_slice",
  "learned": false,
  "title": "get_slice - 选取编号对应的线程对象",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "get_slice": "按编号选取线程对应的操作对象"
  },
  "knowledge_points": [
    "编号 0 和 3 得到相同类型的对象, 各自保存传入的线程号."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_copy"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(_4{}), make_layout(_2{}));

    auto first = plan.get_slice(0);
    auto last = plan.get_slice(3);
    assert(first.thr_idx_ == 0 && last.thr_idx_ == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
