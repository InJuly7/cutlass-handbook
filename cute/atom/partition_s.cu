/* demo-meta
{
  "id": "cute.atom.partition_s",
  "learned": false,
  "title": "partition_S - 线程从哪里读",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "partition_S": "取当前线程的源视图"
  },
  "knowledge_points": [
    "前 4 个线程分别取得其负责的两个源坐标, 线程 t 对应 2t 和 2t+1. 划分视图不会执行复制."
  ],
  "prerequisites": [
    "cute.atom.get_thread_slice",
    "cute.tensor.make_identity_tensor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(_4{}), make_layout(_2{}));

    auto coords = make_identity_tensor(make_shape(_8{}));
    int lane = threadIdx.x;
    if (lane >= 4) return;
    auto part = plan.get_thread_slice(lane).partition_S(coords);
    assert(get<0>(part(0)) == 2 * lane);
    assert(get<0>(part(1)) == 2 * lane + 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
