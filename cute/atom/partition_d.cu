/* demo-meta
{
  "id": "cute.atom.partition_d",
  "learned": false,
  "title": "partition_D - 线程向哪里写",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "partition_D": "取对应的目标视图"
  },
  "knowledge_points": [
    "通过线程 1 的目标视图写入, 原数组只有位置 2 和 3 改变."
  ],
  "prerequisites": [
    "cute.atom.get_thread_slice"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(_4{}), make_layout(_2{}));

    __shared__ int data[8];
    int lane = threadIdx.x;
    if (lane < 8) data[lane] = 0;
    __syncwarp();
    auto dst = make_tensor(data + 0, make_shape(_8{}));
    if (lane == 1) {
        auto part = plan.get_thread_slice(lane).partition_D(dst);
        part(0) = 20;
        part(1) = 30;
    }
    __syncwarp();
    if (lane < 8) assert(data[lane] == (lane == 2 ? 20 : lane == 3 ? 30 : 0));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
