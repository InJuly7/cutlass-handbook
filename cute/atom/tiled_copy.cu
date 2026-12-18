/* demo-meta
{
  "id": "cute.atom.tiled_copy",
  "learned": false,
  "title": "组合 - 按线程配对源, 片段和目标",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "一个 warp 实际合作复制共享内存的 64 个元素, 每个线程通过自己的寄存器片段搬运 2 个值."
  ],
  "prerequisites": [
    "cute.atom.partition_s",
    "cute.atom.partition_d"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    __shared__ int src[64], dst[64];
    int t = threadIdx.x;
    src[2*t] = 2*t + 1;
    src[2*t + 1] = 2*t + 2;
    __syncwarp();
    auto shape = make_shape(_8{}, _8{});
    auto a = make_tensor(src + 0, shape);
    auto b = make_tensor(dst + 0, shape);
    auto plan = make_tiled_copy(Copy_Atom<UniversalCopy<int>, int>{},
                                make_layout(make_shape(_4{}, _8{})),
                                make_layout(make_shape(_2{}, _1{})));
    auto thr = plan.get_thread_slice(t);
    auto x = thr.partition_S(a);
    auto y = thr.partition_D(b);
    auto frag = make_fragment_like(y);
    copy(plan, x, frag);
    assert(frag(0) == 2*t + 1 && frag(1) == 2*t + 2);
    copy(plan, frag, y);
    __syncwarp();
    assert(dst[2*t] == src[2*t] && dst[2*t+1] == src[2*t+1]);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
