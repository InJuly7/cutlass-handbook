/* demo-meta
{
  "id": "cute.gmma.make_fragment_b",
  "learned": false,
  "title": "make_fragment_B - 从已分片的 B 构造操作数",
  "standard": "c++17",
  "section": "cute/gmma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_fragment_B": "接收已按线程划分的视图, 根据乘加类型构造乘加所需的片段."
  },
  "knowledge_points": [
    "这里用寄存器输入对比两种入口. 先 partition_B 再 make_fragment_B 与直接 partition_fragment_B 得到相同类型.",
    "在实际 warp 里构造每线程的寄存器片段; 修改该片段不会修改输入视图."
  ],
  "prerequisites": [
    "cute.atom.partition_fragment_b",
    "cute.atom.partition_b"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    auto lane = mma.get_slice(threadIdx.x);
    auto x = make_tensor<cutlass::half_t>(make_shape(_8{}, _16{}));
    auto part = lane.partition_B(x);
    auto fragment = lane.make_fragment_B(part);
    auto direct = lane.partition_fragment_B(x);
    static_assert(std::is_same_v<decltype(fragment), decltype(direct)>);
    static_assert(size(fragment) == 4);
    part(0) = cutlass::half_t(3.f);
    fragment(0) = cutlass::half_t(float(threadIdx.x));
    assert(float(part(0)) == 3.f && float(fragment(0)) == float(threadIdx.x));
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
