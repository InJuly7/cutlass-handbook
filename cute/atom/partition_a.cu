/* demo-meta
{
  "id": "cute.atom.partition_a",
  "learned": false,
  "title": "partition_A · 定位线程的左输入",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "partition_A": "按乘加计划把 A(M,K) 映射为当前线程的输入视图. 附加的块编号轴仍保留在末尾."
  },
  "knowledge_points": [
    "每个线程在每个块中持有 8 个位置. 两个块内的同一位置沿 K 相差 16, 32 个线程合计覆盖所有坐标一次."
  ],
  "prerequisites": [
    "cute.atom.make_tiled_mma",
    "cute.atom.get_slice",
    "cute.tensor.local_tile"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});

    auto ids = make_identity_tensor(make_shape(_16{}, _32{}));
    auto tiles = local_tile(ids, make_tile(_16{}, _16{}), make_coord(0, _));
    __shared__ int hits[16][32];
    int lane = threadIdx.x;
    for (int row = 0; row < 16; ++row) hits[row][lane] = 0;
    __syncwarp();
    {
        auto part = mma.get_slice(lane).partition_A(tiles);
        static_assert(size<0>(part) == 8 && size<3>(part) == 2);
        for (int i = 0; i < 8; ++i) {
            auto first = part(i, 0, 0, 0);
            auto next = part(i, 0, 0, 1);
            assert(get<0>(first) == get<0>(next));
            assert(get<1>(next) == get<1>(first) + 16);
            atomicAdd(&hits[get<0>(first)][get<1>(first)], 1);
            atomicAdd(&hits[get<0>(next)][get<1>(next)], 1);
        }
    }
    __syncwarp();
    for (int row = 0; row < 16; ++row) assert(hits[row][lane] == 1);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
