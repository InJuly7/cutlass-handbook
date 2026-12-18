/* demo-meta
{
  "id": "cute.tensor.outer_partition",
  "learned": false,
  "title": "outer_partition - 固定块内坐标并取出各块对应的元素",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "outer_partition": "固定块内坐标并取出各块对应的元素"
  },
  "knowledge_points": [
    "把 12 个槽位按 3 个元素分块, 再取每块内索引 1. 结果为 1, 4, 7, 10.",
    "4x4 张量按 2x2 切块, 固定每块内的 (1,0) 后, 取得四个块的同位置元素."
  ],
  "prerequisites": [
    "cute.layout.make_layout",
    "cute.tensor.make_tensor",
    "cute.tensor.make_coord"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int values[12];
    for (int i=0; i<12; ++i) values[i]=i;
    auto view = make_tensor(values+0, make_layout(_12{}));
    auto lanes = outer_partition(view, _3{}, _1{});
    for (int i=0; i<4; ++i) assert(lanes(i)==3*i+1);

    {
        int storage[16];
        for (int i=0; i<16; ++i) storage[i]=i;
        auto view = make_tensor(storage+0, make_shape(_4{}, _4{}));
        auto outer = outer_partition(view, make_shape(_2{}, _2{}), make_coord(1,0));
        for (int i=0; i<2; ++i)
            for (int j=0; j<2; ++j)
                assert(outer(i,j)==2*i+1+8*j);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
