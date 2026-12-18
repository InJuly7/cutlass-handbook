/* demo-meta
{
  "id": "cute.tensor.inner_partition",
  "learned": false,
  "title": "inner_partition - 固定块编号取块内视图",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "inner_partition": "按 tiler 分块后固定块间坐标, 返回对应块内的张量视图."
  },
  "knowledge_points": [
    "长度 12 按 3 分块, 取第 2 块得到索引 6, 7, 8; 写入视图会修改原数组.",
    "4x4 张量按 2x2 切块, 固定块编号 (1,0) 后取得 m=2,3, n=0,1 四项."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.logical_divide",
    "cute.tensor.make_coord"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int values[12];
    for (int i=0; i<12; ++i) values[i]=i;
    auto view = make_tensor(values+0, make_layout(_12{}));
    auto tile = inner_partition(view, _3{}, _2{});
    for (int i=0; i<3; ++i) assert(tile(i) == 6+i);
    tile(1)=20;
    assert(values[7] == 20);

    {
        int storage[16];
        for (int i=0; i<16; ++i) storage[i]=i;
        auto view = make_tensor(storage+0, make_shape(_4{}, _4{}));
        auto inner = inner_partition(view, make_shape(_2{}, _2{}), make_coord(1,0));
        for (int i=0; i<2; ++i)
            for (int j=0; j<2; ++j)
                assert(inner(i,j)==2+i+4*j);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
