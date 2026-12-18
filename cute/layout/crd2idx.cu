/* demo-meta
{
  "id": "cute.layout.crd2idx",
  "learned": false,
  "title": "crd2idx - 坐标换算成线性偏移",
  "standard": "c++17",
  "section": "cute/layout",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "crd2idx": "根据坐标, 形状和步长计算线性索引; 省略步长时首轴连续."
  },
  "knowledge_points": [
    "(1,3) 在形状 (4,8) 下默认偏移为 13, 行主序步长 (8,1) 时偏移为 11.",
    "嵌套形状 (2,(3,4)) 的逻辑编号 17 和坐标 (1,(2,2)) 在带填充步长下都对应物理偏移 21."
  ],
  "prerequisites": [
    "cute.layout.make_tuple",
    "cute.layout.make_stride"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto dims = make_shape(4, 8);
    auto coord = make_tuple(1, 3);
    assert(crd2idx(coord, dims) == 13);
    assert(crd2idx(coord, dims, make_stride(8, 1)) == 11);

    {
        auto nested = make_shape(_2{}, make_shape(_3{}, _4{}));
        auto steps = make_stride(_1{}, make_stride(_2{}, _8{}));
        auto coord = make_tuple(1, make_tuple(2, 2));
        assert(crd2idx(coord, nested, steps) == 21);
        assert(crd2idx(17, nested, steps) == 21);
    }
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
