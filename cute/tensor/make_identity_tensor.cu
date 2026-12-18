/* demo-meta
{
  "id": "cute.tensor.make_identity_tensor",
  "learned": false,
  "title": "make_identity_tensor - 用坐标追踪元素",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_identity_tensor": "创建按坐标返回坐标本身的张量, 无需存放一张坐标表"
  },
  "knowledge_points": [
    "切片后的下标 2 对应原坐标 (1,2). 可让坐标张量与数据经历同样的分块来检查边界."
  ],
  "prerequisites": [
    "cute.tensor.make_coord",
    "cute.tensor.underscore",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto ids = make_identity_tensor(make_shape(_3{}, _4{}));
    auto row = ids(1, _);
    assert(row(2) == make_coord(1, 2));
    assert(get<0>(row(3)) == 1);
    assert(get<1>(row(3)) == 3);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
