/* demo-meta
{
  "id": "cute.tensor.data",
  "learned": false,
  "title": "data - 取得切片的存储起点",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "data": "对指针视图返回当前起点的迭代器, 不复制数据, 也不包含原视图的步长信息."
  },
  "knowledge_points": [
    "切出第 1 行后起点前移 4 格. 以同一起点创建短视图, 写入仍落在原数组."
  ],
  "prerequisites": [
    "cute.tensor.underscore",
    "cute.layout.gen_row_major"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    int storage[8]{};
    auto matrix = make_tensor(storage + 0, make_layout(make_shape(_2{}, _4{}), GenRowMajor{}));
    auto row = matrix(1, _);
    assert(row.data() == storage + 4);
    auto pair = make_tensor(row.data(), make_shape(_2{}));
    pair(1) = 13;
    assert(matrix(1, 1) == 13);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
