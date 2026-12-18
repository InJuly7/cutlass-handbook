/* demo-meta
{
  "id": "cute.tensor.group_modes",
  "learned": false,
  "title": "group_modes - 把相邻轴合成一个可索引的轴",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "group_modes": "用半开区间 [B,E) 指定要合并的轴. 返回共享存储的分层视图, 不改变元素位置."
  },
  "knowledge_points": [
    "group_modes<1,3> 把 (2,3,4) 变成 (2,(3,4)). 合并轴长度 12, 下标 j + 3*k 对应原来的 (j,k)."
  ],
  "prerequisites": [
    "cute.tensor.make_tensor",
    "cute.layout.size",
    "cute.layout.rank"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe() {
    auto x = make_tensor<int>(make_shape(_2{}, _3{}, _4{}));
    auto y = group_modes<1, 3>(x);
    static_assert(rank(y) == 2 && rank<1>(y) == 2);
    static_assert(size<0>(y) == 2 && size<1>(y) == 12);
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 2; ++i)
                assert(&y(i, j + 3*k) == &x(i, j, k));
    y(1, 7) = 42;
    assert(x(1, 1, 2) == 42);
}

int main() {
    probe<<<1, 32>>>();
    assert(cudaDeviceSynchronize() == cudaSuccess);
}
