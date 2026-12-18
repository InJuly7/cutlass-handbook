/* demo-meta
{
  "id": "cute.tensor.raw_pointer_cast",
  "learned": false,
  "title": "raw_pointer_cast · 从张量指针提取底层地址",
  "standard": "c++17",
  "section": "cute/tensor",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "raw_pointer_cast": "解开带地址空间标记的 CuTe 指针, 返回相同位置的原始指针."
  },
  "knowledge_points": [
    "张量切到第二行后取得其地址, 核对地址和切片位置相同."
  ],
  "prerequisites": [
    "cute.tensor.data",
    "cute.tensor.make_gmem_ptr",
    "cute.tensor.underscore"
  ]
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe(int* values) {
    auto matrix = make_tensor(make_gmem_ptr(values),
        make_layout(make_shape(_2{}, _3{}), make_stride(_3{}, _1{})));
    auto row = matrix(1, _);
    auto* raw = raw_pointer_cast(row.data());
    static_assert(std::is_same_v<decltype(raw), int*>);
    assert(raw == values + 3 && raw[2] == 5);
}

int main() {
    int* values = nullptr;
    assert(cudaMallocManaged(&values, 6 * sizeof(int)) == cudaSuccess);
    for (int i = 0; i < 6; ++i) values[i] = i;
    probe<<<1, 32>>>(values);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaFree(values) == cudaSuccess);
}
