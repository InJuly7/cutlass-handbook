/* demo-meta
{
  "id": "cute.tma.tma_descriptor",
  "learned": false,
  "title": "TmaDescriptor - 描述一个全局张量映射",
  "standard": "c++17",
  "section": "cute/tma",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "TmaDescriptor": "记录全局地址, 形状, 步长和 TMA 传输配置, 可按值作为只读 kernel 参数."
  },
  "knowledge_points": [
    "从 atom 取出描述符, 按值传给 kernel 后仍能用它预取. 普通设备指针继续指向原数据."
  ],
  "prerequisites": [
    "cute.tma.prefetch_tma_descriptor"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>

using namespace cute;

__global__ void probe(CUTE_GRID_CONSTANT TmaDescriptor const map, int* result) {
    if (threadIdx.x == 0) {
        prefetch_tma_descriptor(&map);
        *result = sizeof(map);
    }
}

int main() {
    float* data;
    int* result;
    auto status = cudaMallocManaged(&data, 64 * sizeof(float));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&result, sizeof(int));
    assert(status == cudaSuccess);
    auto dims = make_shape(_8{}, _8{});
    auto global = make_tensor(make_gmem_ptr(data), make_layout(dims, make_stride(_1{}, 8)));
    auto atom = make_tma_atom(SM90_TMA_LOAD{}, global, make_layout(dims), dims);
    data[0] = 7.f;
    *result = 0;
    probe<<<1, 32>>>(*atom.get_tma_descriptor(), result);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(*result == sizeof(TmaDescriptor) && data[0] == 7.f);
    status = cudaFree(result);
    assert(status == cudaSuccess);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
