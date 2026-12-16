/* demo-meta
{
  "id": "cutlass.gemm.group_problem_shape",
  "learned": false,
  "title": "GroupProblemShape · 传递每个专家各自的 GEMM 形状",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "GroupProblemShape": "保存问题数、设备形状数组以及可选的主机镜像."
  },
  "knowledge_points": [
    "设备读到两个不同的 MNK. 主机镜像存在时可访问不同的专家形状, 省略镜像时可用状态接口判断."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.layout.get"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>

using namespace cute;
using ShapeMNK = Shape<int, int, int>;
using Group = cutlass::gemm::GroupProblemShape<ShapeMNK>;

__global__ void verify(Group shape) {
    if (threadIdx.x < shape.groups()) {
        auto [m, n, k] = shape.get_problem_shape(threadIdx.x);
        assert(m == 64 + 64 * threadIdx.x && n == 128 && k == 64);
    }
}

int main() {
    ShapeMNK host[] = {{64, 128, 64}, {128, 128, 64}};
    ShapeMNK* device;
    auto status = cudaMalloc(&device, sizeof(host));
    assert(status == cudaSuccess);
    status = cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    Group group{2, device, host};
    assert(group.is_host_problem_shape_available());
    assert(get<0>(group.get_host_problem_shape(0)) == 64);
    assert(get<0>(group.get_host_problem_shape(1)) == 128);
    group.host_problem_shapes = nullptr;
    assert(!group.is_host_problem_shape_available());
    verify<<<1, 32>>>(group);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(device);
    assert(status == cudaSuccess);
}
