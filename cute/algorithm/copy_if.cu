/* demo-meta
{
  "id": "cute.algorithm.copy_if",
  "learned": false,
  "title": "copy_if - 逐元素控制写入",
  "standard": "c++17",
  "section": "cute/algorithm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "copy_if": "只在谓词为真时复制对应元素, 其余目标位置保持原值"
  },
  "knowledge_points": [
    "目标初值为 -1. 中间的谓词为假, 对应位置仍是 -1, 不会自动补零.",
    "从全局内存复制到共享内存时, 每个 lane 负责两个值, 掩码控制第二项是否复制."
  ],
  "prerequisites": [
    "cute.algorithm.copy",
    "cute.tensor.make_gmem_ptr",
    "cute.tensor.make_smem_ptr"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

__global__ void probe(int const* input) {
    auto shape = make_shape(_3{});
    auto x = make_tensor<int>(shape);
    auto y = make_tensor<int>(shape);
    auto mask = make_tensor<bool>(shape);
    fill(x, 5);
    fill(y, -1);
    mask(0) = true;
    mask(1) = false;
    mask(2) = true;
    copy_if(mask, x, y);
    assert(y(0) == 5 && y(1) == -1 && y(2) == 5);

    __shared__ int shared[64];
    int lane = threadIdx.x;
    auto source = make_tensor(make_gmem_ptr(input+2*lane), make_shape(_2{}));
    auto target = make_tensor(make_smem_ptr(shared+2*lane), make_shape(_2{}));
    auto pred = make_tensor<bool>(make_shape(_2{}));
    pred(0) = true;
    pred(1) = lane % 2 == 0;
    fill(target, -1);
    copy_if(pred, source, target);
    assert(target(0) == 2*lane && target(1) == (lane%2==0 ? 2*lane+1 : -1));
}

int main() {
    int* input = nullptr;
    assert(cudaMallocManaged(&input, 64*sizeof(int)) == cudaSuccess);
    for (int i=0; i<64; ++i) input[i]=i;
    probe<<<1, 32>>>(input);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaFree(input) == cudaSuccess);
}
