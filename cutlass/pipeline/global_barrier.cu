/* demo-meta
{
  "id": "cutlass.pipeline.global_barrier",
  "learned": false,
  "title": "cutlass::Barrier · 用全局计数器交接已就绪的数据",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "cutlass::Barrier": "用设备全局内存中的标志在两个 CTA 之间发布和等待数据."
  },
  "knowledge_points": [
    "生产块写入 32 个元素后递增标志. 消费块等待标志到达再逐项读取. 每块只使用一个 warp."
  ],
  "prerequisites": [],
  "warp_reason": "发布与等待分别由两个 CTA 执行. 每个 CTA 只用一个 warp."
}
*/
#include <cassert>
#include <cutlass/barrier.h>

using Flag = cutlass::Barrier;

__global__ void exchange(int* data, Flag::T* flag) {
    int lane = threadIdx.x;
    if (blockIdx.x == 0) {
        data[lane] = lane + 21;
        Flag::arrive_inc(flag, lane, 0, 1);
    } else {
        Flag::wait_eq(flag, lane, 0, 1);
        assert(data[lane] == lane + 21);
    }
}

int main() {
    int* data;
    Flag::T* flag;
    auto status = cudaMalloc(&data, 32 * sizeof(int));
    assert(status == cudaSuccess);
    status = cudaMallocManaged(&flag, sizeof(Flag::T));
    assert(status == cudaSuccess);
    *flag = Flag::INIT;
    exchange<<<2, 32>>>(data, flag);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(*flag == 1);
    status = cudaFree(flag);
    assert(status == cudaSuccess);
    status = cudaFree(data);
    assert(status == cudaSuccess);
}
