/* demo-meta
{
  "id": "cutlass.pipeline.ordered_sequence_barrier",
  "learned": false,
  "title": "OrderedSequenceBarrier · 让两个 warp 按顺序交接同一个槽",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "OrderedSequenceBarrier": "按 group id 在参与组之间传递当前阶段的执行权. wait 等本组, arrive 释放下一组并推进阶段."
  },
  "knowledge_points": [
    "一个共享槽连续复用三轮. warp 0 发出数据后 warp 1 才读并回写, warp 0 在下一轮看到对应回执."
  ],
  "prerequisites": [
    "cutlass.pipeline.cluster_barrier",
    "cutlass.pipeline.pipeline_state"
  ],
  "warp_reason": "需要两个 warp 分别模拟前后两个参与组, 才能验证交接与循环复用."
}
*/
#include <cassert>
#include <cutlass/pipeline/sm90_pipeline.hpp>

using Order = cutlass::OrderedSequenceBarrier<1, 2>;

__global__ void exchange() {
    alignas(16) __shared__ unsigned char raw[sizeof(Order::SharedStorage)];
    __shared__ int slot[32];
    int group = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    auto& storage = *reinterpret_cast<Order::SharedStorage*>(raw);
    Order::Params params{static_cast<unsigned>(group), 32};
    Order sequence(storage, params);
    __syncthreads();

    for (int round = 0; round < 3; ++round) {
        sequence.wait();
        int value = 100 * round + lane;
        if (group == 0) {
            if (round > 0) assert(slot[lane] == lane + 100 * (round - 1) + 50);
            slot[lane] = value;
        } else {
            assert(slot[lane] == value);
            slot[lane] = value + 50;
        }
        __syncwarp();
        sequence.arrive();
    }
    __syncthreads();
    assert(slot[lane] == lane + 250);
}

int main() {
    exchange<<<1, 64>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
