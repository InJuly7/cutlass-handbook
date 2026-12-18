/* demo-meta
{
  "id": "cutlass.pipeline.synclog_named_barrier_arrive_and_wait",
  "learned": false,
  "title": "cutlass::arch::synclog_emit_named_barrier_arrive_and_wait - 记录命名屏障到达并等待事件",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "cuda_rdc": true,
  "lesson": "primitive",
  "primitives": {
    "cutlass::arch::synclog_emit_named_barrier_arrive_and_wait": "在同步日志中写入命名屏障的到达并等待记录. 实际同步由单独的屏障指令执行."
  },
  "knowledge_points": [
    "一个 warp 最终只写入一条日志. 核对事件类型, 源位置, 参与线程数和屏障编号."
  ],
  "prerequisites": [
    "cutlass.runtime.synclog_setup"
  ]
}
*/
#include <cassert>
#define CUTLASS_ENABLE_SYNCLOG
#include <cutlass/arch/synclog.hpp>

void check(cudaError_t status) { assert(status == cudaSuccess); }

constexpr uint32_t line = 18;
constexpr uint32_t participants = 32;
constexpr uint32_t barrier = 5;

__global__ void trace() {
    cutlass::arch::synclog_emit_named_barrier_arrive_and_wait(line, participants, barrier);
}

int main() {
    cutlass::arch::synclog_setup();
    trace<<<1, 32>>>();
    check(cudaDeviceSynchronize());

    namespace A = cutlass::arch;
    uint32_t* buffer = nullptr;
    check(cudaMemcpyFromSymbol(&buffer, A::synclog_buf, sizeof(buffer)));
    constexpr uint32_t record_size = A::synclog_length_named_barrier_arrive_and_wait;
    uint32_t log[1 + record_size]{};
    check(cudaMemcpy(log, buffer, sizeof(log), cudaMemcpyDeviceToHost));
    assert(log[0] == record_size);
    assert(log[1] == A::synclog_header_named_barrier_arrive_and_wait);
    assert(log[2] == line);
    assert(log[1 + A::synclog_length_prefix] == participants);
    assert(log[2 + A::synclog_length_prefix] == barrier);
}
