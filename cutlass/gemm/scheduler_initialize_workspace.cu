/* demo-meta
{
  "id": "cutlass.gemm.scheduler_initialize_workspace",
  "learned": false,
  "title": "Scheduler::initialize_workspace · 清零 Split-K 的屏障工作区",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "cuda_arch": "sm_90a",
  "lesson": "primitive",
  "primitives": {
    "Scheduler::initialize_workspace": "为 Stream-K 调度器初始化工作区。需归约时将缓冲区尾部的到达计数清零。"
  },
  "knowledge_points": [
    "初始化前把整个缓冲区填为非零，核对开头归约存储保留而末尾屏障字节清零。"
  ],
  "prerequisites": [
    "cutlass.gemm.decomposition_mode",
    "cutlass.gemm.get_workspace_size",
    "cutlass.runtime.kernel_info",
    "cutlass.gemm.status"
  ]
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

int main() {
    using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Scheduler = cutlass::gemm::kernel::detail::TileSchedulerSelector<
        cutlass::gemm::StreamKScheduler, cutlass::arch::Sm90, Tile, Cluster>::Scheduler;
    const auto problem = cute::make_shape(256, 384, 256, 1);
    cutlass::KernelHardwareInfo hardware{};
    hardware.sm_count = 8;
    Scheduler::Arguments args{};
    args.decomposition_mode = Scheduler::DecompositionMode::SplitK;
    args.splits = 2;

    const size_t bytes = Scheduler::get_workspace_size<decltype(problem), float>(args, problem, hardware, 1);
    assert(bytes > 0);
    uint8_t* workspace;
    auto status = cudaMallocManaged(&workspace, bytes);
    assert(status == cudaSuccess);
    status = cudaMemset(workspace, 85, bytes);
    assert(status == cudaSuccess);
    const auto initialized = Scheduler::initialize_workspace<decltype(problem), float>(
        args, workspace, nullptr, problem, hardware, 1);
    assert(initialized == cutlass::Status::kSuccess);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    assert(workspace[0] == 85 && workspace[bytes - 1] == 0);
    status = cudaFree(workspace);
    assert(status == cudaSuccess);
}
