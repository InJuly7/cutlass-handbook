/* demo-meta
{
  "id": "cutlass.gemm.scheduler_fixup",
  "learned": false,
  "title": "fixup · 合并 Split-K 产生的寄存器累加片段",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "fixup": "合并 Split-K 产生的寄存器累加片段"
  },
  "knowledge_points": [
    "两个 K 分片依序使用同一输出 tile 的工作区. 第一片写出部分结果, 最后一片读取并加到本地, 逐元素核对总和."
  ],
  "prerequisites": [
    "cutlass.gemm.streamk_arguments",
    "cutlass.gemm.work_k_tile_count",
    "cutlass.gemm.scheduler_grid_shape",
    "cutlass.gemm.scheduler_initialize_workspace",
    "cutlass.gemm.scheduler_compute_epilogue",
    "cute.tensor.make_tensor",
    "cutlass.arch.block_striped_reduce"
  ],
  "cuda_arch": "sm_90a",
  "warp_reason": "Stream-K fixup 使用 128 线程命名屏障和四 warp 的条带式规约."
}
*/
#include <cassert>
#include <cutlass/gemm/kernel/tile_scheduler.hpp>

using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using Scheduler = cutlass::gemm::kernel::detail::TileSchedulerSelector<
    cutlass::gemm::StreamKScheduler, cutlass::arch::Sm90, Tile, Cluster>::Scheduler;

__global__ void verify(Scheduler::Params params, int split) {
    auto accumulators = cute::make_tensor<float>(cute::make_layout(cute::_128{}));
    for (int i = 0; i < 128; ++i) accumulators(i) = 100 * split + int(threadIdx.x) + i;
    Scheduler::WorkTileInfo work{};
    work.K_idx = split * 2;
    work.k_tile_count = work.k_tile_remaining = 2;
    Scheduler::fixup(params, work, accumulators, 1, 0);
    if (split == 1)
        for (int i = 0; i < 128; ++i)
            assert(accumulators(i) == 100 + 2 * (int(threadIdx.x) + i));
}

int main() {
    const auto problem = cute::make_shape(128, 128, 256, 1);
    cutlass::KernelHardwareInfo device{};
    device.sm_count = 8;
    Scheduler::Arguments args{};
    args.decomposition_mode = Scheduler::DecompositionMode::SplitK;
    args.splits = 2;
    const auto bytes = Scheduler::get_workspace_size<decltype(problem), float>(args, problem, device, 1);
    assert(bytes > 0);
    void* workspace;
    auto status = cudaMalloc(&workspace, bytes);
    assert(status == cudaSuccess);
    auto initialized = Scheduler::initialize_workspace<decltype(problem), float>(
        args, workspace, nullptr, problem, device, 1);
    assert(initialized == cutlass::Status::kSuccess);
    auto params = Scheduler::to_underlying_arguments(problem, Tile{}, Cluster{}, device, args, workspace);
    verify<<<1, 128>>>(params, 0);
    verify<<<1, 128>>>(params, 1);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(workspace);
    assert(status == cudaSuccess);
}
