/* demo-meta
{
  "id": "cutlass.pipeline.tma_pipeline",
  "learned": false,
  "title": "组合 · 按事务完成信号复用两个槽位",
  "standard": "c++17",
  "section": "cutlass/pipeline",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "每轮只提交一个 1024 字节的加载. 全部线程等到写入完成才读取共享张量.",
    "三轮依次使用槽 0,1,0. 释放前清空该槽, 确认第三轮重新写入了数据."
  ],
  "prerequisites": [
    "cute.tma.tma_partition",
    "cute.arch.with",
    "cutlass.pipeline.producer_get_barrier",
    "cutlass.pipeline.producer_tail",
    "cute.algorithm.copy",
    "cute.arch.fence_view_async_shared"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cutlass/pipeline/pipeline.hpp>

using namespace cute;

template<class Load>
__global__ void probe(CUTE_GRID_CONSTANT Load const load, float* src) {
    using Pipe = cutlass::PipelineTmaAsync<2>;
    alignas(16) __shared__ unsigned char raw[sizeof(Pipe::SharedStorage)];
    auto& storage = *reinterpret_cast<Pipe::SharedStorage*>(raw);
    Pipe::Params params{};
    params.role = Pipe::ThreadCategory::ProducerConsumer;
    params.is_leader = threadIdx.x == 0;
    params.num_consumers = 32;
    params.transaction_bytes = 1024;
    Pipe pipeline(storage, params, make_shape(_1{}, _1{}, _1{}));
    __syncthreads();
    auto writer = cutlass::make_producer_start_state<Pipe>();

    Pipe::PipelineState reader;
    alignas(1024) __shared__ float values[2][256];
    auto dims = make_shape(_32{}, _8{});
    auto layout_s = tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, dims);
    auto g = load.get_tma_tensor(dims);
    for (int i = 0; i < 3; ++i) {
        pipeline.producer_acquire(writer);
        auto s = make_tensor(make_smem_ptr(values[writer.index()]), layout_s);
        if (threadIdx.x == 0) {
            auto [from, to] = tma_partition(load, group_modes<0, 2>(s), group_modes<0, 2>(g));
            auto* flag = pipeline.producer_get_barrier(writer);
            copy(load.with(*flag), from, to);
        }
        ++writer;
        pipeline.consumer_wait(reader);
        for (int col = 0; col < 8; ++col) {
            int row = threadIdx.x;
            assert(s(row, col) == row + 32 * col + 1);
            s(row, col) = 0;
        }
        cutlass::arch::fence_view_async_shared();
        pipeline.consumer_release(reader);
        ++reader;
    }
    pipeline.producer_tail(writer);
}

int main() {
    auto dims = make_shape(_32{}, _8{});
    int ld = 32;
    auto grid = make_layout(dims, make_stride(_1{}, ld));
    auto shared = tile_to_shape(GMMA::Layout_MN_SW128_Atom<float>{}, dims);
    float* src;
    auto status = cudaMallocManaged(&src, 256 * sizeof(float));
    assert(status == cudaSuccess);
    auto x = make_tensor(make_gmem_ptr(src), grid);
    auto load = make_tma_atom(SM90_TMA_LOAD{}, x, shared, dims);
    for (int i = 0; i < 256; ++i) src[i] = i + 1;
    probe<<<1, 32>>>(load, src);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    status = cudaFree(src);
    assert(status == cudaSuccess);
}
