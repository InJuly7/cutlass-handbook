/* demo-meta
{
  "id": "cutlass.epilogue.producer_load_args",
  "learned": false,
  "title": "ProducerLoadArgs · 传递尾处理加载侧的 tile 上下文",
  "standard": "c++17",
  "section": "cutlass/epilogue",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "ProducerLoadArgs": "传递尾处理加载侧的 tile 上下文"
  },
  "knowledge_points": [
    "对每个 lane 检查线程编号、K 块索引与批次索引, 生产者工厂可以据此选择分批参数."
  ],
  "prerequisites": [
    "cute.layout.shape",
    "cute.tensor.make_coord",
    "cute.layout.make_tuple"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;

__global__ void verify() {
    using Tile = Shape<_8,_4,_16>;
    auto extent = make_shape(8, 4, 32, 2);
    auto origin = make_coord(0, 0, 1, int(threadIdx.x % 2));
    auto subtile = make_shape(_8{}, _4{});
    auto args = fusion::detail::ProducerLoadArgs{extent, Tile{}, origin, 0, subtile, int(threadIdx.x)};

    assert(args.thread_idx == int(threadIdx.x));
    assert(get<2>(args.tile_coord_mnkl) == 1);
    assert(get<3>(args.tile_coord_mnkl) == threadIdx.x % 2);
    assert(get<2>(args.problem_shape_mnkl) == 32);
}

int main() {
    verify<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
