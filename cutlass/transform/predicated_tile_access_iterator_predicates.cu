/* demo-meta
{
  "id": "cutlass.transform.predicated_tile_access_iterator_predicates",
  "learned": false,
  "title": "PredicatedTileAccessIteratorPredicates · 独立计算每次 tile 访问的边界谓词",
  "standard": "c++17",
  "section": "cutlass/transform",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PredicatedTileAccessIteratorPredicates": "独立计算每次 tile 访问的边界谓词"
  },
  "knowledge_points": [
    "对 32 列 tile 的 19 列逻辑范围核对每个 lane 的掩码，然后清空并重新启用掩码。"
  ],
  "prerequisites": [
    "cutlass.numeric.aligned_array",
    "cutlass.layout.pitch_linear_layout",
    "cutlass.layout.pitch_linear_shape",
    "cutlass.transform.pitch_linear_stripmined_thread_map"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/layout/pitch_linear.h>
#include <cutlass/transform/pitch_linear_thread_map.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator.h>

using Tile = cutlass::layout::PitchLinearShape<32, 1>;
using Mapping = cutlass::transform::PitchLinearStripminedThreadMap<Tile, 32>;
using Layout = cutlass::layout::PitchLinear;
using Predicates = cutlass::transform::threadblock::PredicatedTileAccessIteratorPredicates<
    Tile, int, Layout, 1, Mapping, cutlass::AlignedArray<int, 1>>;

__global__ void query(int* flags) {
    int lane = threadIdx.x;
    Predicates predicates({19, 1});
    predicates.set_predicates(lane, {0, 0});
    int initial = predicates.valid();
    predicates.clear_mask();
    int cleared = predicates.valid();
    predicates.enable_mask();
    int enabled = predicates.valid();
    flags[lane] = initial + 2 * cleared + 4 * enabled;
}

int main() {
    int* flags;
    auto status = cudaMallocManaged(&flags, 32 * sizeof(int));
    assert(status == cudaSuccess);
    query<<<1, 32>>>(flags);
    status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
    for (int lane = 0; lane < 32; ++lane) assert(flags[lane] == 4 + (lane < 19));
    status = cudaFree(flags);
    assert(status == cudaSuccess);
}
