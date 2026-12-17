/* demo-meta
{
  "id": "cutlass.gemm.sm90_group_scheduler_params",
  "learned": false,
  "title": "PersistentTileSchedulerSm90GroupParams · 保存分组 GEMM 的网格与预处理状态",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "PersistentTileSchedulerSm90GroupParams": "保存分组 GEMM 的网格与预处理状态"
  },
  "knowledge_points": [
    "同一份设备 problem shape 分别配有或缺少主机副本，初始化后的预处理标记随之改变。"
  ],
  "prerequisites": [
    "cutlass.gemm.group_problem_shape",
    "cutlass.runtime.kernel_info",
    "cutlass.gemm.raster_order_options",
    "cute.layout.shape",
    "cutlass.gemm.initialize"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <initializer_list>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/kernel/tile_scheduler_params.h>

using namespace cute;
namespace ks = cutlass::gemm::kernel::detail;

int main() {
    using ShapeType = Shape<int,int,int>;
    using Groups = cutlass::gemm::GroupProblemShape<ShapeType>;
    using Params = ks::PersistentTileSchedulerSm90GroupParams<Groups>;
    ShapeType dimensions[1]{{128,256,64}};
    ShapeType* device_shapes;
    auto status = cudaMalloc(&device_shapes, sizeof(dimensions));
    assert(status == cudaSuccess);
    status = cudaMemcpy(device_shapes, dimensions, sizeof(dimensions), cudaMemcpyHostToDevice);
    assert(status == cudaSuccess);
    cutlass::KernelHardwareInfo hardware{};
    Params config{};
    for (bool has_host : {false,true}) {
        Groups shapes{1,device_shapes,has_host ? dimensions : nullptr};
        config.initialize(dim3(2,3,1),shapes,{128,128,64},{1,1,1},hardware,1,
                          Params::RasterOrderOptions::AlongN);
        assert(config.blocks_across_problem_ == 6);
        assert(config.pre_processed_problem_shapes == has_host);
    }
    status = cudaFree(device_shapes);
    assert(status == cudaSuccess);
}
