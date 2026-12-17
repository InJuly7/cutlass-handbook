/* demo-meta
{
  "id": "cutlass.gemm.stage_auto_carveout_epi",
  "learned": false,
  "title": "StageCountAutoCarveoutEpi · 按 epilogue 的共享内存计算预留字节",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StageCountAutoCarveoutEpi": "按 epilogue 的共享内存计算预留字节"
  },
  "knowledge_points": [
    "分别将张量缓冲区按 128 字节、流水线缓冲区按 16 字节向上取整，再相加。"
  ],
  "prerequisites": [
    "cutlass.gemm.stage_auto"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder_decl.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
namespace cg = cutlass::gemm;

int main() {
    struct Epilogue {
        struct TensorStorage { float scratch[33]; };
        struct PipelineStorage { int signals[5]; };
    };
    using Stages = cg::collective::StageCountAutoCarveoutEpi<Epilogue>;
    static_assert(Stages::bytes == 256 + 32);
}
