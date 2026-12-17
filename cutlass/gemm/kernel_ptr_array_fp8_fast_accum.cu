/* demo-meta
{
  "id": "cutlass.gemm.kernel_ptr_array_fp8_fast_accum",
  "learned": false,
  "title": "KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum · 构建 FP8 指针数组的协作主循环",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum": "为逐组 A/B 指针与 stride 的 E4M3 主循环选择协作及 fast accumulation 路径."
  },
  "knowledge_points": [
    "构建器同时保留 FP8 fast accumulation 调度和 A/B 的指针式步长. 静态检查 128 位输入对齐所对应的元素数量."
  ],
  "prerequisites": [
    "cutlass.gemm.kernel_ptr_array_cooperative",
    "cutlass.gemm.kernel_cooperative_fp8_fast_accum",
    "cutlass.numeric.sizeof_bits"
  ]
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>

using namespace cute;
using namespace cutlass::gemm;
using Fp8 = cutlass::float_e4m3_t;
using TileShape = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _1, _1>;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Schedule = KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum;
constexpr int align_elements = 128 / cutlass::sizeof_bits<Fp8>::value;
using Main = collective::CollectiveBuilder<cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    Fp8, Row*, align_elements, Fp8, Col*, align_elements, float, TileShape, Cluster,
    collective::StageCountAuto, Schedule>::CollectiveOp;

int main() {
    static_assert(align_elements == 16);
    static_assert(std::is_same_v<Main::DispatchPolicy::Schedule, Schedule>);
    static_assert(std::is_same_v<Main::ElementA, Fp8> && std::is_same_v<Main::ElementB, Fp8>);
    static_assert(std::is_pointer_v<Main::StrideA> && std::is_pointer_v<Main::StrideB>);
}
