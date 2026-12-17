/* demo-meta
{
  "id": "cutlass.gemm.sm100_epilogue_output_routes",
  "learned": false,
  "title": "组合 · 对照两种 Blackwell 尾处理的输出类型",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "combination",
  "primitives": {},
  "knowledge_points": [
    "FP16 TMA GEMM 的设备适配器公开融合线性组合。BF16x9 FastFP32 无共享内存配置公开经典线程线性组合，向量计数为 1。两者写入的输出元素均为 float。"
  ],
  "prerequisites": [
    "cutlass.gemm.adapter_epilogue_output_op",
    "cutlass.gemm.linear_combination_element_output",
    "cutlass.epilogue.scaled_acc_element_output",
    "cutlass.epilogue.fast_f32no_smem_warp_specialized_2sm",
    "cutlass.gemm.sm100_fast_fp32_smem_2sm",
    "cutlass.numeric.sizeof_bits"
  ],
  "cuda_arch": "sm_100a"
}
*/
#include <type_traits>
#include <cute/tensor.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>

using namespace cute;
namespace Gemm = cutlass::gemm;
namespace epi = cutlass::epilogue;
using Arch = cutlass::arch::Sm100;
using OpClass = cutlass::arch::OpClassTensorOp;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

template<class Input, class Tile, class Cluster, class MainSchedule, class EndSchedule>
struct DeviceConfiguration {
    static constexpr int InputAlignment = 128 / cutlass::sizeof_bits<Input>::value;
    using End = typename epi::collective::CollectiveBuilder<
        Arch, OpClass, Tile, Cluster, epi::collective::EpilogueTileAuto,
        float, float, float, Col, 4, float, Col, 4, EndSchedule>::CollectiveOp;
    using Main = typename Gemm::collective::CollectiveBuilder<
        Arch, OpClass, Input, Row, InputAlignment, Input, Col, InputAlignment,
        float, Tile, Cluster, Gemm::collective::StageCountAutoCarveout<sizeof(typename End::SharedStorage)>,
        MainSchedule>::CollectiveOp;
    using GemmUniversal = Gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, End>;
    using GemmUniversalAdapter = Gemm::device::GemmUniversalAdapter<GemmUniversal>;
    using Operation = typename GemmUniversalAdapter::EpilogueOutputOp;
};

int main() {
    using Tma = DeviceConfiguration<cutlass::half_t, Shape<_256, _128, _64>, Shape<_2, _2, _1>,
        Gemm::collective::KernelScheduleAuto, epi::collective::EpilogueScheduleAuto>::Operation;
    using NoSmem = DeviceConfiguration<float, Shape<_256, _128, _16>, Shape<_2, _1, _1>,
        Gemm::KernelTmaWarpSpecialized2SmFastFP32SmemSm100, epi::FastF32NoSmemWarpSpecialized2Sm>::Operation;
    using ScaledAcc = epi::fusion::ScaledAcc<float, float>;
    using LinearCombination = epi::thread::LinearCombination<float, 1, float, float>;
    static_assert(std::is_base_of_v<ScaledAcc, Tma>);
    static_assert(std::is_same_v<NoSmem, LinearCombination>);
    static_assert(std::is_same_v<Tma::ElementOutput, ScaledAcc::ElementOutput>);
    static_assert(std::is_same_v<NoSmem::ElementOutput, LinearCombination::ElementOutput>);
    static_assert(std::is_same_v<Tma::ElementOutput, float>);
}
