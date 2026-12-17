/* demo-meta
{
  "id": "cutlass.gemm.v2.mma_multistage_smem_iterator_b",
  "learned": false,
  "title": "MmaMultistage::SmemIteratorB · 读取三级主循环公开的 B 迭代器",
  "standard": "c++17",
  "section": "cutlass/gemm/v2",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "MmaMultistage::SmemIteratorB": "多级主循环把模板接收的 B 共享内存迭代器类型公开给上层内核。"
  },
  "knowledge_points": [
    "使用默认 SM80 FP16 配置实例化三级主循环，验证公开的迭代器类型与配置指定的类型相同。"
  ],
  "prerequisites": [
    "cutlass.gemm.v2.default_mma_core_smem_iterator_b",
    "cutlass.gemm.v2.mma_multistage"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <type_traits>
#include <cutlass/gemm/threadblock/default_mma.h>

int main() {
    using Fp16 = cutlass::half_t;
    using Row = cutlass::layout::RowMajor;
    using Col = cutlass::layout::ColumnMajor;
    using Block = cutlass::gemm::GemmShape<128, 64, 64>;
    using Warp = cutlass::gemm::GemmShape<64, 32, 32>;
    using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;
    using Config = cutlass::gemm::threadblock::DefaultMma<
        Fp16, Row, 8, Fp16, Col, 8, float, Row, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, Block, Warp, Instruction, 3, cutlass::arch::OpMultiplyAdd>;
    using MmaMultistage = Config::ThreadblockMma;
    using DefaultMmaCore = Config::MmaCore;
    static_assert(std::is_same_v<MmaMultistage::SmemIteratorB, DefaultMmaCore::SmemIteratorB>);
}
