/* demo-meta
{
  "id": "cute.atom.retile",
  "learned": false,
  "title": "用 LDSM 的复制视图解释 A 片段",
  "standard": "c++17",
  "section": "cute/atom",
  "kind": "host",
  "tags": [
    "cute-gemm",
    "retile",
    "lei"
  ],
  "knowledge_points": [
    "make_tiled_copy_A 从 MMA 反推加载分工",
    "retile_D 只改变索引方式, 不发起共享内存加载"
  ],
  "prerequisites": [
    "cute.atom.mma"
  ],
  "references": [
    "https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L70-L88",
    "https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L275-L282",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma_sm80_pipeline.cu#L211-L214",
    "https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L450-L455"
  ]
}
*/
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    using H = cutlass::half_t;
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x16_F16F16F16F16_TN>{});
    auto load = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, H>{}, mma);
    H data[256]{};
    auto a = make_tensor(data + 0, make_shape(_16{}, _16{}));
    auto regs = mma.get_slice(0).partition_fragment_A(a);
    auto dst = load.get_slice(0).retile_D(regs);
    static_assert(size(dst) == 8 && size(regs) == 8);
    dst(0) = H(3);
    assert(float(regs(0)) == 3);
}
