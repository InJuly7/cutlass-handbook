/* demo-meta
{
  "id": "cute.arch.make_umma_desc",
  "learned": false,
  "title": "make_umma_desc · 从共享张量布局计算 UMMA 描述符",
  "standard": "c++17",
  "section": "cute/arch",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "make_umma_desc": "从共享张量布局计算 UMMA 描述符"
  },
  "knowledge_points": [
    "在 H20 构造两块 K 连续的 128 字节 swizzle 张量. 校验布局、版本和单位为 16 字节的基址差."
  ],
  "prerequisites": [
    "cute.arch.umma_smem_descriptor",
    "cute.arch.umma_major",
    "cute.arch.umma_layout_type",
    "cute.arch.layout_k_sw128",
    "cute.arch.tile_to_shape",
    "cute.tensor.make_smem_ptr",
    "cute.layout.shape"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm100.hpp>

__global__ void probe() {
    alignas(128) __shared__ float scratch[2][256];
    if (threadIdx.x == 0) {
        auto layout = cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<float>{},
                                          cute::Shape<cute::_8, cute::_32>{});
        auto first = cute::make_tensor(cute::make_smem_ptr(scratch[0]), layout);
        auto second = cute::make_tensor(cute::make_smem_ptr(scratch[1]), layout);
        auto a = cute::UMMA::make_umma_desc<cute::UMMA::Major::K>(first);
        auto b = cute::UMMA::make_umma_desc<cute::UMMA::Major::K>(second);
        assert(a.version_ == 1 && b.version_ == 1);
        assert(a.layout_type_ == uint8_t(cute::UMMA::LayoutType::SWIZZLE_128B));
        assert(b.layout_type_ == a.layout_type_);
        assert(b.start_address_ - a.start_address_ == sizeof(scratch[0]) / 16);
    }
}

int main() {
    probe<<<1, 32>>>();
    auto status = cudaDeviceSynchronize();
    assert(status == cudaSuccess);
}
