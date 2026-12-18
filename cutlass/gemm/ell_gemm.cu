/* demo-meta
{
  "id": "cutlass.gemm.ell_gemm",
  "learned": false,
  "title": "EllGemm · 执行 Blocked-ELL 稀疏矩阵乘法",
  "standard": "c++17",
  "section": "cutlass/gemm",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "EllGemm": "用稀疏 A 的压缩数值与块索引访问稠密 B."
  },
  "knowledge_points": [
    "将 A 的每个块行只指向 K 的第二块, 断言 FP16 输出使用 B 后半段的值."
  ],
  "prerequisites": [
    "cutlass.gemm.device_gemm_kernel",
    "cutlass.gemm.host_tensor",
    "cutlass.gemm.linear_combination",
    "cutlass.gemm.gemm_shape",
    "cutlass.gemm.tensor_op",
    "cutlass.gemm.sm80",
    "cutlass.gemm.status",
    "cutlass.gemm.device_data",
    "cutlass.gemm.host_data",
    "cutlass.gemm.sync_device",
    "cutlass.gemm.sync_host"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <algorithm>
#include <cassert>
#include <cutlass/gemm/device/ell_gemm.h>
#include <cutlass/util/host_tensor.h>

using namespace cutlass;
using namespace cutlass::gemm;
using H = half_t;
using Row = layout::RowMajor;
using Col = layout::ColumnMajor;
using Output = epilogue::thread::LinearCombination<H, 8, float, float>;
template<class Layout>
using BlockEll = device::EllGemm<H, Row, H, Col, H, Layout, float, arch::OpClassTensorOp, arch::Sm80,
    GemmShape<128, 128, 32>, GemmShape<64, 64, 32>, GemmShape<16, 8, 16>,
    Output>;

int main() {
    using EllGemm = BlockEll<Col>;
    constexpr int rows = 32;
    constexpr int columns = 32;
    constexpr int reduction = 64;
    constexpr int block = 32;
    HostTensor<H, Row> a({rows, block});
    HostTensor<H, Col> b({reduction, columns});
    HostTensor<H, Col> c({rows, columns});
    HostTensor<H, Col> d({rows, columns});
    HostTensor<int, Row> indices({rows / block, 1});
    std::fill_n(a.host_data(), rows * block, H(2.0f));
    std::fill_n(c.host_data(), rows * columns, H(0.0f));
    indices.host_data()[0] = 1;
    for (int column = 0; column < columns; ++column) {
        auto* values = b.host_data() + column * reduction;
        std::fill_n(values, block, H(7.0f));
        std::fill_n(values + block, block, H(3.0f));
    }
    a.sync_device();
    b.sync_device();
    c.sync_device();
    indices.sync_device();
    EllGemm multiply;
    EllGemm::Arguments args({rows, columns, reduction}, a.device_ref(), b.device_ref(),
        c.device_ref(), d.device_ref(), indices.device_data(), block, block, 0, {1.0f, 0.0f});
    const auto status = multiply(args);
    assert(status == Status::kSuccess);
    const auto synchronize = cudaDeviceSynchronize();
    assert(synchronize == cudaSuccess);
    d.sync_host();
    for (int i = 0; i < rows * columns; ++i) {
        assert(float(d.host_data()[i]) == 192.0f);
    }
}
