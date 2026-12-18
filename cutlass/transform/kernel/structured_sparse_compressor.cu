/* demo-meta
{
  "id": "cutlass.transform.kernel.structured_sparse_compressor",
  "learned": false,
  "title": "StructuredSparseCompressor · 压缩 2:4 稀疏输入并生成位置元数据",
  "standard": "c++17",
  "section": "cutlass/transform/kernel",
  "kind": "cuda",
  "lesson": "primitive",
  "primitives": {
    "StructuredSparseCompressor": "根据数据类型和稀疏配置选择压缩内核，将非零值与位置编码写入不同缓冲区。"
  },
  "knowledge_points": [
    "验证 K 长度不合规时被拒绝，并逐字节核对 2:4 稀疏模式的元数据和非零值总数。"
  ],
  "prerequisites": [
    "cutlass.transform.kernel.structured_sparse_compressor_utility",
    "cutlass.transform.device.transform_universal_adapter",
    "cutlass.runtime.kernel_info"
  ],
  "cuda_arch": "sm_90a"
}
*/
#include <cassert>
#include <cutlass/transform/device/transform_universal_adapter.hpp>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/transform/kernel/sparse_gemm_compressor.hpp>

using namespace cute;
using Half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Problem = Shape<int, int, int, int>;
using Mainloop = cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassSparseTensorOp, Half, Row, 8, Half, Column, 8,
    float, Shape<_128, _128, _128>, Shape<_1, _1, _1>,
    cutlass::gemm::collective::StageCount<2>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Config = Mainloop::SparseConfig;
using Utility = cutlass::transform::kernel::StructuredSparseCompressorUtility<Problem, Half, Row, Config>;

using Kernel = cutlass::transform::kernel::StructuredSparseCompressor<
    Problem, Half, Row, Config, cutlass::arch::Sm90>;
using Adapter = cutlass::transform::device::TransformUniversalAdapter<Kernel>;

int main() {
    const Problem problem{128, 128, 128, 1};
    using Stride = cutlass::gemm::TagToStrideA_t<Row>;
    const Stride stride{128, _1{}, 128 * 128};
    const Utility sizes(problem, stride);
    Half* input = nullptr;
    Half* compressed = nullptr;
    uint8_t* metadata = nullptr;
    assert(cudaMallocManaged(&input, sizes.get_raw_tensor_A_bytes()) == cudaSuccess);
    assert(cudaMallocManaged(&compressed, sizes.get_compressed_tensor_A_bytes()) == cudaSuccess);
    assert(cudaMallocManaged(&metadata, sizes.get_tensor_E_bytes()) == cudaSuccess);
    for (int i = 0; i < 128 * 128; i += 4) {
        input[i] = Half(1);
        input[i + 1] = Half(0);
        input[i + 2] = Half(2);
        input[i + 3] = Half(0);
    }
    cutlass::KernelHardwareInfo hardware{};
    hardware.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count();
    Adapter::Arguments arguments{problem, {input, stride, compressed, metadata}, {hardware}};
    assert(Adapter::can_implement(arguments) == cutlass::Status::kSuccess);
    auto invalid = arguments;
    get<2>(invalid.problem_shape) = 127;
    assert(Adapter::can_implement(invalid) == cutlass::Status::kErrorInvalidProblem);
    void* workspace = nullptr;
    assert(cudaMalloc(&workspace, Adapter::get_workspace_size(arguments)) == cudaSuccess);
    Adapter compressor;
    assert(compressor.initialize(arguments, workspace) == cutlass::Status::kSuccess);
    assert(compressor.run() == cutlass::Status::kSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    int ones = 0;
    int twos = 0;
    for (int i = 0; i < 128 * 64; ++i) {
        ones += float(compressed[i]) == 1.f;
        twos += float(compressed[i]) == 2.f;
    }
    assert(ones == 4096 && twos == 4096);
    for (int i = 0; i < 128 * 16; ++i) assert(metadata[i] == 0x88);
    assert(cudaFree(workspace) == cudaSuccess);
    assert(cudaFree(metadata) == cudaSuccess);
    assert(cudaFree(compressed) == cudaSuccess);
    assert(cudaFree(input) == cudaSuccess);
}
