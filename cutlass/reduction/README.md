# Split-K 与 Softmax 归约

从逐元素累加学到 Split-K 和 softmax 的归约。

- [ ] [ReduceAdd · 将低精度片段转换后加到高精度累加器](reduce_add_fragments.cu)
  - `ReduceAdd` 将低精度片段转换后加到高精度累加器
  - 一个 warp 为每个线程构造不同的累加器，核对 FP16 输入片段映射到 FP32 后逐元素相加。
  - CUDA 目标架构 `sm_90a`
  - 先修 [half_t.cpp](../numeric/half_t.cpp)

- [ ] [cutlass::reduction::kernel::ReduceSplitK · 为 Split-K 部分结果构造归约 kernel](reduce_split_k_kernel.cu)
  - `cutlass::reduction::kernel::ReduceSplitK` 为 Split-K 部分结果构造归约 kernel
  - 检查每次读取 4 个元素、每阶段读取 2 个分区，并保留指定的累加与尾处理操作。
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](../gemm/linear_combination.cu), [matrix_shape.cpp](../layout/matrix_shape.cpp), [reduce_add_fragments.cu](reduce_add_fragments.cu)

- [ ] [cutlass::reduction::device::ReduceSplitK · 执行跨分区求和并结合 C](reduce_split_k_device.cu)
  - `cutlass::reduction::device::ReduceSplitK` 执行跨分区求和并结合 C
  - 为三个 Split-K 分区构造独立的行主序工作区。实际运行归约，逐元素核对各分区之和乘 alpha 后加 beta×C。
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](../gemm/linear_combination.cu), [matrix_shape.cpp](../layout/matrix_shape.cpp), [reduce_add_fragments.cu](reduce_add_fragments.cu), [status.cpp](../gemm/status.cpp), [reduce_split_k_kernel.cu](reduce_split_k_kernel.cu)

- [ ] [ApplySoftmaxFinalReduction · 合并每行 tile 的最大值和指数和](softmax_final_reduction.cu)
  - `ApplySoftmaxFinalReduction` 合并每行 tile 的最大值和指数和
  - 一个 warp 归约 32 行、每行两个 tile 的统计值。比较全局最大值和重新定标后的指数和倒数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm/gemm_shape.cu)
