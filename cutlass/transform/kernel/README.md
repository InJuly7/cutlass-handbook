# 稀疏压缩内核

为结构化稀疏 GEMM 准备压缩值和位置元数据。

- [ ] [StructuredSparseCompressorUtility · 计算结构化稀疏压缩所需的缓冲区大小](structured_sparse_compressor_utility.cu)
  - `StructuredSparseCompressorUtility` 从专家形状、A 的步长与主循环稀疏配置计算压缩 A 和元数据 E 的对齐尺寸。
  - 核对 FP16 的 128×128 输入、128×64 压缩结果和 2,048 字节元数据。
  - CUDA 目标架构 `sm_90a`
  - 先修 [op_class_sparse_tensor_op.cpp](../../gemm/op_class_sparse_tensor_op.cpp), [collective_builder.cu](../../gemm/collective_builder.cu), [kernel_schedule.cu](../../gemm/kernel_schedule.cu), [stage_count_fixed.cu](../../gemm/stage_count_fixed.cu), [tag_stride_a.cpp](../../layout/tag_stride_a.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [StructuredSparseCompressor · 压缩 2:4 稀疏输入并生成位置元数据](structured_sparse_compressor.cu)
  - `StructuredSparseCompressor` 根据数据类型和稀疏配置选择压缩内核，将非零值与位置编码写入不同缓冲区。
  - 验证 K 长度不合规时被拒绝，并逐字节核对 2:4 稀疏模式的元数据和非零值总数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [structured_sparse_compressor_utility.cu](structured_sparse_compressor_utility.cu), [transform_universal_adapter.cu](../device/transform_universal_adapter.cu), [kernel_info.cu](../../runtime/kernel_info.cu)
