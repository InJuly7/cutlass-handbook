# 块缩放 GEMV

从 FP4 向量与缩放因子组成内核，再接到设备接口。

- [ ] [kernel::GemvBlockScaled · 为输入 FP4 元素配对 E4M3 尺度](kernel_gemv_block_scaled.cu)
  - `kernel::GemvBlockScaled` 为输入 FP4 元素配对 E4M3 尺度
  - 每次向量访问读取 32 个 FP4，覆盖两个各含 16 个元素的缩放组。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemv_epilogue_with_scaling_factor.cu](../../epilogue/threadblock/gemv_epilogue_with_scaling_factor.cu), [row_major.cpp](../../layout/row_major.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [device::GemvBlockScaled · 把块缩放内核绑定到设备包装器](device_gemv_block_scaled.cu)
  - `device::GemvBlockScaled` 把块缩放内核绑定到设备包装器
  - 设备包装器接收内核定义的 Arguments，行主序 A 使用 8×16 的线程块。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_gemv_block_scaled.cu](kernel_gemv_block_scaled.cu)

- [ ] [GemvBlockScaled::EpilogueOutputOp · 从设备侧取得块缩放输出算子](device_gemv_epilogue_output_op.cu)
  - `GemvBlockScaled::EpilogueOutputOp` 从设备侧取得块缩放输出算子
  - 设备包装器转发内核配置的输出算子，调用方据此选择输出、尺度布局及参数类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_gemv_block_scaled.cu](device_gemv_block_scaled.cu)

- [ ] [GemvBlockScaled::ElementSFA · 读取输入 A 的尺度元素](device_gemv_element_sfa.cu)
  - `GemvBlockScaled::ElementSFA` 读取输入 A 的尺度元素
  - 输入 A 的 E2M1 数值共享 E4M3 尺度。设备包装器公开内核的尺度类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_gemv_block_scaled.cu](device_gemv_block_scaled.cu)

- [ ] [GemvBlockScaled::ElementSFB · 读取输入 B 的尺度元素](device_gemv_element_sfb.cu)
  - `GemvBlockScaled::ElementSFB` 读取输入 B 的尺度元素
  - 输入 B 的 E2M1 数值共享 E4M3 尺度。设备包装器公开内核的尺度类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_gemv_block_scaled.cu](device_gemv_block_scaled.cu)
