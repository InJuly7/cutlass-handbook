# 变换设备适配器

用设备层接口启动张量预处理。

- [ ] [TransformUniversalAdapter · 用设备适配器启动数据变换](transform_universal_adapter.cu)
  - `TransformUniversalAdapter` 把变换算子的 Arguments 转为设备 Params，并统一处理工作区、初始化和启动。
  - 定义一个单 warp 加偏置的变换，核对零工作区和 32 个输出。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm80.cpp](../../gemm/sm80.cpp), [device_kernel.cu](../../runtime/device_kernel.cu), [status.cpp](../../gemm/status.cpp), [underlying.cu](../../epilogue/underlying.cu), [can_implement.cu](../../gemm/can_implement.cu), [get_workspace_size.cu](../../gemm/get_workspace_size.cu), [initialize.cu](../../gemm/initialize.cu), [run.cu](../../gemm/run.cu), [cuda_host_adapter.cu](../../gemm/cuda_host_adapter.cu)
