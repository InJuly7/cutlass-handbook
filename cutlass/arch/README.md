# 架构专用指令

通过 CUTLASS 的封装学习寄存器、共享内存和架构专用指令。

- [ ] [cutlass::arch::ldsm · 从共享内存加载 warp 矩阵片段](ldsm.cu)
  - `cutlass::arch::ldsm` 选择行主序或列主序和矩阵数，用一个 warp 将若干个 8×8 的 16 位矩阵加载到每线程的 32 位寄存器。
  - 行主序 x1 路径中，lane 的输出为两个相邻的 16 位值。核对所有 32 个 lane 的打包值及顺序。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../numeric/array.cpp), [row_major.cpp](../layout/row_major.cpp), [device_allocation.cu](../runtime/device_allocation.cu)
