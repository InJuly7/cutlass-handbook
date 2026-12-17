# 架构专用指令

通过 CUTLASS 的封装学习寄存器、共享内存和架构专用指令。

- [ ] [cutlass::arch::ldsm · 从共享内存加载 warp 矩阵片段](ldsm.cu)
  - `cutlass::arch::ldsm` 选择行主序或列主序和矩阵数，用一个 warp 将若干个 8×8 的 16 位矩阵加载到每线程的 32 位寄存器。
  - 行主序 x1 路径中，lane 的输出为两个相邻的 16 位值。核对所有 32 个 lane 的打包值及顺序。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../numeric/array.cpp), [row_major.cpp](../layout/row_major.cpp), [device_allocation.cu](../runtime/device_allocation.cu)

- [ ] [cutlass::arch::global_load · 按谓词读取全局内存](global_load.cu)
  - `cutlass::arch::global_load` 以模板参数给出寄存器对象类型和访问字节数. 谓词为假时不读指针并保留目标值.
  - 在一个 warp 中让偶数 lane 读取，奇数 lane 保留初始化值.
  - 先修 [device_allocation.cu](../runtime/device_allocation.cu)

- [ ] [cutlass::arch::global_store · 按谓词写入全局内存](global_store.cu)
  - `cutlass::arch::global_store` 以对象类型和字节数指定全局写入宽度. 谓词为假时不修改目标.
  - 给输出预填原值, 再由一个 warp 的偶数 lane 写回并核对保留值.
  - 先修 [device_allocation.cu](../runtime/device_allocation.cu)

- [ ] [BlockStripedReduce · 对全局数组执行条带式原子累加](block_striped_reduce.cu)
  - `BlockStripedReduce` 对全局数组执行条带式原子累加
  - 一个 warp 每 lane 写两个值. 两次 kernel 发射后校验第 i 条带的 lane 位置是 32i+lane.
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../numeric/array.cpp)

- [ ] [Sm60 · 标记 compute capability 6.0](sm60_arch_tag.cpp)
  - `Sm60` 标记 compute capability 6.0
  - 从架构标签读取最低 compute capability 编码 60，用于内核或指令选择。
  - 先修 无

- [ ] [Sm70 · 标记 compute capability 7.0](sm70_arch_tag.cpp)
  - `Sm70` 标记 compute capability 7.0
  - 从架构标签读取最低 compute capability 编码 70，用于内核或指令选择。
  - 先修 无

- [ ] [Sm50 · 标记 compute capability 5.0](sm50_arch_tag.cpp)
  - `Sm50` 用架构类型标记经典模板的最低 compute capability。
  - 在编译期核对该标签的最低 compute capability 是 50。
  - 先修 无

- [ ] [Sm89 · 标记 compute capability 8.9](sm89_arch_tag.cpp)
  - `Sm89` 标记 compute capability 8.9
  - 从架构标签读取最低 compute capability 编码 89，用于内核或指令选择。
  - 先修 无

- [ ] [Sm107 · 标记 compute capability 10.7](sm107_arch_tag.cpp)
  - `Sm107` 标记 compute capability 10.7
  - 从架构标签读取最低 compute capability 编码 107，用于内核或指令选择。
  - 先修 无
