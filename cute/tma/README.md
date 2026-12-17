# TMA 描述符与分片

从单个静态块开始. 描述符保存全局地址和布局, 坐标指定实际访问区域. 组合实验把同一份数据送到共享内存后逐项核对.

- [ ] [make_tma_atom · 以单个块构造传输原子](make_tma_atom.cu)
  - `make_tma_atom` 根据全局张量、共享布局与块形状生成 Copy_Atom. 原子描述一次指令, 可进一步用于分片.
  - 32×8 个 float 恰好由本例的一个原子覆盖, 源和目标的值数都是 256.
  - 先修 [make_tma_copy.cu](../arch/make_tma_copy.cu), [copy_atom.cpp](../atom/copy_atom.cpp)

- [ ] [get_tma_descriptor · 取出描述符地址](get_tma_descriptor.cu)
  - `get_tma_descriptor` 从传输对象取出其中的描述符指针, 指针的有效期受该对象约束.
  - 同一个对象两次返回同一地址. 该地址指向描述符, 与数据缓冲区地址不同.
  - 先修 [make_tma_atom.cu](make_tma_atom.cu)

- [ ] [prefetch_tma_descriptor · 预取描述符](prefetch_tma_descriptor.cu)
  - `prefetch_tma_descriptor` 给设备提示后续会使用这个描述符. 预取不会发起张量传输.
  - 仅线程 0 发出提示. 核对输入数据仍为原值, 不用它推断缓存命中率.
  - 先修 [get_tma_descriptor.cu](get_tma_descriptor.cu)

- [ ] [tma_partition · 配对全局坐标和共享内存](tma_partition.cu)
  - `tma_partition` 把首轴按 TMA 原子的传输单位切分. 调用时先传共享张量, 返回时共享分片排在最后.
  - 将前两轴合并后得到 256 个值. 单播简写与显式的单参与者布局给出同样的分片大小.
  - 先修 [make_tma_atom.cu](make_tma_atom.cu), [get_tma_tensor.cu](../arch/get_tma_tensor.cu), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [group_modes.cpp](../tensor/group_modes.cpp), [layout.cpp](../layout/layout.cpp)

- [ ] [SM90_TMA_LOAD_MULTICAST · 构造多播加载计划](multicast.cu)
  - `SM90_TMA_LOAD_MULTICAST` 让一次 TMA 加载可以向同一集群内多个线程块发送数据. 计划还需指定参与者数量.
  - 同一布局下, 参与者数量由 1 变为 2. 这里只验证描述符构造与逻辑参与者数量.
  - 先修 [make_tma_copy.cu](../arch/make_tma_copy.cu)

- [ ] [alignment_for_swizzle · 计算重排布局的基址对齐](alignment_for_swizzle.cpp)
  - `alignment_for_swizzle` 按 Swizzle 的位域范围推导所需对齐. 可直接传 Swizzle 或带重排的布局.
  - Swizzle<2,3,3> 涉及低 8 位范围, 所需对齐为 256 字节.
  - 先修 [swizzle.cpp](../layout/swizzle.cpp)
