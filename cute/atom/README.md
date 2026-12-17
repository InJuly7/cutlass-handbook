# 复制与乘加原子

先看单次操作, 再把它组织成线程布局. 组合实验只复用已有原语.

- [ ] [UniversalCopy · 指定一次赋值的访问类型](universal_copy.cpp)
  - `UniversalCopy` 用指定访问类型做一次普通赋值
  - 把一个 int 从 src 复制到 dst, 源值不变.
  - 先修 [copy.cpp](../algorithm/copy.cpp)

- [ ] [Copy_Atom · 一次操作对应多少个值](copy_atom.cpp)
  - `Copy_Atom` 把一次复制操作和元素类型绑定
  - 同为 float 元素, 标量访问取一个值, 16 字节访问取四个值.
  - 先修 [universal_copy.cpp](universal_copy.cpp), [aligned_array.cpp](../../cutlass/numeric/aligned_array.cpp)

- [ ] [make_tiled_copy · 把线程布局和值布局组合为复制计划](make_tiled_copy.cpp)
  - `make_tiled_copy` 组合复制原子、线程布局和值布局
  - 4 个线程各负责 2 个值. size(plan) 得到线程数 4, 不会发起搬运.
  - 先修 [copy_atom.cpp](copy_atom.cpp), [size.cpp](../layout/size.cpp)

- [ ] [get_slice · 选取编号对应的线程对象](get_slice.cpp)
  - `get_slice` 按编号选取线程对应的操作对象
  - 编号 0 和 3 得到相同类型的对象, 各自保存传入的线程号.
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp)

- [ ] [get_thread_slice · 按编号取得复制对象](get_thread_slice.cpp)
  - `get_thread_slice` 按线程编号取得复制对象, 用它分别划分源和目标.
  - 在此复制计划中, 两个入口对同一编号返回相同类型的线程对象.
  - 先修 [get_slice.cpp](get_slice.cpp)

- [ ] [partition_S · 线程从哪里读](partition_s.cpp)
  - `partition_S` 取当前线程的源视图
  - 线程 1 对应源坐标 2 和 3, 划分视图不执行复制.
  - 先修 [get_thread_slice.cpp](get_thread_slice.cpp), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [partition_D · 线程向哪里写](partition_d.cpp)
  - `partition_D` 取对应的目标视图
  - 通过线程 1 的目标视图写入, 原数组只有位置 2 和 3 改变.
  - 先修 [get_thread_slice.cpp](get_thread_slice.cpp)

- [ ] [组合 · 按线程配对源、片段和目标](tiled_copy.cpp)
  - 4 个线程各经独立片段复制 2 个值. 线程 t 搬运 2t+1 和 2t+2.
  - 先修 [partition_s.cpp](partition_s.cpp), [partition_d.cpp](partition_d.cpp)

- [ ] [组合 · 按原坐标生成列谓词](partition_coords.cpp)
  - 对 4×8 坐标只保留列号小于 5 的位置. 同一列的谓词跨行复用, 所有线程共保留 20 个位置.
  - 先修 [partition_s.cpp](partition_s.cpp)

- [ ] [组合 · 每组四个值共用一个谓词](vector_copy.cpp)
  - Copy_Atom 用 AlignedArray 和 UniversalCopy 把连续 4 个 float 组成对齐的 128 位访问
  - partition_S 同步切分坐标和数据. 长度须为 4 的倍数, copy_if 每组只检查首坐标
  - 先修 [partition_s.cpp](partition_s.cpp), [partition_d.cpp](partition_d.cpp), [copy_if.cpp](../algorithm/copy_if.cpp)

- [ ] [SM80_16x8x16_F16F16F16F16_TN · 识别单个 warp 的乘加指令](sm80_mma.cpp)
  - `SM80_16x8x16_F16F16F16F16_TN` 描述一个 warp 共同执行的半精度矩阵乘加操作
  - 名称中的 16×8×16 对应 M,N,K. 本例只检查操作类型, 不执行设备指令.
  - 先修 [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [ARegisters · 每个线程的 A 寄存器](a_registers.cpp)
  - `ARegisters` 单个线程提供的左输入寄存器数组
  - 每个线程持有 4 个 32 位字, 共 16 字节.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [BRegisters · 每个线程的 B 寄存器](b_registers.cpp)
  - `BRegisters` 单个线程提供的右输入寄存器数组
  - 每个线程持有 2 个 32 位字, 共 8 字节.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [CRegisters · 每个线程的 C 寄存器](c_registers.cpp)
  - `CRegisters` 累加输入的寄存器数组
  - 每个线程持有 2 个 32 位字, 共 8 字节.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [DRegisters · 每个线程的 D 寄存器](d_registers.cpp)
  - `DRegisters` 结果寄存器数组
  - 每个线程持有 2 个 32 位字, 共 8 字节.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [组合 · 核对一个 warp 的寄存器总容量](registers.cpp)
  - 32 个线程的寄存器合计容纳 A 的 16×16, B 的 8×16 和 C 的 16×8 个半精度值.
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [MMA_Traits · 从操作类型读取矩阵形状](mma_traits.cpp)
  - `MMA_Traits` 描述乘加指令的形状和分工
  - Shape_MNK 给出 16 行、8 列和长度 16 的归约轴.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp), [size.cpp](../layout/size.cpp)

- [ ] [MMA_Atom · 读取乘加原子需要的线程数](mma_atom.cpp)
  - `MMA_Atom` 把单条乘加操作封装为基本单元
  - ThrID 布局覆盖 32 个线程.
  - 先修 [mma_traits.cpp](mma_traits.cpp)

- [ ] [make_tiled_mma · 从单个原子构造乘加计划](make_tiled_mma.cpp)
  - `make_tiled_mma` 将基本单元组织为线程协作的乘加布局
  - 默认布局占用一个 warp, 即 32 个线程.
  - 先修 [mma_atom.cpp](mma_atom.cpp)

- [ ] [tile_size · 读取三个轴的覆盖范围](tile_size.cpp)
  - `tile_size` 读取乘加布局在指定轴上覆盖的元素数
  - 一个 warp 覆盖 16×8 的输出和长度 16 的归约轴.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp)

- [ ] [partition_C · 线程持有的输出视图](partition_c.cpp)
  - `partition_C` 取得线程负责的输出视图
  - 每个线程负责 4 个元素, 通过视图写入会改变原存储.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [get_slice.cpp](get_slice.cpp)

- [ ] [partition_fragment_C · 私有输出片段](partition_fragment_c.cpp)
  - `partition_fragment_C` 创建该线程独立的输出片段
  - 修改线程持有的 4 元素片段, 原存储保持不变.
  - 先修 [partition_c.cpp](partition_c.cpp)

- [ ] [组合 · 核对输出覆盖和片段大小](mma_coverage.cpp)
  - 32 个线程各负责 4 个输出, 16×8 个位置恰好各覆盖一次.
  - 先修 [partition_fragment_c.cpp](partition_fragment_c.cpp)

- [ ] [partition_fragment_A · 左输入的私有片段](partition_fragment_a.cpp)
  - `partition_fragment_A` 为线程分配 A 的输入片段
  - 一个 warp 分摊 16×16 个半精度输入, 单线程有 8 个元素.
  - 先修 [partition_c.cpp](partition_c.cpp)

- [ ] [SM75_U32x4_LDSM_N · 共享内存加载的目标宽度](ldsm.cpp)
  - `SM75_U32x4_LDSM_N` 按非转置方式从共享内存加载矩阵片段的操作类型
  - 每个线程接收 4 个 32 位字, 等于 8 个半精度元素.
  - 先修 [d_registers.cpp](d_registers.cpp)

- [ ] [make_tiled_copy_A · 由乘加分工推导左输入加载计划](make_tiled_copy_a.cpp)
  - `make_tiled_copy_A` 根据乘加的 A 操作数推导搬运布局
  - 复制计划和乘加计划使用相同的 32 个线程.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [ldsm.cpp](ldsm.cpp), [copy_atom.cpp](copy_atom.cpp)

- [ ] [retile_D · 重排片段视图](retile_d.cpp)
  - `retile_D` 按复制目标的索引方式查看同一片段
  - 用目标视图写入第一个元素, 原片段随之变化. 两个视图都有 8 个元素.
  - 先修 [partition_fragment_a.cpp](partition_fragment_a.cpp), [make_tiled_copy_a.cpp](make_tiled_copy_a.cpp)
