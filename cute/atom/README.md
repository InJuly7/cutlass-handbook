# 线程分工与指令粒度

Atom 描述一次操作的基本单位. TiledCopy 和 TiledMMA 指定多个线程怎样共同覆盖一块数据. 本章只检查布局和类型.

- [ ] [Copy_Atom / UniversalCopy / make_tiled_copy / partition_S / partition_D / get_thread_slice · 把复制分配给线程](make_tiled_copy.cpp)
  - `Copy_Atom` 把一次复制操作和元素类型绑定
  - `UniversalCopy` 用指定访问类型做一次普通赋值
  - `make_tiled_copy` 组合复制原子、线程布局和值布局
  - `partition_S` 取当前线程的源视图
  - `partition_D` 取对应的目标视图
  - `get_thread_slice` 按线程编号取得复制对象, 用它分别划分源和目标.
  - 2×2 的线程网格配合每线程 2×1 个值, 共覆盖 8 个元素. 线程 t 的片段包含 2t+1 和 2t+2.
  - 先修 [copy.cpp](../algorithm/copy.cpp), [local_partition.cpp](../tensor/local_partition.cpp)

- [ ] [get_slice / partition_S · 取出线程对应的源坐标](partition_s.cpp)
  - `get_slice` 按编号选取线程对应的操作对象
  - `partition_S` 将源端分工同样应用到坐标张量
  - 对 4×8 坐标只保留列号小于 5 的位置. 同一列的谓词跨行复用, 所有线程共保留 20 个位置.
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [AlignedArray / copy_if · 一组元素共用一个谓词](aligned_array.cpp)
  - `AlignedArray` 固定元素数和对齐要求, 可作为一次向量访问的类型
  - `copy_if` 接受 TiledCopy 时可按访问组设置谓词
  - Copy_Atom 用 AlignedArray 和 UniversalCopy 把连续 4 个 float 组成对齐的 128 位访问
  - partition_S 同步切分坐标和数据. 长度须为 4 的倍数, copy_if 每组只检查首坐标
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [copy_if_partition.cpp](../algorithm/copy_if_partition.cpp)

- [ ] [MMA_Traits / MMA_Atom / make_tiled_mma / partition_C / partition_fragment_C · 区分输出视图和私有片段](make_tiled_mma.cpp)
  - `MMA_Traits` 描述乘加指令的形状和分工
  - `MMA_Atom` 把单条乘加操作封装为基本单元
  - `make_tiled_mma` 将基本单元组织为线程协作的乘加布局
  - `partition_C` 取得线程负责的输出视图
  - `partition_fragment_C` 创建该线程独立的输出片段
  - MMA_Traits 取得 M,N,K, make_tiled_mma 用一个 warp 覆盖 16x8
  - partition_C 和 partition_fragment_C 分别给出共享视图和私有存储
  - 先修 [gemm.cpp](../algorithm/gemm.cpp), [make_tiled_copy.cpp](make_tiled_copy.cpp)

- [ ] [tile_size · 区分线程数和覆盖范围](tile_size.cpp)
  - `tile_size` 读取乘加布局在指定轴上覆盖的元素数
  - size 给出参与线程数. tile_size<0>, <1>, <2> 分别读取 M, N, K. 两种布局的 M 都是 32, 线程数分别为 64 和 128.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp)

- [ ] [make_tiled_copy_A / partition_fragment_A / retile_D · 重排片段视图](retile_d.cpp)
  - `make_tiled_copy_A` 根据乘加的 A 操作数推导搬运布局
  - `partition_fragment_A` 为线程分配 A 的输入片段
  - `retile_D` 按复制目标的索引方式查看同一片段
  - make_tiled_copy_A 从 MMA 反推加载分工
  - retile_D 只改变索引方式, 不发起共享内存加载
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp)

- [ ] [ARegisters / BRegisters / CRegisters / DRegisters · 从类型读取每线程寄存器数](registers.cpp)
  - `ARegisters` 单个线程提供的左输入寄存器数组
  - `BRegisters` 单个线程提供的右输入寄存器数组
  - `CRegisters` 累加输入的寄存器数组
  - `DRegisters` 结果寄存器数组
  - SM80 的 16x8x16 FP16 MMA 用 ARegisters 和 BRegisters 表示每个 lane 打包的输入
  - CRegisters 与 DRegisters 各用两个 32 位字, 对照 fma 参数顺序核算整个 warp 的元素数
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp)
