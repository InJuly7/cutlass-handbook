# 复制与乘加原子

先看单次操作, 再把它组织成线程布局. 组合实验只复用已有原语.

MMA 操作类型按目标架构、M×N×K、D/A/B/C 类型和输入布局命名。单 warp 示例把寄存器按操作要求打包，并核对所有 lane 的输出。XORPOPC 示例使用 sm_80 编译，检查生成的 PTX。

- [ ] [UniversalCopy · 指定一次赋值的访问类型](universal_copy.cpp)
  - `UniversalCopy` 用指定访问类型做一次普通赋值
  - 把一个 int 从 src 复制到 dst, 源值不变.
  - 先修 [copy.cpp](../algorithm/copy.cpp)

- [ ] [Copy_Traits · 查看一次复制的线程数和位布局](copy_traits.cpp)
  - `Copy_Traits` 描述复制操作的参与线程、源位布局和目标位布局. 布局中的值按位计数.
  - UniversalCopy<int> 由一个线程复制一个 int. 源和目标各有 32 位, 并非 32 个 int.
  - 先修 [universal_copy.cpp](universal_copy.cpp), [size.cpp](../layout/size.cpp)

- [ ] [Copy_Atom · 一次操作对应多少个值](copy_atom.cpp)
  - `Copy_Atom` 把一次复制操作和元素类型绑定
  - 同为 float 元素, 标量访问取一个值, 16 字节访问取四个值.
  - Copy_Atom 也可接收显式 Copy_Traits. 将 32 位访问解释为 half_t 时一次对应两个值.
  - 先修 [universal_copy.cpp](universal_copy.cpp), [aligned_array.cpp](../../cutlass/numeric/aligned_array.cpp), [copy_traits.cpp](copy_traits.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [make_tiled_copy · 把线程布局和值布局组合为复制计划](make_tiled_copy.cpp)
  - `make_tiled_copy` 组合复制原子、线程布局和值布局
  - 4 个线程各负责 2 个值. size(plan) 得到线程数 4, 不会发起搬运.
  - 用二维线程布局 (8,4) 配合值布局 (1,8). 每个线程沿第二轴取 8 个连续 half, 总线程数仍为 32.
  - 先修 [copy_atom.cpp](copy_atom.cpp), [size.cpp](../layout/size.cpp), [uint128.cpp](../tensor/uint128.cpp)

- [ ] [Copy_Atom::NumValSrc · 读取单次复制的源向量宽度](copy_atom_num_val_src.cpp)
  - `Copy_Atom::NumValSrc` 以源元素数表示每个原子线程的操作宽度
  - 16 字节操作以 half_t 为复制元素时读取 8 个值。
  - TiledCopy 继承原子的宽度。32 个线程的分工在此仍保留每个原子线程 8 个源值。
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp)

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
  - 也可以先实例化 MMA_Traits, 再传给 MMA_Atom. 这两种写法得到的线程数相同.
  - 先修 [mma_traits.cpp](mma_traits.cpp)

- [ ] [make_tiled_mma · 从单个原子构造乘加计划](make_tiled_mma.cpp)
  - `make_tiled_mma` 将基本单元组织为线程协作的乘加布局
  - 默认布局占用一个 warp, 即 32 个线程.
  - 第二个参数指定原子的线程布局, 第三个参数描述各轴覆盖. 这里扩大 N 轴覆盖, 线程数仍为 32.
  - 先修 [mma_atom.cpp](mma_atom.cpp), [tile.cpp](../tensor/tile.cpp)

- [ ] [TiledMMA · 从返回值推导乘加计划类型](tiled_mma.cpp)
  - `TiledMMA` 把乘加原子、线程布局和各轴的排布描述组合成计划类型. make_tiled_mma 返回这个类型的对象.
  - 显式指定三个模板参数得到的类型与 decltype(make_tiled_mma(...)) 相同.
  - 静态计划可以按类型重新构造. 一个 warp 仍有 32 个线程, 不会因构造对象而启动设备计算.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp)

- [ ] [TiledMMA::AtomLayoutC_TV · 读取累加原子的线程和值布局](tiled_mma_atom_layout_c_tv.cpp)
  - `TiledMMA::AtomLayoutC_TV` 返回累加原子内从逻辑线程和值到输出元素偏移的布局
  - SM80 16×8 乘加的原子布局使用 32 线程，每线程持有四个输出值，同一行由四个 lane 分工。
  - 先修 [tiled_mma.cpp](tiled_mma.cpp), [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [tile_size · 读取三个轴的覆盖范围](tile_size.cpp)
  - `tile_size` 读取乘加布局在指定轴上覆盖的元素数
  - 一个 warp 覆盖 16×8 的输出和长度 16 的归约轴.
  - 同样的 32 个线程, 显式设置 N 的覆盖为 16 后 tile_size<1> 从 8 变为 16.
  - 用 2×2 个 warp 对比两个参数. 线程布局把参与线程数增加到 128, 再把 N 的覆盖从 16 扩到 32, 线程数保持不变. 这里只在主机检查布局.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp)

- [ ] [print · 查看乘加布局](print.cpp)
  - `print` 输出对象的结构信息. 对 TiledMMA 可查看线程布局、覆盖描述和指令形状.
  - 输出中的 ThrLayoutVMNK 包含 32 个线程, 指令形状为 16×8×16. 不执行乘加.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp)

- [ ] [print_latex · 绘制线程和值的分块映射](print_latex.cpp)
  - `print_latex` 将分块复制或乘加计划的线程和值映射写成 LaTeX TikZ 源码
  - TiledCopy 的两个 TikZ 网格分别描述源和目的位置。
  - TiledMMA 的三个 TikZ 网格分别描述输出 C、输入 A 和输入 B。
  - 这里两个计划都使用 32 个线程。无参数时输出复制图，传入 mma 时输出乘加图。
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [make_tiled_mma.cpp](make_tiled_mma.cpp)

- [ ] [partition_A · 定位线程的左输入](partition_a.cpp)
  - `partition_A` 按乘加计划把 A(M,K) 映射为当前线程的输入视图. 附加的块编号轴仍保留在末尾.
  - 每个线程在每个块中持有 8 个位置. 两个块内的同一位置沿 K 相差 16, 32 个线程合计覆盖所有坐标一次.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [get_slice.cpp](get_slice.cpp), [local_tile.cpp](../tensor/local_tile.cpp)

- [ ] [partition_B · 定位线程的右输入](partition_b.cpp)
  - `partition_B` 按乘加计划把 B(N,K) 映射为当前线程的输入视图. 附加的块编号轴仍保留在末尾.
  - 每个线程在每个块中持有 4 个位置. 两个块内的同一位置沿 K 相差 16, 32 个线程合计覆盖所有坐标一次.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [get_slice.cpp](get_slice.cpp), [local_tile.cpp](../tensor/local_tile.cpp)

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
  - 用 partition_A 访问原值, 用 partition_fragment_A 暂存. 修改片段不会改变原视图.
  - 先修 [partition_c.cpp](partition_c.cpp), [partition_a.cpp](partition_a.cpp), [copy.cpp](../algorithm/copy.cpp)

- [ ] [partition_fragment_B · 右输入的私有片段](partition_fragment_b.cpp)
  - `partition_fragment_B` 为当前线程按 B 的分工创建独立片段. 创建时不读取原矩阵的值.
  - partition_B 返回原存储的视图, partition_fragment_B 提供 4 个独立元素. 复制后修改片段不会写回原矩阵.
  - 先修 [partition_b.cpp](partition_b.cpp), [copy.cpp](../algorithm/copy.cpp)

- [ ] [SM75_U32x4_LDSM_N · 共享内存加载的目标宽度](ldsm.cpp)
  - `SM75_U32x4_LDSM_N` 按非转置方式从共享内存加载矩阵片段的操作类型
  - 每个线程接收 4 个 32 位字, 等于 8 个半精度元素.
  - 先修 [d_registers.cpp](d_registers.cpp)

- [ ] [make_tiled_copy_A · 由乘加分工推导左输入加载计划](make_tiled_copy_a.cpp)
  - `make_tiled_copy_A` 根据乘加的 A 操作数推导搬运布局
  - 复制计划和乘加计划使用相同的 32 个线程.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [ldsm.cpp](ldsm.cpp), [copy_atom.cpp](copy_atom.cpp)

- [ ] [make_tiled_copy_B · 从 B 反推加载分工](make_tiled_copy_b.cpp)
  - `make_tiled_copy_B` 按乘加右输入的线程和值布局建立复制计划. B 的第一个轴是 N.
  - 单个 warp 的 8×16 右输入对应 32 个线程. 每线程的复制目标与 B 片段同为 4 个值.
  - N 的覆盖扩至 16 时, 每线程有 8 个 half, 恰好匹配一次 SM75_U32x4_LDSM_N 的目标宽度. 这里只核对布局, 不执行加载.
  - 先修 [partition_fragment_b.cpp](partition_fragment_b.cpp), [copy_atom.cpp](copy_atom.cpp), [partition_d.cpp](partition_d.cpp), [ldsm.cpp](ldsm.cpp), [tile_size.cpp](tile_size.cpp)

- [ ] [make_tiled_copy_C · 从输出反推写回分工](make_tiled_copy_c.cpp)
  - `make_tiled_copy_C` 按乘加输出的线程和值布局建立复制计划, 使复制目标与输出坐标一致.
  - 一次 32 位访问覆盖两个 half. 每个线程有 4 个输出, 对应两次访问.
  - 先修 [partition_fragment_c.cpp](partition_fragment_c.cpp), [copy_atom.cpp](copy_atom.cpp), [partition_d.cpp](partition_d.cpp)

- [ ] [retile_D · 重排片段视图](retile_d.cpp)
  - `retile_D` 按复制目标的索引方式查看同一片段
  - 用目标视图写入第一个元素, 原片段随之变化. 两个视图都有 8 个元素.
  - B 也能用 retile_D 获得复制目标. 源矩阵不变, 通过目标写入的数据只进入私有片段.
  - 先修 [partition_fragment_a.cpp](partition_fragment_a.cpp), [make_tiled_copy_a.cpp](make_tiled_copy_a.cpp), [partition_fragment_b.cpp](partition_fragment_b.cpp), [make_tiled_copy_b.cpp](make_tiled_copy_b.cpp)

- [ ] [retile_S · 用复制源的索引查看寄存器](retile_s.cpp)
  - `retile_S` 把已有片段重解释为复制操作的源视图, 保留底层存储.
  - 通过源视图清零后原片段也为零, 输出矩阵仍是原值. retile_S 没有写出数据.
  - 先修 [make_tiled_copy_c.cpp](make_tiled_copy_c.cpp), [clear.cpp](../algorithm/clear.cpp)

- [ ] [组合 · 合并源视图的两个重复轴](grouped_view.cpp)
  - 一个线程有 4 个基本输出位置, 沿 M 和 N 各重复两次. 合并后可以按一个下标遍历四组, 每次只清除一组.
  - 先修 [retile_s.cpp](retile_s.cpp), [group_modes.cpp](../tensor/group_modes.cpp), [underscore.cpp](../tensor/underscore.cpp)

- [ ] [组合 · 区分乘加的输入片段和输出片段](mma_accumulate.cu)
  - gemm(mma,D,A,B,C) 读取旧 C 并写入 D. 每个线程用 8 个 A 值、4 个 B 值和 4 个 C 值参与一个 warp 的乘加.
  - 所有 A 值为 2, B 值为 3, C 初值为 5. K 为 16, 独立输出为 101. 再让输出和累加输入共用 D, 结果为 197, 原 C 仍为 5.
  - 先修 [partition_fragment_a.cpp](partition_fragment_a.cpp), [partition_fragment_b.cpp](partition_fragment_b.cpp), [partition_fragment_c.cpp](partition_fragment_c.cpp), [gemm.cpp](../algorithm/gemm.cpp)

- [ ] [UniversalFMA · 用标量乘加作为操作原子](universal_fma.cpp)
  - `UniversalFMA` 接受结果、左输入、右输入和累加值四种类型, 对每组标量计算 a×b+c.
  - 传入 2、3 和 5 得到 11, 累加输入保持为 5.
  - 先修 [mma_atom.cpp](mma_atom.cpp), [gemm.cpp](../algorithm/gemm.cpp)

- [ ] [make_fragment_C · 由输出视图构造累加片段](make_fragment_c.cpp)
  - `make_fragment_C` 以已分好的输出视图为输入, 创建本线程的私有片段.
  - 输出视图有 4 个元素, 寄存器片段有同样的元素数. 写片段不会修改输出视图.
  - 先修 [partition_fragment_c.cpp](partition_fragment_c.cpp), [fill.cpp](../algorithm/fill.cpp)

- [ ] [get_layoutB_TV · 把线程编号和槽位映射到 B 的偏移](get_layout_b_tv.cpp)
  - `get_layoutB_TV` 导出 TiledMMA 对 B 的线程和值布局, 参考偏移以紧凑的 N、K 轴为序.
  - 一个 warp 的所有槽位与 partition_B 返回的线性索引逐项一致.
  - 先修 [partition_b.cpp](partition_b.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp)

- [ ] [get_layoutC_TV · 把线程编号和槽位映射到 C 的偏移](get_layout_c_tv.cpp)
  - `get_layoutC_TV` 导出 TiledMMA 对 C 的线程和值布局, 参考偏移以紧凑的 M、N 轴为序.
  - 一个 warp 的所有槽位与 partition_C 返回的线性索引逐项一致.
  - 先修 [partition_c.cpp](partition_c.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp)

- [ ] [SM80_16x8x16_F32F16F16F32_TN · F16 输入与 FP32 累加](sm80_mma_f16_f32.cu)
  - `SM80_16x8x16_F32F16F16F32_TN` 用一个 warp 计算 16×8×16 的矩阵乘加, 在 FP32 中读写累加器.
  - 每项输入都为 0.25. 从 4096.25 开始, 两次 K=16 的乘加分别得到 4097.25 和 4098.25, 保留 FP32 小数.
  - 先修 [mma_accumulate.cu](mma_accumulate.cu), [value_type.cpp](../tensor/value_type.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [SM80_16x8x16_F32BF16BF16F32_TN · BF16 输入与 FP32 累加](sm80_mma_bf16_f32.cu)
  - `SM80_16x8x16_F32BF16BF16F32_TN` 用一个 warp 计算 16×8×16 的矩阵乘加, 在 FP32 中读写累加器.
  - 每项输入都为 0.25. 从 4096.25 开始, 两次 K=16 的乘加分别得到 4097.25 和 4098.25, 保留 FP32 小数.
  - 先修 [mma_accumulate.cu](mma_accumulate.cu), [value_type.cpp](../tensor/value_type.cpp), [bf16.cpp](../../cutlass/numeric/bf16.cpp), [sm80_mma_f16_f32.cu](sm80_mma_f16_f32.cu)

- [ ] [SM75_U16x8_LDSM_T · 按转置映射读取四块共享矩阵](ldsm_transpose_x4.cu)
  - `SM75_U16x8_LDSM_T` 一个 warp 从共享内存加载四个 8×8 的 16 位矩阵, 转置 lane 和寄存器值之间的对应关系.
  - 给共享矩阵填入与行列有关的值. 通过寄存器分片写入另一种物理布局, 逐项检查逻辑坐标保持.
  - 先修 [ldsm.cpp](ldsm.cpp), [partition_s.cpp](partition_s.cpp), [partition_d.cpp](partition_d.cpp), [make_fragment_like.cpp](../algorithm/make_fragment_like.cpp), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp)

- [ ] [partition_shape_A · 预先计算 A 的线程分片形状](partition_shape_a.cpp)
  - `partition_shape_A` 只给定 TiledMMA 和 A 的逻辑形状, 计算每个线程的 A 子视图形状.
  - 比较带 3 个 stage 的三维 tile 与实际 partition_A. 逐线程核对形状, K 轴缩短时每线程分片变小.
  - 先修 [partition_a.cpp](partition_a.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp), [shape_of.cpp](../layout/shape_of.cpp)

- [ ] [partition_shape_B · 按 MMA 计划推导 B 的分片形状](partition_shape_b.cpp)
  - `partition_shape_B` 输入逻辑形状, 保留额外模式并返回线程分片形状.
  - 对带两个附加槽的 B 视图, 逐个核对一个 warp 各线程实际分片与预计算结果.
  - 先修 [partition_b.cpp](partition_b.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp), [shape_of.cpp](../layout/shape_of.cpp), [partition_shape_a.cpp](partition_shape_a.cpp)

- [ ] [partition_shape_C · 按 MMA 计划推导 C 的分片形状](partition_shape_c.cpp)
  - `partition_shape_C` 输入逻辑形状, 保留额外模式并返回线程分片形状.
  - 对带两个附加槽的 C 视图, 逐个核对一个 warp 各线程实际分片与预计算结果.
  - 先修 [partition_c.cpp](partition_c.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp), [shape_of.cpp](../layout/shape_of.cpp), [partition_shape_a.cpp](partition_shape_a.cpp)

- [ ] [SM100_TMEM_LOAD_32dp32b1x · 识别 32 数据通道 TMEM 加载的寄存器约定](sm100_tmem_load_32dp32b1x.cpp)
  - `SM100_TMEM_LOAD_32dp32b1x` 一个 warp 从 32 个 TMEM 数据通道各取一个 32 位值. 每个线程产生一个 32 位目的寄存器.
  - 在主机检查源地址和每线程目的寄存器的类型及数量. 执行加载指令需要支持 TMEM 的设备.
  - 先修 [copy.cpp](../algorithm/copy.cpp)

- [ ] [make_tmem_copy · 将 TMEM view 分解为复制计划](make_tmem_copy.cpp)
  - `make_tmem_copy` 根据访问 atom 和 TMEM 布局生成 TiledCopy, 为每个线程给出 TMEM 源及寄存器目标的分片.
  - 检查 128×4 累加器的 4 个 warp. 同一 warp 共享源地址组, 各 lane 对应不同的目标行. 主机只演算映射.
  - 先修 [sm100_tmem_load_32dp32b1x.cpp](sm100_tmem_load_32dp32b1x.cpp), [make_tmem_ptr.cpp](../tensor/make_tmem_ptr.cpp), [copy_atom.cpp](copy_atom.cpp), [tile_size.cpp](tile_size.cpp), [partition_s.cpp](partition_s.cpp), [partition_d.cpp](partition_d.cpp), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [get_slice.cpp](get_slice.cpp)

- [ ] [DefaultCopy · 用默认复制策略处理动态步长](default_copy.cpp)
  - `DefaultCopy` 选择对地址和动态步长没有额外向量对齐前提的自动复制策略.
  - 从步长 2 的视图复制到偏移一格、步长 2 的视图, 核对目标及空隙.
  - 先修 [copy.cpp](../algorithm/copy.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp)

- [ ] [TiledCopy · 把复制计划表示为具名类型](tiled_copy_type.cpp)
  - `TiledCopy` 用复制 atom、线程和值到坐标的布局、tile 形状描述整体复制计划.
  - 显式构造复制计划, 对照 make_tiled_copy 返回类型, 验证切片覆盖整个 2×2 tile.
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [get_slice.cpp](get_slice.cpp), [partition_s.cpp](partition_s.cpp), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [TiledCopy::AtomLayoutSrc · 读取原子源布局](tiled_copy_atom_layout_src.cpp)
  - `TiledCopy::AtomLayoutSrc` 返回原子内部从线程和值到源元素偏移的 CuTe 布局
  - 对同一个 32 线程分块计划，标量原子的源布局为 1 线程 × 1 值，16 字节原子的源布局为 1 线程 × 8 个 half_t。
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [tiled_copy_type.cpp](tiled_copy_type.cpp)

- [ ] [TiledCopy::AtomLayoutDst · 读取原子目标布局](tiled_copy_atom_layout_dst.cpp)
  - `TiledCopy::AtomLayoutDst` 返回原子内部从线程和值到目标元素偏移的 CuTe 布局
  - 对同一个 32 线程分块计划，标量原子的目标布局为 1 线程 × 1 值，16 字节原子的目标布局为 1 线程 × 8 个 half_t。
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [tiled_copy_type.cpp](tiled_copy_type.cpp)

- [ ] [TiledCopy::AtomLayoutRef · 读取原子参考布局](tiled_copy_atom_layout_ref.cpp)
  - `TiledCopy::AtomLayoutRef` 返回原子内部从线程和值到参考元素偏移的 CuTe 布局
  - 对同一个 32 线程分块计划，标量原子的参考布局为 1 线程 × 1 值，16 字节原子的参考布局为 1 线程 × 8 个 half_t。
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [tiled_copy_type.cpp](tiled_copy_type.cpp)

- [ ] [TiledCopy::AtomNumThr · 读取原子的参与线程数](tiled_copy_atom_num_thr.cpp)
  - `TiledCopy::AtomNumThr` 从复制原子的参考布局取得参与线程数，用静态整数类型表示
  - 标量和 16 字节原子各由一个逻辑线程执行。组织成 32 线程的分块计划后，每个原子的线程数仍为 1。
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [tiled_copy_type.cpp](tiled_copy_type.cpp)

- [ ] [TiledCopy::AtomNumVal · 读取原子的参考布局的值轴长度](tiled_copy_atom_num_val.cpp)
  - `TiledCopy::AtomNumVal` 从复制原子的参考布局取得参考布局的值轴长度，用静态整数类型表示
  - 参考布局的值数由操作宽度和元素类型确定。标量原子对应 1 个 half_t，16 字节原子对应 8 个。
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [tiled_copy_type.cpp](tiled_copy_type.cpp)

- [ ] [ThrCopy · 显式表达复制计划中某个线程的视图](thr_copy.cpp)
  - `ThrCopy` 以整体 TiledCopy 与线程索引为类型参数, 从线程视角获取源或目标分片.
  - 构造线程 2 的视图, 核对它与 get_slice(2) 表示同一类型和分片.
  - 先修 [tiled_copy_type.cpp](tiled_copy_type.cpp), [partition_d.cpp](partition_d.cpp)

- [ ] [cute::ThrMMA · 用具名类型表示 MMA 的线程切片](thr_mma.cpp)
  - `cute::ThrMMA` 把 TiledMMA 与线程坐标绑定为一个对象，后续可用它划分操作数。
  - 两个 lane 的 ThrMMA 类型相同，但切出的输出坐标各自不同。
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [get_slice.cpp](get_slice.cpp), [partition_c.cpp](partition_c.cpp), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [tile_shape · 查询 TiledMMA 的 M、N、K 覆盖](tile_shape.cpp)
  - `tile_shape` 由 MMA 原子的形状、线程分块和可选置换求得逻辑 tile 的 M、N、K.
  - 同一 16×8×16 原子沿 N 放两个线程组, 查询结果只扩大 N 维.
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [get.cpp](../layout/get.cpp), [shape.cpp](../layout/shape.cpp)

- [ ] [make_tiled_copy_S · 为新复制原子沿用源分工](make_tiled_copy_s.cpp)
  - `make_tiled_copy_S` 用已有 TiledCopy 的源线程和值坐标以及原 tile 形状建立新复制计划.
  - 对具有源、目标不对称分工的矩阵加载, 逐个比较新复制的坐标与参考复制的源坐标.
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [ldsm.cpp](ldsm.cpp), [partition_s.cpp](partition_s.cpp), [partition_d.cpp](partition_d.cpp), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [shape.cpp](../layout/shape.cpp), [stride_type.cpp](../layout/stride_type.cpp)

- [ ] [make_tiled_copy_D · 为新复制原子沿用目标分工](make_tiled_copy_d.cpp)
  - `make_tiled_copy_D` 用已有 TiledCopy 的目标线程和值坐标以及原 tile 形状建立新复制计划.
  - 对具有源、目标不对称分工的矩阵加载, 逐个比较新复制的坐标与参考复制的目标坐标.
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [ldsm.cpp](ldsm.cpp), [partition_s.cpp](partition_s.cpp), [partition_d.cpp](partition_d.cpp), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [shape.cpp](../layout/shape.cpp), [stride_type.cpp](../layout/stride_type.cpp)

- [ ] [tile_size_mnk · 读取 TiledMMA 单个轴的 tile 大小](tile_size_mnk.cpp)
  - `tile_size_mnk` 以模板索引读取 TiledMMA 的 M、N 或 K 覆盖范围, 结果可用于编译期分片.
  - 把同一 MMA 原子沿 N 轴复制三次, 核对 M、K 保留原尺寸而 N 扩展到 24.
  - 先修 [tile_shape.cpp](tile_shape.cpp), [layout.cpp](../layout/layout.cpp)

- [ ] [SM70_8x8x4_F16F16F16F16_NN · 8×8×4 FP16 输入和累加](mma_sm70_8x8x4_f16f16f16f16_nn.cu)
  - `SM70_8x8x4_F16F16F16F16_NN` 8×8×4 FP16 输入和累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 NN 排列.
  - A 全为 0.5、B 全为 2、C 全为 0.5，验证 FP16 输出为 4.5 的成对寄存器表示.
  - NN 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 1 和 8.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp), [mma_traits.cpp](mma_traits.cpp)

- [ ] [SM70_8x8x4_F16F16F16F16_NT · 8×8×4 FP16 输入和累加](mma_sm70_8x8x4_f16f16f16f16_nt.cu)
  - `SM70_8x8x4_F16F16F16F16_NT` 8×8×4 FP16 输入和累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 NT 排列.
  - A 全为 0.5、B 全为 2、C 全为 0.5，验证 FP16 输出为 4.5 的成对寄存器表示.
  - NT 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 1 和 1.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp), [mma_traits.cpp](mma_traits.cpp)

- [ ] [SM70_8x8x4_F16F16F16F16_TN · 8×8×4 FP16 输入和累加](mma_sm70_8x8x4_f16f16f16f16_tn.cu)
  - `SM70_8x8x4_F16F16F16F16_TN` 8×8×4 FP16 输入和累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 TN 排列.
  - A 全为 0.5、B 全为 2、C 全为 0.5，验证 FP16 输出为 4.5 的成对寄存器表示.
  - TN 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 8 和 8.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp), [mma_traits.cpp](mma_traits.cpp)

- [ ] [SM70_8x8x4_F16F16F16F16_TT · 8×8×4 FP16 输入和累加](mma_sm70_8x8x4_f16f16f16f16_tt.cu)
  - `SM70_8x8x4_F16F16F16F16_TT` 8×8×4 FP16 输入和累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 TT 排列.
  - A 全为 0.5、B 全为 2、C 全为 0.5，验证 FP16 输出为 4.5 的成对寄存器表示.
  - TT 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 8 和 1.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp), [mma_traits.cpp](mma_traits.cpp)

- [ ] [SM70_8x8x4_F32F16F16F32_NN · 8×8×4 F16F16 输入与 FP32 累加](mma_sm70_8x8x4_f32f16f16f32_nn.cu)
  - `SM70_8x8x4_F32F16F16F32_NN` 8×8×4 F16F16 输入与 FP32 累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 NN 排列.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 4 项相加的精确结果.
  - NN 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 1 和 8.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp), [mma_traits.cpp](mma_traits.cpp)

- [ ] [SM70_8x8x4_F32F16F16F32_NT · 8×8×4 F16F16 输入与 FP32 累加](mma_sm70_8x8x4_f32f16f16f32_nt.cu)
  - `SM70_8x8x4_F32F16F16F32_NT` 8×8×4 F16F16 输入与 FP32 累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 NT 排列.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 4 项相加的精确结果.
  - NT 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 1 和 1.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp), [mma_traits.cpp](mma_traits.cpp)

- [ ] [SM70_8x8x4_F32F16F16F32_TN · 8×8×4 F16F16 输入与 FP32 累加](mma_sm70_8x8x4_f32f16f16f32_tn.cu)
  - `SM70_8x8x4_F32F16F16F32_TN` 8×8×4 F16F16 输入与 FP32 累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 TN 排列.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 4 项相加的精确结果.
  - TN 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 8 和 8.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp), [mma_traits.cpp](mma_traits.cpp)

- [ ] [SM70_8x8x4_F32F16F16F32_TT · 8×8×4 F16F16 输入与 FP32 累加](mma_sm70_8x8x4_f32f16f16f32_tt.cu)
  - `SM70_8x8x4_F32F16F16F32_TT` 8×8×4 F16F16 输入与 FP32 累加的 quadpair 设备操作类型，一个 warp 运行多个 quadpair，按 TT 排列.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 4 项相加的精确结果.
  - TT 变体的 A、B 每线程值模式各向前移动一步时，布局偏移分别为 8 和 1.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp), [mma_traits.cpp](mma_traits.cpp)

- [ ] [SM75_16x8x8_F32F16F16F32_TN · 16×8×8 F16F16 输入与 FP32 累加](mma_sm75_16x8x8_f32f16f16f32_tn.cu)
  - `SM75_16x8x8_F32F16F16F32_TN` 16×8×8 F16F16 输入与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 8 项相加的精确结果.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM75_8x8x16_S32S8S8S32_TN · 8×8×16 S8×S8 整数累加](mma_sm75_8x8x16_s32s8s8s32_tn.cu)
  - `SM75_8x8x16_S32S8S8S32_TN` 8×8×16 S8×S8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=-3，验证每个累加结果的 32 位表示等于 3+16×(-2)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x128_S32U1U1S32_TN_ANDPOPC · 16×8×128 按位与并计数](mma_sm80_16x8x128_s32u1u1s32_tn_andpopc.cu)
  - `SM80_16x8x128_S32U1U1S32_TN_ANDPOPC` 16×8×128 按位与并计数的设备操作类型，按 TN 排列做矩阵乘加.
  - 用重复位型 0011 与 0101 验证 按位与并计数，再加上初始累加值 3，结果为 35.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x128_S32U1U1S32_TN_XORPOPC · 16×8×128 异或并计数](mma_sm80_16x8x128_s32u1u1s32_tn_xorpopc.cu)
  - `SM80_16x8x128_S32U1U1S32_TN_XORPOPC` 16×8×128 异或并计数的设备操作类型，按 TN 排列做矩阵乘加.
  - 用重复位型 0011 与 0101 验证 异或并计数，再加上初始累加值 3，结果为 67.
  - 用 sm_80 生成 PTX 并核对 xor.popc 指令. 固定 CUTLASS 的该包装只在较早架构启用.
  - CUDA 目标架构 `sm_80`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x16_S32S8S8S32_TN · 16×8×16 S8×S8 整数累加](mma_sm80_16x8x16_s32s8s8s32_tn.cu)
  - `SM80_16x8x16_S32S8S8S32_TN` 16×8×16 S8×S8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=-3，验证每个累加结果的 32 位表示等于 3+16×(-2)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x16_S32S8S8S32_TN_SATURATE · 16×8×16 带饱和的整数累加](mma_sm80_16x8x16_s32s8s8s32_tn_saturate.cu)
  - `SM80_16x8x16_S32S8S8S32_TN_SATURATE` 16×8×16 带饱和的整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 以接近 INT32_MAX 的 C 累加正贡献，验证 D 饱和到最大有符号整数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x16_S32S8U8S32_TN · 16×8×16 S8×U8 整数累加](mma_sm80_16x8x16_s32s8u8s32_tn.cu)
  - `SM80_16x8x16_S32S8U8S32_TN` 16×8×16 S8×U8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=253，验证每个累加结果的 32 位表示等于 3+16×(-2)×(253).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x16_S32U8S8S32_TN · 16×8×16 U8×S8 整数累加](mma_sm80_16x8x16_s32u8s8s32_tn.cu)
  - `SM80_16x8x16_S32U8S8S32_TN` 16×8×16 U8×S8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=254、B=-3，验证每个累加结果的 32 位表示等于 3+16×(254)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x16_S32U8U8S32_TN · 16×8×16 U8×U8 整数累加](mma_sm80_16x8x16_s32u8u8s32_tn.cu)
  - `SM80_16x8x16_S32U8U8S32_TN` 16×8×16 U8×U8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=254、B=253，验证每个累加结果的 32 位表示等于 3+16×(254)×(253).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x256_S32U1U1S32_TN_ANDPOPC · 16×8×256 按位与并计数](mma_sm80_16x8x256_s32u1u1s32_tn_andpopc.cu)
  - `SM80_16x8x256_S32U1U1S32_TN_ANDPOPC` 16×8×256 按位与并计数的设备操作类型，按 TN 排列做矩阵乘加.
  - 用重复位型 0011 与 0101 验证 按位与并计数，再加上初始累加值 3，结果为 67.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x256_S32U1U1S32_TN_XORPOPC · 16×8×256 异或并计数](mma_sm80_16x8x256_s32u1u1s32_tn_xorpopc.cu)
  - `SM80_16x8x256_S32U1U1S32_TN_XORPOPC` 16×8×256 异或并计数的设备操作类型，按 TN 排列做矩阵乘加.
  - 用重复位型 0011 与 0101 验证 异或并计数，再加上初始累加值 3，结果为 131.
  - 用 sm_80 生成 PTX 并核对 xor.popc 指令. 固定 CUTLASS 的该包装只在较早架构启用.
  - CUDA 目标架构 `sm_80`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32S4S4S32_TN · 16×8×32 S4×S4 整数累加](mma_sm80_16x8x32_s32s4s4s32_tn.cu)
  - `SM80_16x8x32_S32S4S4S32_TN` 16×8×32 S4×S4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=-3，验证每个累加结果的 32 位表示等于 3+32×(-2)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32S4U4S32_TN · 16×8×32 S4×U4 整数累加](mma_sm80_16x8x32_s32s4u4s32_tn.cu)
  - `SM80_16x8x32_S32S4U4S32_TN` 16×8×32 S4×U4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=13，验证每个累加结果的 32 位表示等于 3+32×(-2)×(13).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32S8S8S32_TN · 16×8×32 S8×S8 整数累加](mma_sm80_16x8x32_s32s8s8s32_tn.cu)
  - `SM80_16x8x32_S32S8S8S32_TN` 16×8×32 S8×S8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=-3，验证每个累加结果的 32 位表示等于 3+32×(-2)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32S8S8S32_TN_SATURATE · 16×8×32 带饱和的整数累加](mma_sm80_16x8x32_s32s8s8s32_tn_saturate.cu)
  - `SM80_16x8x32_S32S8S8S32_TN_SATURATE` 16×8×32 带饱和的整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 以接近 INT32_MAX 的 C 累加正贡献，验证 D 饱和到最大有符号整数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32S8U8S32_TN · 16×8×32 S8×U8 整数累加](mma_sm80_16x8x32_s32s8u8s32_tn.cu)
  - `SM80_16x8x32_S32S8U8S32_TN` 16×8×32 S8×U8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=253，验证每个累加结果的 32 位表示等于 3+32×(-2)×(253).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32U4S4S32_TN · 16×8×32 U4×S4 整数累加](mma_sm80_16x8x32_s32u4s4s32_tn.cu)
  - `SM80_16x8x32_S32U4S4S32_TN` 16×8×32 U4×S4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=14、B=-3，验证每个累加结果的 32 位表示等于 3+32×(14)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32U4U4S32_TN · 16×8×32 U4×U4 整数累加](mma_sm80_16x8x32_s32u4u4s32_tn.cu)
  - `SM80_16x8x32_S32U4U4S32_TN` 16×8×32 U4×U4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=14、B=13，验证每个累加结果的 32 位表示等于 3+32×(14)×(13).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32U8S8S32_TN · 16×8×32 U8×S8 整数累加](mma_sm80_16x8x32_s32u8s8s32_tn.cu)
  - `SM80_16x8x32_S32U8S8S32_TN` 16×8×32 U8×S8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=254、B=-3，验证每个累加结果的 32 位表示等于 3+32×(254)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x32_S32U8U8S32_TN · 16×8×32 U8×U8 整数累加](mma_sm80_16x8x32_s32u8u8s32_tn.cu)
  - `SM80_16x8x32_S32U8U8S32_TN` 16×8×32 U8×U8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=254、B=253，验证每个累加结果的 32 位表示等于 3+32×(254)×(253).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x4_F32TF32TF32F32_TN · 16×8×4 TF32TF32 输入与 FP32 累加](mma_sm80_16x8x4_f32tf32tf32f32_tn.cu)
  - `SM80_16x8x4_F32TF32TF32F32_TN` 16×8×4 TF32TF32 输入与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 4 项相加的精确结果.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x64_S32S4S4S32_TN · 16×8×64 S4×S4 整数累加](mma_sm80_16x8x64_s32s4s4s32_tn.cu)
  - `SM80_16x8x64_S32S4S4S32_TN` 16×8×64 S4×S4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=-3，验证每个累加结果的 32 位表示等于 3+64×(-2)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x64_S32S4U4S32_TN · 16×8×64 S4×U4 整数累加](mma_sm80_16x8x64_s32s4u4s32_tn.cu)
  - `SM80_16x8x64_S32S4U4S32_TN` 16×8×64 S4×U4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=13，验证每个累加结果的 32 位表示等于 3+64×(-2)×(13).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x64_S32U4S4S32_TN · 16×8×64 U4×S4 整数累加](mma_sm80_16x8x64_s32u4s4s32_tn.cu)
  - `SM80_16x8x64_S32U4S4S32_TN` 16×8×64 U4×S4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=14、B=-3，验证每个累加结果的 32 位表示等于 3+64×(14)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x64_S32U4U4S32_TN · 16×8×64 U4×U4 整数累加](mma_sm80_16x8x64_s32u4u4s32_tn.cu)
  - `SM80_16x8x64_S32U4U4S32_TN` 16×8×64 U4×U4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=14、B=13，验证每个累加结果的 32 位表示等于 3+64×(14)×(13).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x8_F16F16F16F16_TN · 16×8×8 FP16 输入和累加](mma_sm80_16x8x8_f16f16f16f16_tn.cu)
  - `SM80_16x8x8_F16F16F16F16_TN` 16×8×8 FP16 输入和累加的设备操作类型，按 TN 排列做矩阵乘加.
  - A 全为 0.5、B 全为 2、C 全为 0.5，验证 FP16 输出为 8.5 的成对寄存器表示.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x8_F32BF16BF16F32_TN · 16×8×8 BF16BF16 输入与 FP32 累加](mma_sm80_16x8x8_f32bf16bf16f32_tn.cu)
  - `SM80_16x8x8_F32BF16BF16F32_TN` 16×8×8 BF16BF16 输入与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 8 项相加的精确结果.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x8_F32F16F16F32_TN · 16×8×8 F16F16 输入与 FP32 累加](mma_sm80_16x8x8_f32f16f16f32_tn.cu)
  - `SM80_16x8x8_F32F16F16F32_TN` 16×8×8 F16F16 输入与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 8 项相加的精确结果.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_16x8x8_F32TF32TF32F32_TN · 16×8×8 TF32TF32 输入与 FP32 累加](mma_sm80_16x8x8_f32tf32tf32f32_tn.cu)
  - `SM80_16x8x8_F32TF32TF32F32_TN` 16×8×8 TF32TF32 输入与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - A 全为 0.5、B 全为 2，初始 FP32 值为 3.25，验证 8 项相加的精确结果.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x128_S32U1U1S32_TN_ANDPOPC · 8×8×128 按位与并计数](mma_sm80_8x8x128_s32u1u1s32_tn_andpopc.cu)
  - `SM80_8x8x128_S32U1U1S32_TN_ANDPOPC` 8×8×128 按位与并计数的设备操作类型，按 TN 排列做矩阵乘加.
  - 用重复位型 0011 与 0101 验证 按位与并计数，再加上初始累加值 3，结果为 35.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x128_S32U1U1S32_TN_XORPOPC · 8×8×128 异或并计数](mma_sm80_8x8x128_s32u1u1s32_tn_xorpopc.cu)
  - `SM80_8x8x128_S32U1U1S32_TN_XORPOPC` 8×8×128 异或并计数的设备操作类型，按 TN 排列做矩阵乘加.
  - 用重复位型 0011 与 0101 验证 异或并计数，再加上初始累加值 3，结果为 67.
  - 用 sm_80 生成 PTX 并核对 xor.popc 指令. 固定 CUTLASS 的该包装只在较早架构启用.
  - CUDA 目标架构 `sm_80`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x16_S32S8S8S32_TN · 8×8×16 S8×S8 整数累加](mma_sm80_8x8x16_s32s8s8s32_tn.cu)
  - `SM80_8x8x16_S32S8S8S32_TN` 8×8×16 S8×S8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=-3，验证每个累加结果的 32 位表示等于 3+16×(-2)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x16_S32S8S8S32_TN_SATURATE · 8×8×16 带饱和的整数累加](mma_sm80_8x8x16_s32s8s8s32_tn_saturate.cu)
  - `SM80_8x8x16_S32S8S8S32_TN_SATURATE` 8×8×16 带饱和的整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 以接近 INT32_MAX 的 C 累加正贡献，验证 D 饱和到最大有符号整数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x16_S32S8U8S32_TN · 8×8×16 S8×U8 整数累加](mma_sm80_8x8x16_s32s8u8s32_tn.cu)
  - `SM80_8x8x16_S32S8U8S32_TN` 8×8×16 S8×U8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=253，验证每个累加结果的 32 位表示等于 3+16×(-2)×(253).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x16_S32U8S8S32_TN · 8×8×16 U8×S8 整数累加](mma_sm80_8x8x16_s32u8s8s32_tn.cu)
  - `SM80_8x8x16_S32U8S8S32_TN` 8×8×16 U8×S8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=254、B=-3，验证每个累加结果的 32 位表示等于 3+16×(254)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x16_S32U8U8S32_TN · 8×8×16 U8×U8 整数累加](mma_sm80_8x8x16_s32u8u8s32_tn.cu)
  - `SM80_8x8x16_S32U8U8S32_TN` 8×8×16 U8×U8 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=254、B=253，验证每个累加结果的 32 位表示等于 3+16×(254)×(253).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x32_S32S4S4S32_TN · 8×8×32 S4×S4 整数累加](mma_sm80_8x8x32_s32s4s4s32_tn.cu)
  - `SM80_8x8x32_S32S4S4S32_TN` 8×8×32 S4×S4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=-3，验证每个累加结果的 32 位表示等于 3+32×(-2)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x32_S32S4U4S32_TN · 8×8×32 S4×U4 整数累加](mma_sm80_8x8x32_s32s4u4s32_tn.cu)
  - `SM80_8x8x32_S32S4U4S32_TN` 8×8×32 S4×U4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=-2、B=13，验证每个累加结果的 32 位表示等于 3+32×(-2)×(13).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x32_S32U4S4S32_TN · 8×8×32 U4×S4 整数累加](mma_sm80_8x8x32_s32u4s4s32_tn.cu)
  - `SM80_8x8x32_S32U4S4S32_TN` 8×8×32 U4×S4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=14、B=-3，验证每个累加结果的 32 位表示等于 3+32×(14)×(-3).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x32_S32U4U4S32_TN · 8×8×32 U4×U4 整数累加](mma_sm80_8x8x32_s32u4u4s32_tn.cu)
  - `SM80_8x8x32_S32U4U4S32_TN` 8×8×32 U4×U4 整数累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按输入符号解释 A=14、B=13，验证每个累加结果的 32 位表示等于 3+32×(14)×(13).
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM80_8x8x4_F64F64F64F64_TN · 8×8×4 FP64 输入和累加](mma_sm80_8x8x4_f64f64f64f64_tn.cu)
  - `SM80_8x8x4_F64F64F64F64_TN` 8×8×4 FP64 输入和累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 用带小数的 FP64 初始值核对输出低位精度.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM89_16x8x32_F32E4M3E4M3F32_TN · 16×8×32 E4M3×E4M3 与 FP32 累加](mma_sm89_16x8x32_f32e4m3e4m3f32_tn.cu)
  - `SM89_16x8x32_F32E4M3E4M3F32_TN` 16×8×32 E4M3×E4M3 与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按各自格式编码 0.5 和 1.5，每项 FP32 输出应为初始值 3.25 加上 32×0.75.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM89_16x8x32_F32E4M3E5M2F32_TN · 16×8×32 E4M3×E5M2 与 FP32 累加](mma_sm89_16x8x32_f32e4m3e5m2f32_tn.cu)
  - `SM89_16x8x32_F32E4M3E5M2F32_TN` 16×8×32 E4M3×E5M2 与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按各自格式编码 0.5 和 1.5，每项 FP32 输出应为初始值 3.25 加上 32×0.75.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM89_16x8x32_F32E5M2E4M3F32_TN · 16×8×32 E5M2×E4M3 与 FP32 累加](mma_sm89_16x8x32_f32e5m2e4m3f32_tn.cu)
  - `SM89_16x8x32_F32E5M2E4M3F32_TN` 16×8×32 E5M2×E4M3 与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按各自格式编码 0.5 和 1.5，每项 FP32 输出应为初始值 3.25 加上 32×0.75.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [SM89_16x8x32_F32E5M2E5M2F32_TN · 16×8×32 E5M2×E5M2 与 FP32 累加](mma_sm89_16x8x32_f32e5m2e5m2f32_tn.cu)
  - `SM89_16x8x32_F32E5M2E5M2F32_TN` 16×8×32 E5M2×E5M2 与 FP32 累加的设备操作类型，按 TN 排列做矩阵乘加.
  - 按各自格式编码 0.5 和 1.5，每项 FP32 输出应为初始值 3.25 加上 32×0.75.
  - CUDA 目标架构 `sm_90a`
  - 先修 [a_registers.cpp](a_registers.cpp), [b_registers.cpp](b_registers.cpp), [c_registers.cpp](c_registers.cpp), [d_registers.cpp](d_registers.cpp)

- [ ] [make_cotiled_copy · 从内存偏移反推复制原子的线程位置](make_cotiled_copy.cpp)
  - `make_cotiled_copy` 从内存偏移反推复制原子的线程位置
  - 把每 lane 的线程偏移附着到 8×4 行连续的布局. 检查 32 个单元素分片合起来覆盖整个 tile.
  - 先修 [copy_atom.cpp](copy_atom.cpp), [universal_copy.cpp](universal_copy.cpp), [partition_s.cpp](partition_s.cpp), [make_layout.cpp](../layout/make_layout.cpp)

- [ ] [make_tiled_copy_C_atom · 从 MMA 的 C 布局构造最小复制 tile](make_tiled_copy_c_atom.cpp)
  - `make_tiled_copy_C_atom` 从 MMA 的 C 布局构造最小复制 tile
  - 用单值复制原子保留每 lane 的首个 C 坐标, 检查覆盖的元素总数少于完整 C 布局.
  - 先修 [make_tiled_copy_c.cpp](make_tiled_copy_c.cpp), [universal_copy.cpp](universal_copy.cpp), [sm80_mma_f16_f32.cu](sm80_mma_f16_f32.cu), [partition_s.cpp](partition_s.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp), [tile_size.cpp](tile_size.cpp)

- [ ] [get_thr_layout_vmnk · 读取 TiledMMA 的四轴线程布局](get_thr_layout_vmnk.cpp)
  - `get_thr_layout_vmnk` 读取 TiledMMA 的四轴线程布局
  - 检查单个 SM80 MMA atom 对应 V 轴 32 线程、M/N/K 三个复制轴各为 1。
  - 先修 [mma_atom.cpp](mma_atom.cpp), [sm80_mma.cpp](sm80_mma.cpp), [make_tiled_mma.cpp](make_tiled_mma.cpp), [rank.cpp](../layout/rank.cpp), [size.cpp](../layout/size.cpp)

- [ ] [thr_size · 读取 TiledMMA 的总线程数和单轴线程数](thr_size.cpp)
  - `thr_size` 读取 TiledMMA 的总线程数和单轴线程数
  - 单 warp 的乘加布局总线程数为 32，V 轴占一个 warp，M 复制轴大小为 1。
  - 先修 [mma_atom.cpp](mma_atom.cpp), [sm80_mma.cpp](sm80_mma.cpp), [make_tiled_mma.cpp](make_tiled_mma.cpp)

- [ ] [MMA_Atom::ValTypeA · 读取 A 的逻辑元素类型](mma_atom_val_type_a.cpp)
  - `MMA_Atom::ValTypeA` 读取 A 的逻辑元素类型
  - 验证 A 的逻辑元素为有符号 8 位整数，输入寄存器的字宽为 32 位。
  - 先修 [mma_atom.cpp](mma_atom.cpp), [mma_sm80_16x8x32_s32s8u8s32_tn.cu](mma_sm80_16x8x32_s32s8u8s32_tn.cu), [a_registers.cpp](a_registers.cpp)

- [ ] [MMA_Atom::ValTypeB · 读取 B 的逻辑元素类型](mma_atom_val_type_b.cpp)
  - `MMA_Atom::ValTypeB` 读取 B 的逻辑元素类型
  - 验证 B 的无符号 8 位元素可与 A 的有符号元素配对，输入寄存器的字宽仍为 32 位。
  - 先修 [mma_atom.cpp](mma_atom.cpp), [mma_sm80_16x8x32_s32s8u8s32_tn.cu](mma_sm80_16x8x32_s32s8u8s32_tn.cu), [b_registers.cpp](b_registers.cpp)

- [ ] [MMA_Atom::ValTypeC · 读取 C 的逻辑元素类型](mma_atom_val_type_c.cpp)
  - `MMA_Atom::ValTypeC` 读取 C 的逻辑元素类型
  - 8 位整数输入的乘加使用 32 位有符号累加器。C 类型决定如何解释初始累加器。
  - 先修 [mma_atom.cpp](mma_atom.cpp), [mma_sm80_16x8x32_s32s8u8s32_tn.cu](mma_sm80_16x8x32_s32s8u8s32_tn.cu)

- [ ] [TiledMMA::AtomThrID · 读取单条 MMA 的局部参与者布局](tiled_mma_atom_thr_id.cpp)
  - `TiledMMA::AtomThrID` 读取单条 MMA 的局部参与者布局
  - 单条 SM80 atom 的局部布局枚举 32 个 lane，复制 atom 沿 M 排列时每个 atom 仍然各有 32 个 lane。
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [sm80_mma.cpp](sm80_mma.cpp), [size.cpp](../layout/size.cpp), [make_layout.cpp](../layout/make_layout.cpp), [make_shape.cpp](../layout/make_shape.cpp), [tiled_mma.cpp](tiled_mma.cpp)

- [ ] [TiledMMA::ThrLayoutVMNK · 读取完整 MMA 的四轴布局类型](tiled_mma_thr_layout_vmnk.cpp)
  - `TiledMMA::ThrLayoutVMNK` 读取完整 MMA 的四轴布局类型
  - 检查 (V,M,N,K) 的四个尺寸和两个 M 位置的 lane 编号，验证第二个 atom 的 lane 从 32 开始。
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [sm80_mma.cpp](sm80_mma.cpp), [size.cpp](../layout/size.cpp), [make_layout.cpp](../layout/make_layout.cpp), [make_shape.cpp](../layout/make_shape.cpp), [get_thr_layout_vmnk.cpp](get_thr_layout_vmnk.cpp), [tiled_mma.cpp](tiled_mma.cpp)

- [ ] [TiledMMA::AtomShape_MNK · 读取单条 MMA 的指令形状](tiled_mma_atom_shape_mnk.cpp)
  - `TiledMMA::AtomShape_MNK` 读取单条 MMA 的指令形状
  - 沿 M 复制两份 atom 后，AtomShape_MNK 仍为 (16,8,16)，整体 MMA 的 M 维为 32。
  - 先修 [make_tiled_mma.cpp](make_tiled_mma.cpp), [sm80_mma.cpp](sm80_mma.cpp), [size.cpp](../layout/size.cpp), [make_layout.cpp](../layout/make_layout.cpp), [make_shape.cpp](../layout/make_shape.cpp), [tile_size.cpp](tile_size.cpp), [tiled_mma.cpp](tiled_mma.cpp)

- [ ] [TiledCopy::Tiler_MN · 读取复制 tile 的坐标范围](tiled_copy_tiler_mn.cpp)
  - `TiledCopy::Tiler_MN` 读取复制 tile 的坐标范围
  - 2×2 的线程布局与 2×1 的每线程值布局共同复制 4×2 的坐标区域。
  - 同一个 32 线程布局配合 (1,1) 和 (1,2) 两种每线程值布局，分别覆盖 (8,4) 和 (8,8)。
  - 先修 [tiled_copy_type.cpp](tiled_copy_type.cpp), [size.cpp](../layout/size.cpp)

- [ ] [TiledCopy::TiledLayout_TV · 读取从线程和值到 tile 的布局](tiled_copy_tiled_layout_tv.cpp)
  - `TiledCopy::TiledLayout_TV` 读取从线程和值到 tile 的布局
  - 四条线程各复制两个值。验证 8 对 (线程, 值) 映射到 8 个互不重复的 tile 位置。
  - 32 个线程各复制两个值。比较两个计划的映射可以确认它们采用同一线程和值分工。
  - 先修 [tiled_copy_type.cpp](tiled_copy_type.cpp), [size.cpp](../layout/size.cpp)

- [ ] [TiledCopy::tidfrg_D · 将目标布局转成线程和片段坐标](tidfrg_d.cpp)
  - `TiledCopy::tidfrg_D` 把目标布局分为逻辑线程、每线程的片段和值及剩余 tile 坐标。
  - 对 4 线程每线程 2 元素的复制计划，用 16 个目标元素验证两个 tile 中的全部线程和值偏移。
  - 先修 [make_tiled_copy.cpp](make_tiled_copy.cpp), [partition_d.cpp](partition_d.cpp), [tiled_copy_type.cpp](tiled_copy_type.cpp)
