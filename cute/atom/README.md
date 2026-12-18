# 复制与乘加原子

先看单次操作, 再把它组织成线程布局. 组合实验只复用已有原语.

MMA 操作类型按目标架构, MxNxK, D/A/B/C 类型和输入布局命名. 单 warp 示例把寄存器按操作要求打包, 并核对所有 lane 的输出. XORPOPC 示例使用 sm_80 编译, 检查生成的 PTX.

- [ ] [UniversalCopy - 指定一次赋值的访问类型](universal_copy.cu)
  - `UniversalCopy` 用指定访问类型做一次普通赋值
  - 把一个 int 从 src 复制到 dst, 源值不变.
  - 先修 [copy.cu](../algorithm/copy.cu)

- [ ] [Copy_Traits - 复制操作的 traits 类型](copy_traits.cpp)
  - `Copy_Traits` 描述复制操作的参与线程, 源位布局和目标位布局. 布局中的值按位计数.
  - 用复制操作类型实例化 traits. 布局中的线程与位映射分别在后续成员实验观察.
  - 先修 [universal_copy.cu](universal_copy.cu), [size.cu](../layout/size.cu)

- [ ] [Copy_Traits::ThrID - 标量复制操作的参与线程数为 1](copy_traits_thr_id.cpp)
  - `Copy_Traits::ThrID` 标量复制操作的参与线程数为 1.
  - 标量复制操作的参与线程数为 1.
  - 先修 [copy_traits.cpp](copy_traits.cpp)

- [ ] [Copy_Traits::SrcLayout - 32 位 int 的源布局中每线程负责 32 个 bit](copy_traits_src_layout.cpp)
  - `Copy_Traits::SrcLayout` 32 位 int 的源布局中每线程负责 32 个 bit.
  - 32 位 int 的源布局中每线程负责 32 个 bit.
  - 先修 [copy_traits.cpp](copy_traits.cpp)

- [ ] [Copy_Traits::DstLayout - 32 位 int 的目标布局中每线程负责 32 个 bit](copy_traits_dst_layout.cpp)
  - `Copy_Traits::DstLayout` 32 位 int 的目标布局中每线程负责 32 个 bit.
  - 32 位 int 的目标布局中每线程负责 32 个 bit.
  - 先修 [copy_traits.cpp](copy_traits.cpp)

- [ ] [Copy_Atom - 将复制操作与元素类型绑定](copy_atom.cu)
  - `Copy_Atom` 把一次复制操作和元素类型绑定
  - 标量原子复制一个 float; 显式 Traits 与直接传入操作类型都可构造原子.
  - 先修 [universal_copy.cu](universal_copy.cu), [aligned_array.cu](../../cutlass/numeric/aligned_array.cu), [copy_traits.cpp](copy_traits.cpp), [half_t.cu](../../cutlass/numeric/half_t.cu), [copy.cu](../algorithm/copy.cu), [make_tensor.cu](../tensor/make_tensor.cu)

- [ ] [Copy_Atom::NumValSrc - 源操作数中包含的逻辑元素数](copy_atom_num_val_src.cpp)
  - `Copy_Atom::NumValSrc` 源操作数中包含的逻辑元素数.
  - float 的 16 字节访问包含 4 个元素; 32 位访问按 half_t 解释包含 2 个元素.
  - 先修 [copy_atom.cu](copy_atom.cu), [uint128.cpp](../tensor/uint128.cpp)

- [ ] [Copy_Atom::NumValDst - 目标操作数中包含的逻辑元素数](copy_atom_num_val_dst.cpp)
  - `Copy_Atom::NumValDst` 目标操作数中包含的逻辑元素数.
  - float 的 16 字节访问包含 4 个元素; 32 位访问按 half_t 解释包含 2 个元素.
  - 先修 [copy_atom.cu](copy_atom.cu), [uint128.cpp](../tensor/uint128.cpp)

- [ ] [make_tiled_copy - 把线程布局和值布局组合为复制计划](make_tiled_copy.cu)
  - `make_tiled_copy` 组合复制原子, 线程布局和值布局
  - 4 个线程各负责 2 个值. size(plan) 得到线程数 4, 不会发起搬运.
  - 用二维线程布局 (8,4) 配合值布局 (1,8). 每个线程沿第二轴取 8 个连续 half, 总线程数仍为 32.
  - 在设备端验证完整 32 线程复制计划与实际线程块宽度相同.
  - 先修 [copy_atom.cu](copy_atom.cu), [size.cu](../layout/size.cu), [uint128.cpp](../tensor/uint128.cpp), [copy_atom_num_val_src.cpp](copy_atom_num_val_src.cpp)

- [ ] [get_slice - 选取编号对应的线程对象](get_slice.cu)
  - `get_slice` 按编号选取线程对应的操作对象
  - 编号 0 和 3 得到相同类型的对象, 各自保存传入的线程号.
  - 先修 [make_tiled_copy.cu](make_tiled_copy.cu)

- [ ] [get_thread_slice - 按编号取得复制对象](get_thread_slice.cu)
  - `get_thread_slice` 按线程编号取得复制对象, 用它分别划分源和目标.
  - 在此复制计划中, 两个入口对同一编号返回相同类型的线程对象.
  - 先修 [get_slice.cu](get_slice.cu)

- [ ] [partition_S - 线程从哪里读](partition_s.cu)
  - `partition_S` 取当前线程的源视图
  - 前 4 个线程分别取得其负责的两个源坐标, 线程 t 对应 2t 和 2t+1. 划分视图不会执行复制.
  - 先修 [get_thread_slice.cu](get_thread_slice.cu), [make_identity_tensor.cu](../tensor/make_identity_tensor.cu)

- [ ] [partition_D - 线程向哪里写](partition_d.cu)
  - `partition_D` 取对应的目标视图
  - 通过线程 1 的目标视图写入, 原数组只有位置 2 和 3 改变.
  - 先修 [get_thread_slice.cu](get_thread_slice.cu)

- [ ] [组合 - 按线程配对源, 片段和目标](tiled_copy.cu)
  - 一个 warp 实际合作复制共享内存的 64 个元素, 每个线程通过自己的寄存器片段搬运 2 个值.
  - 先修 [partition_s.cu](partition_s.cu), [partition_d.cu](partition_d.cu)

- [ ] [SM80_16x8x16_F16F16F16F16_TN - warp 级 mma.sync指令家族](sm80_mma.cpp)
  - `SM80_16x8x16_F16F16F16F16_TN` warp 级 mma.sync, 通过类型选择 tile 形状及输入和累加格式.
  - 同一指令家族包含 38 个已归档变体, 见 demo 元数据.
  - 名称中的 16x8x16 对应 M,N,K. 本例只检查操作类型, 不执行设备指令.
  - 指令类型的形状或数据格式变化属于同一指令家族. 后续设备实验验证代表性用法.
  - 先修 [half_t.cu](../../cutlass/numeric/half_t.cu)

- [ ] [ARegisters - 每个线程的 A 寄存器](a_registers.cpp)
  - `ARegisters` 单个线程提供的左输入寄存器数组
  - 每个线程持有 4 个 32 位字, 共 16 字节.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [BRegisters - 每个线程的 B 寄存器](b_registers.cpp)
  - `BRegisters` 单个线程提供的右输入寄存器数组
  - 每个线程持有 2 个 32 位字, 共 8 字节.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [CRegisters - 每个线程的 C 寄存器](c_registers.cpp)
  - `CRegisters` 累加输入的寄存器数组
  - 每个线程持有 2 个 32 位字, 共 8 字节.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [DRegisters - 每个线程的 D 寄存器](d_registers.cpp)
  - `DRegisters` 结果寄存器数组
  - 每个线程持有 2 个 32 位字, 共 8 字节.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [MMA_Traits - 乘加操作的 traits 类型](mma_traits.cpp)
  - `MMA_Traits` 描述乘加指令的形状和分工
  - 用操作类型实例化对应的 traits, traits 是可默认构造的类型. 下一课读取其 Shape_MNK.
  - 先修 [sm80_mma.cpp](sm80_mma.cpp), [size.cu](../layout/size.cu)

- [ ] [MMA_Traits::Shape_MNK - 读取乘加的 M, N, K](mma_traits_shape_mnk.cpp)
  - `MMA_Traits::Shape_MNK` 操作覆盖的逻辑形状.
  - 16x8x16 的三个模式分别是 M, N, K.
  - 先修 [mma_traits.cpp](mma_traits.cpp), [size.cu](../layout/size.cu)

- [ ] [MMA_Atom - 把乘加操作封装为原子](mma_atom.cpp)
  - `MMA_Atom` 把单条乘加操作封装为基本单元
  - 直接传入乘加操作和先实例化 MMA_Traits 都能生成乘加原子. 直接传操作的类型继承显式 traits 版本.
  - 先修 [mma_traits.cpp](mma_traits.cpp)

- [ ] [MMA_Atom::ThrID - 读取参与线程的布局](mma_atom_thr_id.cpp)
  - `MMA_Atom::ThrID` 描述一个乘加原子中参与线程的编号映射.
  - mma.sync 的线程布局包含 32 个位置.
  - 先修 [mma_atom.cpp](mma_atom.cpp), [size.cu](../layout/size.cu)

- [ ] [make_tiled_mma - 从单个原子构造乘加计划](make_tiled_mma.cu)
  - `make_tiled_mma` 将基本单元组织为线程协作的乘加布局
  - 默认布局占用一个 warp, 即 32 个线程.
  - 第二个参数指定原子的线程布局, 第三个参数描述各轴覆盖. 这里扩大 N 轴覆盖, 线程数仍为 32.
  - 在 GPU 上创建计划, 核对实际 warp 的线程数.
  - 先修 [mma_atom.cpp](mma_atom.cpp), [tile.cpp](../tensor/tile.cpp)

- [ ] [TiledMMA - 从返回值推导乘加计划类型](tiled_mma.cu)
  - `TiledMMA` 把乘加原子, 线程布局和各轴的排布描述组合成计划类型. make_tiled_mma 返回这个类型的对象.
  - 显式指定三个模板参数得到的类型与 decltype(make_tiled_mma(...)) 相同.
  - 静态计划可以按类型重新构造. 一个 warp 仍有 32 个线程, 不会因构造对象而启动设备计算.
  - 先修 [make_tiled_mma.cu](make_tiled_mma.cu)

- [ ] [tile_size - 读取三个轴的覆盖范围](tile_size.cu)
  - `tile_size` 读取乘加布局在指定轴上覆盖的元素数
  - 一个 warp 覆盖 16x8 的输出和长度 16 的归约轴.
  - 同样的 32 个线程, 显式设置 N 的覆盖为 16 后 tile_size<1> 从 8 变为 16.
  - 用 2x2 个 warp 对比两个参数. 线程布局把参与线程数增加到 128, 再把 N 的覆盖从 16 扩到 32, 线程数保持不变. 第三组只检查布局类型, 不发起多 warp 计算.
  - 一个实际 warp 的计划宽度与线程块宽度匹配.
  - 先修 [make_tiled_mma.cu](make_tiled_mma.cu)

- [ ] [print - 查看乘加布局](print.cu)
  - `print` 输出对象的结构信息. 对 TiledMMA 可查看线程布局, 覆盖描述和指令形状.
  - 输出中的 ThrLayoutVMNK 包含 32 个线程, 指令形状为 16x8x16. 不执行乘加.
  - 只有 lane 0 输出计划, 所有线程核对计划中的线程数.
  - 先修 [make_tiled_mma.cu](make_tiled_mma.cu)

- [ ] [partition_A - 定位线程的左输入](partition_a.cu)
  - `partition_A` 按乘加计划把 A(M,K) 映射为当前线程的输入视图. 附加的块编号轴仍保留在末尾.
  - 每个线程在每个块中持有 8 个位置. 两个块内的同一位置沿 K 相差 16, 32 个线程合计覆盖所有坐标一次.
  - 先修 [make_tiled_mma.cu](make_tiled_mma.cu), [get_slice.cu](get_slice.cu), [local_tile.cu](../tensor/local_tile.cu)

- [ ] [partition_B - 定位线程的右输入](partition_b.cu)
  - `partition_B` 按乘加计划把 B(N,K) 映射为当前线程的输入视图. 附加的块编号轴仍保留在末尾.
  - 每个线程在每个块中持有 4 个位置. 两个块内的同一位置沿 K 相差 16, 32 个线程合计覆盖所有坐标一次.
  - 先修 [make_tiled_mma.cu](make_tiled_mma.cu), [get_slice.cu](get_slice.cu), [local_tile.cu](../tensor/local_tile.cu)

- [ ] [partition_C - 线程持有的输出视图](partition_c.cu)
  - `partition_C` 取得线程负责的输出视图
  - 每个线程负责 4 个元素, 通过视图写入会改变原存储.
  - 先修 [make_tiled_mma.cu](make_tiled_mma.cu), [get_slice.cu](get_slice.cu)

- [ ] [partition_fragment_C - 私有输出片段](partition_fragment_c.cu)
  - `partition_fragment_C` 创建该线程独立的输出片段
  - 修改线程持有的 4 元素片段, 原存储保持不变.
  - 先修 [partition_c.cu](partition_c.cu)

- [ ] [partition_fragment_A - 左输入的私有片段](partition_fragment_a.cu)
  - `partition_fragment_A` 为线程分配 A 的输入片段
  - 一个 warp 分摊 16x16 个半精度输入, 单线程有 8 个元素.
  - 用 partition_A 访问原值, 用 partition_fragment_A 暂存. 修改片段不会改变原视图.
  - 先修 [partition_c.cu](partition_c.cu), [partition_a.cu](partition_a.cu), [copy.cu](../algorithm/copy.cu)

- [ ] [partition_fragment_B - 右输入的私有片段](partition_fragment_b.cu)
  - `partition_fragment_B` 为当前线程按 B 的分工创建独立片段. 创建时不读取原矩阵的值.
  - partition_B 返回原存储的视图, partition_fragment_B 提供 4 个独立元素. 复制后修改片段不会写回原矩阵.
  - 先修 [partition_b.cu](partition_b.cu), [copy.cu](../algorithm/copy.cu)

- [ ] [SM75_U32x4_LDSM_N - warp 从共享内存加载四块矩阵](ldsm.cu)
  - `SM75_U32x4_LDSM_N` 按非转置方式从共享内存加载矩阵片段的操作类型
  - 32 个线程为四个 8x8 矩阵提供行地址; 每个线程读出四个打包的 32 位寄存器, 逐个核对两个 16 位值.
  - 先修 [d_registers.cpp](d_registers.cpp), [uint128.cpp](../tensor/uint128.cpp), [copy.cu](../algorithm/copy.cu)

- [ ] [make_tiled_copy_A - 由乘加分工推导左输入加载计划](make_tiled_copy_a.cu)
  - `make_tiled_copy_A` 根据乘加的 A 操作数推导搬运布局
  - 复制计划和乘加计划使用相同的 32 个线程.
  - 每个实际 lane 取得一个左输入源视图, 核对覆盖范围与乘加的左输入片段等大.
  - 先修 [make_tiled_mma.cu](make_tiled_mma.cu), [ldsm.cu](ldsm.cu), [copy_atom.cu](copy_atom.cu), [partition_s.cu](partition_s.cu), [partition_a.cu](partition_a.cu), [make_identity_tensor.cu](../tensor/make_identity_tensor.cu)

- [ ] [make_tiled_copy_B - 从 B 反推加载分工](make_tiled_copy_b.cu)
  - `make_tiled_copy_B` 按乘加右输入的线程和值布局建立复制计划. B 的第一个轴是 N.
  - 单个 warp 的 8x16 右输入对应 32 个线程. 每线程的复制目标与 B 片段同为 4 个值.
  - N 的覆盖扩至 16 时, 每线程有 8 个 half, 恰好匹配一次 SM75_U32x4_LDSM_N 的目标宽度. 这里只核对布局, 不执行加载.
  - 实际 lane 取得目标视图, 通过该视图写入并验证设备端可访问.
  - 先修 [partition_fragment_b.cu](partition_fragment_b.cu), [copy_atom.cu](copy_atom.cu), [partition_d.cu](partition_d.cu), [ldsm.cu](ldsm.cu), [tile_size.cu](tile_size.cu), [copy_atom_num_val_dst.cpp](copy_atom_num_val_dst.cpp)

- [ ] [make_tiled_copy_C - 从输出反推写回分工](make_tiled_copy_c.cu)
  - `make_tiled_copy_C` 按乘加输出的线程和值布局建立复制计划, 使复制目标与输出坐标一致.
  - 一次 32 位访问覆盖两个 half. 每个线程有 4 个输出, 对应两次访问.
  - 用实际 lane 取得目标视图, 检查该线程可以写入自己的输出.
  - 先修 [partition_fragment_c.cu](partition_fragment_c.cu), [copy_atom.cu](copy_atom.cu), [partition_d.cu](partition_d.cu), [copy_atom_num_val_dst.cpp](copy_atom_num_val_dst.cpp)

- [ ] [retile_D - 重排片段视图](retile_d.cu)
  - `retile_D` 按复制目标的索引方式查看同一片段
  - 用目标视图写入第一个元素, 原片段随之变化. 两个视图都有 8 个元素.
  - B 也能用 retile_D 获得复制目标. 源矩阵不变, 通过目标写入的数据只进入私有片段.
  - 先修 [partition_fragment_a.cu](partition_fragment_a.cu), [make_tiled_copy_a.cu](make_tiled_copy_a.cu), [partition_fragment_b.cu](partition_fragment_b.cu), [make_tiled_copy_b.cu](make_tiled_copy_b.cu)

- [ ] [retile_S - 用复制源的索引查看寄存器](retile_s.cu)
  - `retile_S` 把已有片段重解释为复制操作的源视图, 保留底层存储.
  - 通过源视图清零后原片段也为零, 输出矩阵仍是原值. retile_S 没有写出数据.
  - 先修 [make_tiled_copy_c.cu](make_tiled_copy_c.cu), [clear.cu](../algorithm/clear.cu)

- [ ] [组合 - 区分乘加的输入片段和输出片段](mma_accumulate.cu)
  - gemm(mma,D,A,B,C) 读取旧 C 并写入 D. 每个线程用 8 个 A 值, 4 个 B 值和 4 个 C 值参与一个 warp 的乘加.
  - 所有 A 值为 2, B 值为 3, C 初值为 5. K 为 16, 独立输出为 101. 再让输出和累加输入共用 D, 结果为 197, 原 C 仍为 5.
  - 先修 [partition_fragment_a.cu](partition_fragment_a.cu), [partition_fragment_b.cu](partition_fragment_b.cu), [partition_fragment_c.cu](partition_fragment_c.cu), [gemm.cu](../algorithm/gemm.cu)

- [ ] [SM80_16x8x16_F16F16F16F16_TN - warp 级 mma.sync设备验证](sm80_mma_f16_f32.cu)
  - `SM80_16x8x16_F16F16F16F16_TN` warp 级 mma.sync, 通过类型选择 tile 形状及输入和累加格式.
  - 每项输入都为 0.25. 从 4096.25 开始, 两次 K=16 的乘加分别得到 4097.25 和 4098.25, 保留 FP32 小数.
  - 先修 [mma_accumulate.cu](mma_accumulate.cu), [value_type.cu](../tensor/value_type.cu), [half_t.cu](../../cutlass/numeric/half_t.cu), [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [SM75_U16x8_LDSM_T - 按转置映射读取四块共享矩阵](ldsm_transpose_x4.cu)
  - `SM75_U16x8_LDSM_T` 一个 warp 从共享内存加载四个 8x8 的 16 位矩阵, 转置 lane 和寄存器值之间的对应关系.
  - 给共享矩阵填入与行列有关的值. 通过寄存器分片写入另一种物理布局, 逐项检查逻辑坐标保持.
  - 先修 [ldsm.cu](ldsm.cu), [partition_s.cu](partition_s.cu), [partition_d.cu](partition_d.cu), [make_fragment_like.cu](../algorithm/make_fragment_like.cu), [make_smem_ptr.cu](../tensor/make_smem_ptr.cu), [make_gmem_ptr.cu](../tensor/make_gmem_ptr.cu)

- [ ] [partition_shape_A - 预先计算 A 的线程分片形状](partition_shape_a.cu)
  - `partition_shape_A` 只给定 TiledMMA 和 A 的逻辑形状, 计算每个线程的 A 子视图形状.
  - 比较带 3 个 stage 的三维 tile 与实际 partition_A. 逐线程核对形状, K 轴缩短时每线程分片变小.
  - 先修 [partition_a.cu](partition_a.cu), [make_tensor.cu](../tensor/make_tensor.cu), [shape_of.cu](../layout/shape_of.cu)

- [ ] [DefaultCopy - 用默认复制策略处理动态步长](default_copy.cu)
  - `DefaultCopy` 选择对地址和动态步长没有额外向量对齐前提的自动复制策略.
  - 从步长 2 的视图复制到偏移一格, 步长 2 的视图, 核对目标及空隙.
  - 先修 [copy.cu](../algorithm/copy.cu), [make_tensor.cu](../tensor/make_tensor.cu)

- [ ] [TiledCopy - 把复制计划表示为具名类型](tiled_copy_type.cu)
  - `TiledCopy` 用复制 atom, 线程和值到坐标的布局, tile 形状描述整体复制计划.
  - 显式构造复制计划, 对照 make_tiled_copy 返回类型, 验证切片覆盖整个 2x2 tile.
  - 先修 [make_tiled_copy.cu](make_tiled_copy.cu), [get_slice.cu](get_slice.cu), [partition_s.cu](partition_s.cu), [make_identity_tensor.cu](../tensor/make_identity_tensor.cu)

- [ ] [ThrCopy - 显式表达复制计划中某个线程的视图](thr_copy.cu)
  - `ThrCopy` 以整体 TiledCopy 与线程索引为类型参数, 从线程视角获取源或目标分片.
  - 构造线程 2 的视图, 核对它与 get_slice(2) 表示同一类型和分片.
  - 先修 [tiled_copy_type.cu](tiled_copy_type.cu), [partition_d.cu](partition_d.cu)

- [ ] [cute::ThrMMA - 用具名类型表示 MMA 的线程切片](thr_mma.cu)
  - `cute::ThrMMA` 把 TiledMMA 与线程坐标绑定为一个对象, 后续可用它划分操作数.
  - 两个 lane 的 ThrMMA 类型相同, 但切出的输出坐标各自不同.
  - 先修 [make_tiled_mma.cu](make_tiled_mma.cu), [get_slice.cu](get_slice.cu), [partition_c.cu](partition_c.cu), [make_identity_tensor.cu](../tensor/make_identity_tensor.cu), [sm80_mma.cpp](sm80_mma.cpp)

- [ ] [MMA_Traits::ValTypeA - 读取操作 A 的逻辑元素类型](mma_traits_val_type_a.cpp)
  - `MMA_Traits::ValTypeA` 读取操作 A 的逻辑元素类型
  - FP16 和 BF16 乘加的 traits 分别返回相应的 A 元素类型.
  - 先修 [mma_traits.cpp](mma_traits.cpp), [half_t.cu](../../cutlass/numeric/half_t.cu), [bf16.cu](../../cutlass/numeric/bf16.cu)

- [ ] [MMA_Traits::ValTypeB - 读取操作 B 的逻辑元素类型](mma_traits_val_type_b.cpp)
  - `MMA_Traits::ValTypeB` 读取乘法操作的 B 元素类型.
  - 比较 FP16 与 BF16 操作, B 类型分别是 half_t 与 bfloat16_t.
  - 先修 [mma_traits_val_type_a.cpp](mma_traits_val_type_a.cpp)

- [ ] [UniversalFMA - 用标量乘加作为操作原子](universal_fma.cu)
  - `UniversalFMA` 接受结果, 左输入, 右输入和累加值四种类型, 对每组标量计算 a * b + c.
  - 传入 2, 3 和 5 得到 11, 累加输入保持为 5.
  - 先修 [mma_atom.cpp](mma_atom.cpp), [gemm.cu](../algorithm/gemm.cu)

- [ ] [print_latex - 绘制线程和值的分块映射](print_latex.cpp)
  - `print_latex` 将分块复制或乘加计划的线程和值映射写成 LaTeX TikZ 源码
  - TiledCopy 的两个 TikZ 网格分别描述源和目的位置.
  - TiledMMA 的三个 TikZ 网格分别描述输出 C, 输入 A 和输入 B.
  - 这里两个计划都使用 32 个线程. 无参数时输出复制图, 传入 mma 时输出乘加图.
  - 先修 [make_tiled_copy.cu](make_tiled_copy.cu), [make_tiled_mma.cu](make_tiled_mma.cu)

- [ ] [TiledMMA::get_thr_layout_vmnk - 读取 TiledMMA 的四轴线程布局](get_thr_layout_vmnk.cu)
  - `TiledMMA::get_thr_layout_vmnk` 读取 TiledMMA 的四轴线程布局
  - 检查单个 SM80 MMA atom 对应 V 轴 32 线程, M/N/K 三个复制轴各为 1.
  - 先修 [mma_atom.cpp](mma_atom.cpp), [sm80_mma.cpp](sm80_mma.cpp), [make_tiled_mma.cu](make_tiled_mma.cu), [rank.cu](../layout/rank.cu), [size.cu](../layout/size.cu)

- [ ] [ThrMMA::make_fragment_C - 由输出视图构造累加片段](make_fragment_c.cu)
  - `ThrMMA::make_fragment_C` 以已分好的输出视图为输入, 创建本线程的私有片段.
  - 输出视图有 4 个元素, 寄存器片段有同样的元素数. 写片段不会修改输出视图.
  - 先修 [partition_fragment_c.cu](partition_fragment_c.cu), [fill.cu](../algorithm/fill.cu)

- [ ] [MMA_Traits::ALayout - 线程与A元素的映射](mma_traits_alayout.cu)
  - `MMA_Traits::ALayout` 将逻辑线程编号与线程内 A 元素编号映射到 A 的 (M,K) 线性坐标.
  - 32 个线程每线程 8 项, 总计 256 个元素; 每个线程与值编号组合都映射到合法偏移.
  - 先修 [mma_traits.cpp](mma_traits.cpp), [size.cu](../layout/size.cu)

- [ ] [MMA_Traits::BLayout - 线程与B元素的映射](mma_traits_blayout.cu)
  - `MMA_Traits::BLayout` 将逻辑线程编号与线程内 B 元素编号映射到 B 的 (N,K) 线性坐标.
  - 32 个线程每线程 4 项, 总计 128 个元素; 每个线程与值编号组合都映射到合法偏移.
  - 先修 [mma_traits.cpp](mma_traits.cpp), [size.cu](../layout/size.cu)

- [ ] [MMA_Traits::CLayout - 线程与C元素的映射](mma_traits_clayout.cu)
  - `MMA_Traits::CLayout` 将逻辑线程编号与线程内累加值编号映射到 C 的 (M,N) 线性坐标.
  - 32 个线程每线程 4 项, 总计 128 个元素; 每个线程与值编号组合都映射到合法偏移.
  - 先修 [mma_traits.cpp](mma_traits.cpp), [size.cu](../layout/size.cu)

- [ ] [MMA_Traits::ThrID - 原子逻辑线程到物理线程](mma_traits_thrid.cu)
  - `MMA_Traits::ThrID` 乘加指令 traits 中的线程编号映射.
  - 该 SM80 原子使用一个 warp, 32 个逻辑线程分别映射到同编号的实际 lane.
  - 先修 [mma_traits.cpp](mma_traits.cpp)

- [ ] [MMA_Traits::ValTypeC - 累加值 C的元素类型](mma_traits_valtypec.cu)
  - `MMA_Traits::ValTypeC` 乘加指令 traits 中声明的累加值 C类型.
  - FP16 输入, FP32 累加的指令中, 累加值 C是 float.
  - 先修 [mma_traits.cpp](mma_traits.cpp)

- [ ] [MMA_Traits::ValTypeD - 结果 D的元素类型](mma_traits_valtyped.cu)
  - `MMA_Traits::ValTypeD` 乘加指令 traits 中声明的结果 D类型.
  - FP16 输入, FP32 累加的指令中, 结果 D是 float.
  - 先修 [mma_traits.cpp](mma_traits.cpp)
