# 共享内存操作数与异步乘加

先在主机上核对指令和寄存器数量. 执行 WGMMA 时, 4 个 warp 必须共同发出指令.

SS 的两个输入均使用共享内存描述符，RS 的 A 来自寄存器、B 使用共享内存描述符。每个指令示例核对当前线程实际持有的输出坐标；带 Major 参数的操作也验证可用的 K 和 MN 存储方向。尺寸的扩展由 CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED 启用。

- [ ] [GMMA::Major · 选择输入连续方向](major.cpp)
  - `GMMA::Major` K 表示归约方向连续, MN 表示 A 沿 M 或 B 沿 N 连续.
  - 两个枚举值对应不同的输入描述方式. 这里只比较方向标签.
  - 先修 无

- [ ] [ss_op_selector · 根据静态块形状选择指令](ss_op_selector.cpp)
  - `ss_op_selector` 从输入类型、累加类型和目标形状推导共享内存到共享内存输入的 GMMA 操作类型.
  - 固定 M=64 和 K=16, 将 N 从 64 改为 192. 编译期核对两次选择得到的指令类型.
  - 先修 [gmma_n8.cpp](../arch/gmma_n8.cpp), [shape.cpp](../layout/shape.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp), [major.cpp](major.cpp), [c_registers.cpp](../atom/c_registers.cpp), [warpgroup_size.cpp](../../cutlass/pipeline/warpgroup_size.cpp)

- [ ] [SM90_U32x4_STSM_N · 非转置写入共享内存](stsm.cu)
  - `SM90_U32x4_STSM_N` 一个 warp 每次存储 4 个 8×8 的 16 位矩阵. 每线程提供 4 个打包的 32 位源字.
  - 同一逻辑元素从寄存器写入非转置布局的共享视图. 按物理偏移核对每个值, 同时验证源字数量.
  - 先修 [partition_s.cpp](../atom/partition_s.cpp), [partition_d.cpp](../atom/partition_d.cpp), [make_fragment_like.cpp](../algorithm/make_fragment_like.cpp), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp), [shape_of.cpp](../layout/shape_of.cpp), [s_registers.cu](../arch/s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp)

- [ ] [SM90_U32x2_STSM_N · 非转置写入共享内存](stsm_x2.cu)
  - `SM90_U32x2_STSM_N` 一个 warp 每次存储 2 个 8×8 的 16 位矩阵. 每线程提供 2 个打包的 32 位源字.
  - 同一逻辑元素从寄存器写入非转置布局的共享视图. 按物理偏移核对每个值, 同时验证源字数量.
  - 先修 [partition_s.cpp](../atom/partition_s.cpp), [partition_d.cpp](../atom/partition_d.cpp), [make_fragment_like.cpp](../algorithm/make_fragment_like.cpp), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp), [shape_of.cpp](../layout/shape_of.cpp), [s_registers.cu](../arch/s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [stsm.cu](stsm.cu)

- [ ] [SM90_U16x4_STSM_T · 转置写入共享内存](stsm_transpose_x2.cu)
  - `SM90_U16x4_STSM_T` 一个 warp 每次存储 2 个 8×8 的 16 位矩阵. 每线程提供 2 个打包的 32 位源字.
  - 同一逻辑元素从寄存器写入转置布局的共享视图. 按物理偏移核对每个值, 同时验证源字数量.
  - 先修 [partition_s.cpp](../atom/partition_s.cpp), [partition_d.cpp](../atom/partition_d.cpp), [make_fragment_like.cpp](../algorithm/make_fragment_like.cpp), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp), [shape_of.cpp](../layout/shape_of.cpp), [s_registers.cu](../arch/s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [stsm.cu](stsm.cu)

- [ ] [SM90_U16x8_STSM_T · 转置写入共享内存](stsm_transpose_x4.cu)
  - `SM90_U16x8_STSM_T` 一个 warp 每次存储 4 个 8×8 的 16 位矩阵. 每线程提供 4 个打包的 32 位源字.
  - 同一逻辑元素从寄存器写入转置布局的共享视图. 按物理偏移核对每个值, 同时验证源字数量.
  - 先修 [partition_s.cpp](../atom/partition_s.cpp), [partition_d.cpp](../atom/partition_d.cpp), [make_fragment_like.cpp](../algorithm/make_fragment_like.cpp), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp), [shape_of.cpp](../layout/shape_of.cpp), [s_registers.cu](../arch/s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [stsm.cu](stsm.cu), [stsm_transpose_x2.cu](stsm_transpose_x2.cu)

- [ ] [make_fragment_A · 从已分片的 A 构造操作数](make_fragment_a.cpp)
  - `make_fragment_A` 接收已按线程划分的视图, 根据乘加类型构造乘加所需的片段.
  - 这里用寄存器输入对比两种入口. 先 partition_A 再 make_fragment_A 与直接 partition_fragment_A 得到相同类型.
  - 先修 [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [partition_a.cpp](../atom/partition_a.cpp)

- [ ] [make_fragment_B · 从已分片的 B 构造操作数](make_fragment_b.cpp)
  - `make_fragment_B` 接收已按线程划分的视图, 根据乘加类型构造乘加所需的片段.
  - 这里用寄存器输入对比两种入口. 先 partition_B 再 make_fragment_B 与直接 partition_fragment_B 得到相同类型.
  - 先修 [partition_fragment_b.cpp](../atom/partition_fragment_b.cpp), [partition_b.cpp](../atom/partition_b.cpp)

- [ ] [warpgroup_arrive · 为异步矩阵乘建立寄存器顺序](warpgroup_arrive.cu)
  - `warpgroup_arrive` 在 warpgroup 发起异步乘加前建立寄存器访问顺序.
  - 4 个 warp 共同执行, 不单独等待乘加完成.
  - WGMMA 的协作单位是完整的 128 线程 warpgroup.
  - 先修 无

- [ ] [warpgroup_commit_batch · 提交当前异步乘加组](warpgroup_commit_batch.cu)
  - `warpgroup_commit_batch` 把此前未提交的异步矩阵乘加操作归入一个组.
  - 此处只提交一个空组, 有数据的情况见组合实验.
  - WGMMA 的协作单位是完整的 128 线程 warpgroup.
  - 先修 [warpgroup_arrive.cu](warpgroup_arrive.cu)

- [ ] [warpgroup_wait · 等到只剩指定数量的未完成组](warpgroup_wait.cu)
  - `warpgroup_wait` 模板参数给出允许仍在执行的最近组数. 读取全部结果前可以用 0 排空.
  - 这里用空组演示调用顺序, 后面再检查实际结果.
  - WGMMA 的协作单位是完整的 128 线程 warpgroup.
  - 先修 [warpgroup_commit_batch.cu](warpgroup_commit_batch.cu)

- [ ] [组合 · 让整个 warpgroup 检查同一个内积](shared_operands.cu)
  - 共享内存中的两个 64×16 输入分别填 2 和 3. 每个线程等待提交组结束后核对自己的 32 个累加值均为 96.
  - WGMMA 的协作单位是完整的 128 线程 warpgroup.
  - 先修 [gmma_n8.cpp](../arch/gmma_n8.cpp), [make_fragment_a.cpp](make_fragment_a.cpp), [make_fragment_b.cpp](make_fragment_b.cpp), [warpgroup_wait.cu](warpgroup_wait.cu), [tile_to_shape.cpp](../arch/tile_to_shape.cpp), [layout_k_sw32_atom.cpp](../arch/layout_k_sw32_atom.cpp), [fence_view_async_shared.cu](../arch/fence_view_async_shared.cu), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [partition_fragment_c.cpp](../atom/partition_fragment_c.cpp), [gemm.cpp](../algorithm/gemm.cpp), [clear.cpp](../algorithm/clear.cpp), [major.cpp](major.cpp), [c_registers.cpp](../atom/c_registers.cpp), [warpgroup_size.cpp](../../cutlass/pipeline/warpgroup_size.cpp)

- [ ] [ss_smem_selector · 选择能整除块形状的重排布局](smem_selector.cu)
  - `ss_smem_selector` 根据连续方向、元素类型和块形状选择可铺满的共享布局. 此入口位于 CUTLASS 的 detail 命名空间.
  - 对 half 类型将连续 K 从 64 缩到 32, 对应重排宽度从 128 降到 64 字节.
  - 先修 [major.cpp](major.cpp), [layout_k_sw128.cpp](../arch/layout_k_sw128.cpp), [layout_k_sw64_atom.cpp](../arch/layout_k_sw64_atom.cpp)

- [ ] [warpgroup_reg_alloc · 增加每线程的寄存器预算](warpgroup_reg_alloc.cu)
  - `warpgroup_reg_alloc` 在 Hopper 上为整个 warpgroup 增加寄存器预算. 模板参数是调整后的每线程寄存器数.
  - 只编译设备入口, 不发起调整. 实际执行要求整个组一致参与, 增加预算时还要保证有可用寄存器.
  - 先修 [warpgroup_size.cpp](../../cutlass/pipeline/warpgroup_size.cpp)

- [ ] [warpgroup_reg_dealloc · 减少每线程的寄存器预算](warpgroup_reg_dealloc.cu)
  - `warpgroup_reg_dealloc` 在 Hopper 上为整个 warpgroup 减少寄存器预算. 模板参数是调整后的每线程寄存器数.
  - 只编译设备入口, 不发起调整. 实际执行要求整个组一致参与, 增加预算时还要保证有可用寄存器.
  - 先修 [warpgroup_size.cpp](../../cutlass/pipeline/warpgroup_size.cpp)

- [ ] [warpgroup_fence_operand · 约束编译器对累加值的排序](warpgroup_fence_operand.cu)
  - `warpgroup_fence_operand` 用读写操作数约束保持寄存器访问次序. 矩阵乘的完成仍需 warpgroup_wait.
  - 分别对 float 与 32 位字调用, 核对值保持不变.
  - 张量重载对片段中的每个寄存器值建立同样的编译器约束. 这里检查片段不被改写.
  - 先修 [warpgroup_wait.cu](warpgroup_wait.cu), [make_tensor.cpp](../tensor/make_tensor.cpp)

- [ ] [MMA_64x8x8_F32TF32TF32_RS_TN · WGMMA 寄存器 A、共享内存 B指令家族](rs_tf32.cpp)
  - `MMA_64x8x8_F32TF32TF32_RS_TN` WGMMA 寄存器 A、共享内存 B，通过类型选择 tile 形状及输入和累加格式。
  - 同一指令家族包含 16 个已归档变体，见 demo 元数据。
  - 每线程 A 操作数由 4 个 uint32_t 表示. B 用一个 64 位描述符, C 有 4 个 float.
  - 指令类型的形状或数据格式变化属于同一指令家族。后续设备实验验证代表性用法。
  - 先修 [gmma_n8.cpp](../arch/gmma_n8.cpp), [gmma_fma.cpp](../arch/gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [major.cpp](major.cpp), [c_registers.cpp](../atom/c_registers.cpp), [warpgroup_size.cpp](../../cutlass/pipeline/warpgroup_size.cpp)

- [ ] [as_position_independent_swizzle_tensor · 把共享指针的重排移到张量布局](as_position_independent_swizzle_tensor.cu)
  - `as_position_independent_swizzle_tensor` 在满足对齐的共享内存上, 将字节地址重排转换成元素布局重排, 保留对应元素的地址.
  - 对一块 K 主序 tile 逐项核对转换前后的元素地址和值. 对普通共享视图也核对地址保持.
  - 先修 [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [data.cpp](../tensor/data.cpp), [layout_k_sw32_atom.cpp](../arch/layout_k_sw32_atom.cpp), [tile_to_shape.cpp](../arch/tile_to_shape.cpp)

- [ ] [MMA_64x8x32_F32E4M3E4M3_SS_TN · WGMMA 共享内存 A、B设备验证](mma_64x8x16_f32bf16bf16_ss.cu)
  - `MMA_64x8x32_F32E4M3E4M3_SS_TN` WGMMA 共享内存 A、B，通过类型选择 tile 形状及输入和累加格式。
  - 一个 warpgroup 按 tile 形状分担累加器。分别用代表性输入格式、形状和主序执行乘加，并逐元素检查结果。
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp), [gmma_n8.cpp](../arch/gmma_n8.cpp)

- [ ] [MMA_64x8x8_F32TF32TF32_RS_TN · WGMMA 寄存器 A、共享内存 B设备验证](mma_64x8x32_f32e4m3e4m3_rs_tn.cu)
  - `MMA_64x8x8_F32TF32TF32_RS_TN` WGMMA 寄存器 A、共享内存 B，通过类型选择 tile 形状及输入和累加格式。
  - 一个 warpgroup 按 tile 形状分担累加器。分别用代表性输入格式、形状和主序执行乘加，并逐元素检查结果。
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp), [rs_tf32.cpp](rs_tf32.cpp)

- [ ] [SM90_U16x2_STSM_T · 把 warp 寄存器转置存成一个共享矩阵](stsm_transpose_x1.cu)
  - `SM90_U16x2_STSM_T` 把 warp 寄存器转置存成一个共享矩阵
  - 每个 lane 提交一个含两个半字的寄存器, 逐项验证 8×8 目的矩阵的转置位置.
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm75_u16x2_ldsm_t.cu](../arch/sm75_u16x2_ldsm_t.cu), [stsm_transpose_x2.cu](stsm_transpose_x2.cu)

- [ ] [rs_op_selector · 选择寄存器 A 与共享内存 B 的 GMMA](rs_op_selector.cpp)
  - `rs_op_selector` 选择寄存器 A 与共享内存 B 的 GMMA
  - 对 FP16 输入和 FP32 累加, 编译期核对 N=64 与 N=128 时的操作类型.
  - 先修 [rs_tf32.cpp](rs_tf32.cpp), [ss_op_selector.cpp](ss_op_selector.cpp), [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [cute::GMMA::ScaleIn · 为 Hopper GMMA 选择输入的正负号](scale_in.cpp)
  - `cute::GMMA::ScaleIn` 为 Hopper GMMA 选择输入的正负号
  - 同一寄存器输入 GMMA 改变 A 的 ScaleIn 后生成不同的指令类型, 默认值等同于 One.
  - 先修 [rs_op_selector.cpp](rs_op_selector.cpp)

- [ ] [GMMA::ALayout_64x16 · 读取 Hopper 寄存器 A 的分布](alayout_64x16.cpp)
  - `GMMA::ALayout_64x16` 把寄存器 A 的 warpgroup 线程和值映射到 64×16 输入 tile 的元素偏移
  - 128 个线程各持有八个值。线程 1 的第一个值偏移为 128，线程 0 的第二个值偏移为 64。
  - 先修 [size.cpp](../layout/size.cpp)

- [ ] [TiledMMA::AtomLayoutA_TV · 核对 Hopper 寄存器 A 的映射](tiled_mma_atom_layout_a_tv.cpp)
  - `TiledMMA::AtomLayoutA_TV` 从分块乘加读取原子 A 的线程和值布局
  - 64×64×16 FP16 寄存器 A 的分块乘加保留 128×8 的原子布局，类型等于 GMMA::ALayout_64x16。
  - 先修 [tiled_mma.cpp](../atom/tiled_mma.cpp), [alayout_64x16.cpp](alayout_64x16.cpp), [major.cpp](major.cpp), [rs_tf32.cpp](rs_tf32.cpp), [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [TiledMMA::FrgTypeA · 检查 A 片段的存储形式](tiled_mma_frg_type_a.cpp)
  - `TiledMMA::FrgTypeA` 读取由 MMA traits 决定的 A 片段类型
  - SS 的 A 是共享内存描述符，RS 的 A 保存寄存器元素。
  - 先修 [make_tiled_mma.cpp](../atom/make_tiled_mma.cpp), [gmma_n8.cpp](../arch/gmma_n8.cpp), [rs_tf32.cpp](rs_tf32.cpp), [descriptor_iterator.cpp](../arch/descriptor_iterator.cpp), [tiled_mma.cpp](../atom/tiled_mma.cpp), [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [bf16.cpp](../../cutlass/numeric/bf16.cpp), [size.cpp](../layout/size.cpp), [gmma_fma.cpp](../arch/gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [d_registers.cpp](../atom/d_registers.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp), [raw_pointer_cast.cpp](../tensor/raw_pointer_cast.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp), [value_type.cpp](../tensor/value_type.cpp)

- [ ] [TiledMMA::FrgTypeB · 检查 B 片段的存储形式](tiled_mma_frg_type_b.cpp)
  - `TiledMMA::FrgTypeB` 读取由 MMA traits 决定的 B 片段类型
  - Hopper GMMA 的 SS 与 RS 都通过描述符读取 B，改变 A 的来源不会改变 B 的片段类型。
  - 先修 [make_tiled_mma.cpp](../atom/make_tiled_mma.cpp), [gmma_n8.cpp](../arch/gmma_n8.cpp), [rs_tf32.cpp](rs_tf32.cpp), [descriptor_iterator.cpp](../arch/descriptor_iterator.cpp), [tiled_mma.cpp](../atom/tiled_mma.cpp), [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [bf16.cpp](../../cutlass/numeric/bf16.cpp), [size.cpp](../layout/size.cpp), [gmma_fma.cpp](../arch/gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [d_registers.cpp](../atom/d_registers.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp)

- [ ] [TiledMMA::accumulate_ · 控制 WGMMA 是否保留累加片段](tiled_mma_accumulate.cu)
  - `TiledMMA::accumulate_` 控制 WGMMA 是否保留累加片段
  - 对相同的 FP16 输入连续执行三次 WGMMA。Zero 覆盖旧累加值产生 96，One 在已有值上累加得到 192，再用 Zero 得到 96。
  - WGMMA 需要四个 warp 共同参与。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_64x8x16_f32bf16bf16_ss.cu](mma_64x8x16_f32bf16bf16_ss.cu), [tiled_mma_frg_type_a.cpp](tiled_mma_frg_type_a.cpp), [scale_out.cpp](../arch/scale_out.cpp), [fill.cpp](../algorithm/fill.cpp), [warpgroup_arrive.cu](warpgroup_arrive.cu), [warpgroup_commit_batch.cu](warpgroup_commit_batch.cu), [warpgroup_wait.cu](warpgroup_wait.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [shared_operands.cu](shared_operands.cu)
