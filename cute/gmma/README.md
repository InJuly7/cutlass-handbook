# 共享内存操作数与异步乘加

先在主机上核对指令和寄存器数量. 执行 WGMMA 时, 4 个 warp 必须共同发出指令.

- [ ] [GMMA::Major · 选择输入连续方向](major.cpp)
  - `GMMA::Major` K 表示归约方向连续, MN 表示 A 沿 M 或 B 沿 N 连续.
  - 两个枚举值对应不同的输入描述方式. 这里只比较方向标签.
  - 先修 无

- [ ] [SM90_64x64x16_F32F16F16_SS · 核算共享内存输入的累加器数量](ss_64.cpp)
  - `SM90_64x64x16_F32F16F16_SS` 两个输入来自共享内存, 半精度输入, 单精度累加.
  - 一个 warpgroup 覆盖 64×64 个输出. 每个线程有 32 个 float 累加位置.
  - 先修 [major.cpp](major.cpp), [c_registers.cpp](../atom/c_registers.cpp), [warpgroup_size.cpp](../../cutlass/pipeline/warpgroup_size.cpp)

- [ ] [SM90_64x192x16_F32F16F16_SS · 核算共享内存输入的累加器数量](ss_192.cpp)
  - `SM90_64x192x16_F32F16F16_SS` 两个输入来自共享内存, 半精度输入, 单精度累加.
  - 一个 warpgroup 覆盖 64×192 个输出. 每个线程有 96 个 float 累加位置.
  - 先修 [major.cpp](major.cpp), [c_registers.cpp](../atom/c_registers.cpp), [warpgroup_size.cpp](../../cutlass/pipeline/warpgroup_size.cpp)

- [ ] [ss_op_selector · 根据静态块形状选择指令](ss_op_selector.cpp)
  - `ss_op_selector` 从输入类型、累加类型和目标形状推导共享内存到共享内存输入的 GMMA 操作类型.
  - 固定 M=64 和 K=16, 将 N 从 64 改为 192. 编译期核对两次选择得到的指令类型.
  - 先修 [ss_64.cpp](ss_64.cpp), [ss_192.cpp](ss_192.cpp), [shape.cpp](../layout/shape.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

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
  - 先修 [ss_64.cpp](ss_64.cpp), [make_fragment_a.cpp](make_fragment_a.cpp), [make_fragment_b.cpp](make_fragment_b.cpp), [warpgroup_wait.cu](warpgroup_wait.cu), [tile_to_shape.cpp](../arch/tile_to_shape.cpp), [layout_k_sw32_atom.cpp](../arch/layout_k_sw32_atom.cpp), [fence_view_async_shared.cu](../arch/fence_view_async_shared.cu), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [partition_fragment_c.cpp](../atom/partition_fragment_c.cpp), [gemm.cpp](../algorithm/gemm.cpp), [clear.cpp](../algorithm/clear.cpp)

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

- [ ] [SM90_64x64x16_F16F16F16_SS · 半精度输出的寄存器打包](ss_half.cpp)
  - `SM90_64x64x16_F16F16F16_SS` 描述两个共享内存输入以及半精度累加的 Hopper 矩阵乘加指令.
  - 一组覆盖 4096 个输出, 128 线程各有 32 个 half, 打包到每线程 16 个 32 位字. 只检查类型.
  - 先修 [ss_64.cpp](ss_64.cpp)

- [ ] [MMA_64x64x16_F32BF16BF16_SS · BF16 从两个共享内存描述符读取](ss_bf16.cpp)
  - `MMA_64x64x16_F32BF16BF16_SS` 指定 WGMMA 指令的输入格式、操作数来源和累加形状.
  - 每线程 A 操作数由 1 个 uint64_t 表示. B 用一个 64 位描述符, C 有 32 个 float.
  - 先修 [ss_64.cpp](ss_64.cpp), [gmma_fma.cpp](../arch/gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp)

- [ ] [MMA_64x8x8_F32TF32TF32_RS_TN · TF32 从寄存器 A 和共享内存 B 读取](rs_tf32.cpp)
  - `MMA_64x8x8_F32TF32TF32_RS_TN` 指定 WGMMA 指令的输入格式、操作数来源和累加形状.
  - 每线程 A 操作数由 4 个 uint32_t 表示. B 用一个 64 位描述符, C 有 4 个 float.
  - 先修 [ss_64.cpp](ss_64.cpp), [gmma_fma.cpp](../arch/gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp)

- [ ] [as_position_independent_swizzle_tensor · 把共享指针的重排移到张量布局](as_position_independent_swizzle_tensor.cu)
  - `as_position_independent_swizzle_tensor` 在满足对齐的共享内存上, 将字节地址重排转换成元素布局重排, 保留对应元素的地址.
  - 对一块 K 主序 tile 逐项核对转换前后的元素地址和值. 对普通共享视图也核对地址保持.
  - 先修 [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [data.cpp](../tensor/data.cpp), [layout_k_sw32_atom.cpp](../arch/layout_k_sw32_atom.cpp), [tile_to_shape.cpp](../arch/tile_to_shape.cpp)
