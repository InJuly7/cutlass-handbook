# 共享内存操作数与异步乘加

先在主机上核对指令和寄存器数量. 执行 WGMMA 时, 4 个 warp 必须共同发出指令.

SS 的两个输入均使用共享内存描述符，RS 的 A 来自寄存器、B 使用共享内存描述符。每个指令示例核对当前线程实际持有的输出坐标；带 Major 参数的操作也验证可用的 K 和 MN 存储方向。尺寸的扩展由 CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED 启用。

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

- [ ] [MMA_64x8x16_F32BF16BF16_SS · 64×8×16 BF16 与 FP32 累加](mma_64x8x16_f32bf16bf16_ss.cu)
  - `MMA_64x8x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×8×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 4 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x8x32_F32E4M3E4M3_RS_TN · 64×8×32 E4M3 与 FP32 累加](mma_64x8x32_f32e4m3e4m3_rs_tn.cu)
  - `MMA_64x8x32_F32E4M3E4M3_RS_TN` 由一个 warpgroup 执行 64×8×32 E4M3 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 4 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x16x32_F32E4M3E4M3_SS_TN · 64×16×32 E4M3 与 FP32 累加](mma_64x16x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x16x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×16×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 8 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x16x16_F32F16F16_RS · 64×16×16 FP16 与 FP32 累加](mma_64x16x16_f32f16f16_rs.cu)
  - `MMA_64x16x16_F32F16F16_RS` 由一个 warpgroup 执行 64×16×16 FP16 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 8 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x16x16_F32F16F16_SS · 64×16×16 FP16 与 FP32 累加](mma_64x16x16_f32f16f16_ss.cu)
  - `MMA_64x16x16_F32F16F16_SS` 由一个 warpgroup 执行 64×16×16 FP16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 8 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x16x8_F32TF32TF32_RS_TN · 64×16×8 TF32 与 FP32 累加](mma_64x16x8_f32tf32tf32_rs_tn.cu)
  - `MMA_64x16x8_F32TF32TF32_RS_TN` 由一个 warpgroup 执行 64×16×8 TF32 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 8 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x16x16_F32BF16BF16_SS · 64×16×16 BF16 与 FP32 累加](mma_64x16x16_f32bf16bf16_ss.cu)
  - `MMA_64x16x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×16×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 8 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x24x16_F32BF16BF16_SS · 64×24×16 BF16 与 FP32 累加](mma_64x24x16_f32bf16bf16_ss.cu)
  - `MMA_64x24x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×24×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 12 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x32x16_F32BF16BF16_SS · 64×32×16 BF16 与 FP32 累加](mma_64x32x16_f32bf16bf16_ss.cu)
  - `MMA_64x32x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×32×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 16 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x40x16_F32BF16BF16_SS · 64×40×16 BF16 与 FP32 累加](mma_64x40x16_f32bf16bf16_ss.cu)
  - `MMA_64x40x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×40×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 20 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x48x16_F32BF16BF16_SS · 64×48×16 BF16 与 FP32 累加](mma_64x48x16_f32bf16bf16_ss.cu)
  - `MMA_64x48x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×48×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 24 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x56x16_F32BF16BF16_SS · 64×56×16 BF16 与 FP32 累加](mma_64x56x16_f32bf16bf16_ss.cu)
  - `MMA_64x56x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×56×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 28 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x72x16_F32BF16BF16_SS · 64×72×16 BF16 与 FP32 累加](mma_64x72x16_f32bf16bf16_ss.cu)
  - `MMA_64x72x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×72×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 36 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x80x16_F32BF16BF16_SS · 64×80×16 BF16 与 FP32 累加](mma_64x80x16_f32bf16bf16_ss.cu)
  - `MMA_64x80x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×80×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 40 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x88x16_F32BF16BF16_SS · 64×88×16 BF16 与 FP32 累加](mma_64x88x16_f32bf16bf16_ss.cu)
  - `MMA_64x88x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×88×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 44 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x96x16_F32BF16BF16_SS · 64×96×16 BF16 与 FP32 累加](mma_64x96x16_f32bf16bf16_ss.cu)
  - `MMA_64x96x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×96×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 48 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x104x16_F32BF16BF16_SS · 64×104×16 BF16 与 FP32 累加](mma_64x104x16_f32bf16bf16_ss.cu)
  - `MMA_64x104x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×104×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 52 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x112x16_F32BF16BF16_SS · 64×112×16 BF16 与 FP32 累加](mma_64x112x16_f32bf16bf16_ss.cu)
  - `MMA_64x112x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×112×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 56 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x120x16_F32BF16BF16_SS · 64×120×16 BF16 与 FP32 累加](mma_64x120x16_f32bf16bf16_ss.cu)
  - `MMA_64x120x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×120×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 60 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x128x16_F32BF16BF16_SS · 64×128×16 BF16 与 FP32 累加](mma_64x128x16_f32bf16bf16_ss.cu)
  - `MMA_64x128x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×128×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 64 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x136x16_F32BF16BF16_SS · 64×136×16 BF16 与 FP32 累加](mma_64x136x16_f32bf16bf16_ss.cu)
  - `MMA_64x136x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×136×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 68 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x144x16_F32BF16BF16_SS · 64×144×16 BF16 与 FP32 累加](mma_64x144x16_f32bf16bf16_ss.cu)
  - `MMA_64x144x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×144×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 72 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x152x16_F32BF16BF16_SS · 64×152×16 BF16 与 FP32 累加](mma_64x152x16_f32bf16bf16_ss.cu)
  - `MMA_64x152x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×152×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 76 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x160x16_F32BF16BF16_SS · 64×160×16 BF16 与 FP32 累加](mma_64x160x16_f32bf16bf16_ss.cu)
  - `MMA_64x160x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×160×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 80 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x168x16_F32BF16BF16_SS · 64×168×16 BF16 与 FP32 累加](mma_64x168x16_f32bf16bf16_ss.cu)
  - `MMA_64x168x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×168×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 84 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x176x16_F32BF16BF16_SS · 64×176×16 BF16 与 FP32 累加](mma_64x176x16_f32bf16bf16_ss.cu)
  - `MMA_64x176x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×176×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 88 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x184x16_F32BF16BF16_SS · 64×184×16 BF16 与 FP32 累加](mma_64x184x16_f32bf16bf16_ss.cu)
  - `MMA_64x184x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×184×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 92 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x192x16_F32BF16BF16_SS · 64×192×16 BF16 与 FP32 累加](mma_64x192x16_f32bf16bf16_ss.cu)
  - `MMA_64x192x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×192×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 96 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x200x16_F32BF16BF16_SS · 64×200×16 BF16 与 FP32 累加](mma_64x200x16_f32bf16bf16_ss.cu)
  - `MMA_64x200x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×200×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 100 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x208x16_F32BF16BF16_SS · 64×208×16 BF16 与 FP32 累加](mma_64x208x16_f32bf16bf16_ss.cu)
  - `MMA_64x208x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×208×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 104 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x216x16_F32BF16BF16_SS · 64×216×16 BF16 与 FP32 累加](mma_64x216x16_f32bf16bf16_ss.cu)
  - `MMA_64x216x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×216×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 108 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x224x16_F32BF16BF16_SS · 64×224×16 BF16 与 FP32 累加](mma_64x224x16_f32bf16bf16_ss.cu)
  - `MMA_64x224x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×224×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 112 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x232x16_F32BF16BF16_SS · 64×232×16 BF16 与 FP32 累加](mma_64x232x16_f32bf16bf16_ss.cu)
  - `MMA_64x232x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×232×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 116 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x240x16_F32BF16BF16_SS · 64×240×16 BF16 与 FP32 累加](mma_64x240x16_f32bf16bf16_ss.cu)
  - `MMA_64x240x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×240×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 120 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x248x16_F32BF16BF16_SS · 64×248×16 BF16 与 FP32 累加](mma_64x248x16_f32bf16bf16_ss.cu)
  - `MMA_64x248x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×248×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 124 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x256x16_F32BF16BF16_SS · 64×256×16 BF16 与 FP32 累加](mma_64x256x16_f32bf16bf16_ss.cu)
  - `MMA_64x256x16_F32BF16BF16_SS` 由一个 warpgroup 执行 64×256×16 BF16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 128 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x16x32_F32E4M3E4M3_RS_TN · 64×16×32 E4M3 与 FP32 累加](mma_64x16x32_f32e4m3e4m3_rs_tn.cu)
  - `MMA_64x16x32_F32E4M3E4M3_RS_TN` 由一个 warpgroup 执行 64×16×32 E4M3 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 8 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x24x32_F32E4M3E4M3_RS_TN · 64×24×32 E4M3 与 FP32 累加](mma_64x24x32_f32e4m3e4m3_rs_tn.cu)
  - `MMA_64x24x32_F32E4M3E4M3_RS_TN` 由一个 warpgroup 执行 64×24×32 E4M3 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 12 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x32x32_F32E4M3E4M3_RS_TN · 64×32×32 E4M3 与 FP32 累加](mma_64x32x32_f32e4m3e4m3_rs_tn.cu)
  - `MMA_64x32x32_F32E4M3E4M3_RS_TN` 由一个 warpgroup 执行 64×32×32 E4M3 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 16 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x64x32_F32E4M3E4M3_RS_TN · 64×64×32 E4M3 与 FP32 累加](mma_64x64x32_f32e4m3e4m3_rs_tn.cu)
  - `MMA_64x64x32_F32E4M3E4M3_RS_TN` 由一个 warpgroup 执行 64×64×32 E4M3 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 32 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x128x32_F32E4M3E4M3_RS_TN · 64×128×32 E4M3 与 FP32 累加](mma_64x128x32_f32e4m3e4m3_rs_tn.cu)
  - `MMA_64x128x32_F32E4M3E4M3_RS_TN` 由一个 warpgroup 执行 64×128×32 E4M3 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 64 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x24x32_F32E4M3E4M3_SS_TN · 64×24×32 E4M3 与 FP32 累加](mma_64x24x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x24x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×24×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 12 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x32x32_F32E4M3E4M3_SS_TN · 64×32×32 E4M3 与 FP32 累加](mma_64x32x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x32x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×32×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 16 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x40x32_F32E4M3E4M3_SS_TN · 64×40×32 E4M3 与 FP32 累加](mma_64x40x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x40x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×40×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 20 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x48x32_F32E4M3E4M3_SS_TN · 64×48×32 E4M3 与 FP32 累加](mma_64x48x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x48x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×48×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 24 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x56x32_F32E4M3E4M3_SS_TN · 64×56×32 E4M3 与 FP32 累加](mma_64x56x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x56x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×56×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 28 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x72x32_F32E4M3E4M3_SS_TN · 64×72×32 E4M3 与 FP32 累加](mma_64x72x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x72x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×72×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 36 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x80x32_F32E4M3E4M3_SS_TN · 64×80×32 E4M3 与 FP32 累加](mma_64x80x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x80x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×80×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 40 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x88x32_F32E4M3E4M3_SS_TN · 64×88×32 E4M3 与 FP32 累加](mma_64x88x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x88x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×88×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 44 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x96x32_F32E4M3E4M3_SS_TN · 64×96×32 E4M3 与 FP32 累加](mma_64x96x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x96x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×96×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 48 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x104x32_F32E4M3E4M3_SS_TN · 64×104×32 E4M3 与 FP32 累加](mma_64x104x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x104x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×104×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 52 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x112x32_F32E4M3E4M3_SS_TN · 64×112×32 E4M3 与 FP32 累加](mma_64x112x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x112x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×112×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 56 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x120x32_F32E4M3E4M3_SS_TN · 64×120×32 E4M3 与 FP32 累加](mma_64x120x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x120x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×120×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 60 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x128x32_F32E4M3E4M3_SS_TN · 64×128×32 E4M3 与 FP32 累加](mma_64x128x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x128x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×128×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 64 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x136x32_F32E4M3E4M3_SS_TN · 64×136×32 E4M3 与 FP32 累加](mma_64x136x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x136x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×136×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 68 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x144x32_F32E4M3E4M3_SS_TN · 64×144×32 E4M3 与 FP32 累加](mma_64x144x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x144x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×144×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 72 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x152x32_F32E4M3E4M3_SS_TN · 64×152×32 E4M3 与 FP32 累加](mma_64x152x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x152x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×152×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 76 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x160x32_F32E4M3E4M3_SS_TN · 64×160×32 E4M3 与 FP32 累加](mma_64x160x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x160x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×160×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 80 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x168x32_F32E4M3E4M3_SS_TN · 64×168×32 E4M3 与 FP32 累加](mma_64x168x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x168x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×168×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 84 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x176x32_F32E4M3E4M3_SS_TN · 64×176×32 E4M3 与 FP32 累加](mma_64x176x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x176x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×176×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 88 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x184x32_F32E4M3E4M3_SS_TN · 64×184×32 E4M3 与 FP32 累加](mma_64x184x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x184x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×184×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 92 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x192x32_F32E4M3E4M3_SS_TN · 64×192×32 E4M3 与 FP32 累加](mma_64x192x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x192x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×192×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 96 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x200x32_F32E4M3E4M3_SS_TN · 64×200×32 E4M3 与 FP32 累加](mma_64x200x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x200x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×200×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 100 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x208x32_F32E4M3E4M3_SS_TN · 64×208×32 E4M3 与 FP32 累加](mma_64x208x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x208x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×208×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 104 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x216x32_F32E4M3E4M3_SS_TN · 64×216×32 E4M3 与 FP32 累加](mma_64x216x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x216x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×216×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 108 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x224x32_F32E4M3E4M3_SS_TN · 64×224×32 E4M3 与 FP32 累加](mma_64x224x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x224x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×224×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 112 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x232x32_F32E4M3E4M3_SS_TN · 64×232×32 E4M3 与 FP32 累加](mma_64x232x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x232x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×232×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 116 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x240x32_F32E4M3E4M3_SS_TN · 64×240×32 E4M3 与 FP32 累加](mma_64x240x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x240x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×240×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 120 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x248x32_F32E4M3E4M3_SS_TN · 64×248×32 E4M3 与 FP32 累加](mma_64x248x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x248x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×248×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 124 个 FP32 累加值.
  - 该尺寸由扩展 WGMMA 头文件提供.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x256x32_F32E4M3E4M3_SS_TN · 64×256×32 E4M3 与 FP32 累加](mma_64x256x32_f32e4m3e4m3_ss_tn.cu)
  - `MMA_64x256x32_F32E4M3E4M3_SS_TN` 由一个 warpgroup 执行 64×256×32 E4M3 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 128 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp)

- [ ] [MMA_64x32x16_F32F16F16_RS · 64×32×16 FP16 与 FP32 累加](mma_64x32x16_f32f16f16_rs.cu)
  - `MMA_64x32x16_F32F16F16_RS` 由一个 warpgroup 执行 64×32×16 FP16 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 16 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x64x16_F32F16F16_RS · 64×64×16 FP16 与 FP32 累加](mma_64x64x16_f32f16f16_rs.cu)
  - `MMA_64x64x16_F32F16F16_RS` 由一个 warpgroup 执行 64×64×16 FP16 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 32 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x128x16_F32F16F16_RS · 64×128×16 FP16 与 FP32 累加](mma_64x128x16_f32f16f16_rs.cu)
  - `MMA_64x128x16_F32F16F16_RS` 由一个 warpgroup 执行 64×128×16 FP16 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 64 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x256x16_F32F16F16_RS · 64×256×16 FP16 与 FP32 累加](mma_64x256x16_f32f16f16_rs.cu)
  - `MMA_64x256x16_F32F16F16_RS` 由一个 warpgroup 执行 64×256×16 FP16 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 128 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x32x16_F32F16F16_SS · 64×32×16 FP16 与 FP32 累加](mma_64x32x16_f32f16f16_ss.cu)
  - `MMA_64x32x16_F32F16F16_SS` 由一个 warpgroup 执行 64×32×16 FP16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 16 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x64x16_F32F16F16_SS · 64×64×16 FP16 与 FP32 累加](mma_64x64x16_f32f16f16_ss.cu)
  - `MMA_64x64x16_F32F16F16_SS` 由一个 warpgroup 执行 64×64×16 FP16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 32 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x128x16_F32F16F16_SS · 64×128×16 FP16 与 FP32 累加](mma_64x128x16_f32f16f16_ss.cu)
  - `MMA_64x128x16_F32F16F16_SS` 由一个 warpgroup 执行 64×128×16 FP16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 64 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x256x16_F32F16F16_SS · 64×256×16 FP16 与 FP32 累加](mma_64x256x16_f32f16f16_ss.cu)
  - `MMA_64x256x16_F32F16F16_SS` 由一个 warpgroup 执行 64×256×16 FP16 与 FP32 累加。A 和 B 均取自共享内存。
  - A 和 B 均取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 128 个 FP32 累加值.
  - 分别检查 K 主序和物理共享布局改为 MN 主序时的输出.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [layout_mn_inter_atom.cpp](../arch/layout_mn_inter_atom.cpp)

- [ ] [MMA_64x32x8_F32TF32TF32_RS_TN · 64×32×8 TF32 与 FP32 累加](mma_64x32x8_f32tf32tf32_rs_tn.cu)
  - `MMA_64x32x8_F32TF32TF32_RS_TN` 由一个 warpgroup 执行 64×32×8 TF32 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 16 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x64x8_F32TF32TF32_RS_TN · 64×64×8 TF32 与 FP32 累加](mma_64x64x8_f32tf32tf32_rs_tn.cu)
  - `MMA_64x64x8_F32TF32TF32_RS_TN` 由一个 warpgroup 执行 64×64×8 TF32 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 32 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x128x8_F32TF32TF32_RS_TN · 64×128×8 TF32 与 FP32 累加](mma_64x128x8_f32tf32tf32_rs_tn.cu)
  - `MMA_64x128x8_F32TF32TF32_RS_TN` 由一个 warpgroup 执行 64×128×8 TF32 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 64 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [MMA_64x256x8_F32TF32TF32_RS_TN · 64×256×8 TF32 与 FP32 累加](mma_64x256x8_f32tf32tf32_rs_tn.cu)
  - `MMA_64x256x8_F32TF32TF32_RS_TN` 由一个 warpgroup 执行 64×256×8 TF32 与 FP32 累加。A 取自寄存器，B 取自共享内存。
  - A 取自寄存器，B 取自共享内存。输入随矩阵坐标变化，每个线程按输出坐标核对自己持有的 128 个 FP32 累加值.
  - WGMMA 由四个 warp 共同提供操作数并发出指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_operands.cu](shared_operands.cu), [warpgroup_fence_operand.cu](warpgroup_fence_operand.cu), [make_identity_tensor.cpp](../tensor/make_identity_tensor.cpp), [partition_fragment_a.cpp](../atom/partition_fragment_a.cpp)

- [ ] [SM90_U16x2_STSM_T · 把 warp 寄存器转置存成一个共享矩阵](stsm_transpose_x1.cu)
  - `SM90_U16x2_STSM_T` 把 warp 寄存器转置存成一个共享矩阵
  - 每个 lane 提交一个含两个半字的寄存器, 逐项验证 8×8 目的矩阵的转置位置.
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm75_u16x2_ldsm_t.cu](../arch/sm75_u16x2_ldsm_t.cu), [stsm_transpose_x2.cu](stsm_transpose_x2.cu)

- [ ] [rs_op_selector · 选择寄存器 A 与共享内存 B 的 GMMA](rs_op_selector.cpp)
  - `rs_op_selector` 选择寄存器 A 与共享内存 B 的 GMMA
  - 对 FP16 输入和 FP32 累加, 编译期核对 N=64 与 N=128 时的操作类型.
  - 先修 [mma_64x64x16_f32f16f16_rs.cu](mma_64x64x16_f32f16f16_rs.cu), [mma_64x128x16_f32f16f16_rs.cu](mma_64x128x16_f32f16f16_rs.cu), [ss_op_selector.cpp](ss_op_selector.cpp)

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
  - 先修 [tiled_mma.cpp](../atom/tiled_mma.cpp), [alayout_64x16.cpp](alayout_64x16.cpp), [major.cpp](major.cpp), [mma_64x64x16_f32f16f16_rs.cu](mma_64x64x16_f32f16f16_rs.cu)

- [ ] [TiledMMA::FrgTypeA · 检查 A 片段的存储形式](tiled_mma_frg_type_a.cpp)
  - `TiledMMA::FrgTypeA` 读取由 MMA traits 决定的 A 片段类型
  - SS 的 A 是共享内存描述符，RS 的 A 保存寄存器元素。
  - Blackwell SM100 的 SS 使用共享内存描述符，TS 的 A 使用 Tensor Memory 片段。SM120 的 E2M1 输入以 uint8_t 保存 A 片段。
  - 先修 [make_tiled_mma.cpp](../atom/make_tiled_mma.cpp), [mma_64x16x16_f32f16f16_ss.cu](mma_64x16x16_f32f16f16_ss.cu), [mma_64x16x16_f32f16f16_rs.cu](mma_64x16x16_f32f16f16_rs.cu), [descriptor_iterator.cpp](../arch/descriptor_iterator.cpp), [tiled_mma.cpp](../atom/tiled_mma.cpp), [umma_major.cpp](../arch/umma_major.cpp), [sm100_mma_f16bf16_ss.cu](../arch/sm100_mma_f16bf16_ss.cu), [sm100_mma_f16bf16_ts.cu](../arch/sm100_mma_f16bf16_ts.cu), [sm120_16x8x32_tn.cu](../arch/sm120_16x8x32_tn.cu), [umma_tmem_frg_base.cpp](../arch/umma_tmem_frg_base.cpp)

- [ ] [TiledMMA::FrgTypeB · 检查 B 片段的存储形式](tiled_mma_frg_type_b.cpp)
  - `TiledMMA::FrgTypeB` 读取由 MMA traits 决定的 B 片段类型
  - Hopper GMMA 的 SS 与 RS 都通过描述符读取 B，改变 A 的来源不会改变 B 的片段类型。
  - SM100 SS 与 TS 的 B 继续使用共享内存描述符。SM120 的 E2M1 操作以 uint8_t 保存 B 片段。
  - 先修 [make_tiled_mma.cpp](../atom/make_tiled_mma.cpp), [mma_64x16x16_f32f16f16_ss.cu](mma_64x16x16_f32f16f16_ss.cu), [mma_64x16x16_f32f16f16_rs.cu](mma_64x16x16_f32f16f16_rs.cu), [descriptor_iterator.cpp](../arch/descriptor_iterator.cpp), [tiled_mma.cpp](../atom/tiled_mma.cpp), [umma_major.cpp](../arch/umma_major.cpp), [sm100_mma_f16bf16_ss.cu](../arch/sm100_mma_f16bf16_ss.cu), [sm100_mma_f16bf16_ts.cu](../arch/sm100_mma_f16bf16_ts.cu), [sm120_16x8x32_tn.cu](../arch/sm120_16x8x32_tn.cu)
