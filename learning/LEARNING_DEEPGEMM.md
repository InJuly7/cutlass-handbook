# DeepGEMM - Hopper - 学习进度 14/153

普通和分组 FP8/BF16 GEMM, MQA logits, TF32 预归一化及通用 JIT 入口.

源码匹配 62 - 必要先修 87 - 代表实验 4.

源码匹配包含项目对同类指令的包装; 必要先修取自 demo 元数据.
按编号学习, 已学的共享 demo 可直接跳过. [x] 已学 - [ ] 未学, 完成时间格式 MM-DD HH:MM.
修改勾选后运行 `python3 tools/learning.py progress`, 同步到 [总学习进度](../LEARNING.md).

## 布局, 张量, 数值与编译期基础 (14/39)

- [001. Int - 编译期整数 - 源码接口](../cute/layout/int.cpp) [x] 12-20 15:19
- [002. min - 限制预览范围 - 源码接口](../cute/layout/min.cu) [x] 12-20 15:19
- [003. max - 比较两段空间需求 - 源码接口](../cute/layout/max.cu) [x] 12-20 15:19
- [004. make_shape - 按轴排列长度 - 先修](../cute/layout/make_shape.cu) [x] 12-20 15:19
- [005. rank - 最外层有几个轴 - 先修](../cute/layout/rank.cu) [x] 12-20 15:19
- [006. get - 按下标取一项 - 源码接口](../cute/layout/get.cu) [x] 12-20 15:19
- [007. make_stride - 沿每个轴走一步有多远 - 先修](../cute/layout/make_stride.cu) [x] 12-20 15:19
- [008. make_layout - 坐标如何变成偏移 - 先修](../cute/layout/make_layout.cu) [x] 12-20 15:19
- [009. size - 有多少个逻辑位置 - 先修](../cute/layout/size.cu) [x] 12-20 15:19
- [010. cosize - 偏移覆盖多少格 - 先修](../cute/layout/cosize.cu) [x] 12-20 15:19
- [011. stride - 读取某一轴的步长 - 先修](../cute/layout/stride.cu) [x] 12-20 15:19
- [012. GenRowMajor - 行主序 - 先修](../cute/layout/gen_row_major.cu) [x] 12-20 15:19
- [013. GenColMajor - 列主序 - 先修](../cute/layout/gen_col_major.cu) [x] 12-20 15:19
- [014. composition - 组合两个布局 - 先修](../cute/layout/composition.cu) [x] 12-20 15:25
- [015. Swizzle - 按位重排偏移 - 先修](../cute/layout/swizzle.cu) [ ]
- [016. logical_divide - 拆分布局的轴 - 先修](../cute/layout/logical_divide.cu) [ ]
- [017. cute::index_sequence - 用类型携带编译期下标包 - 源码接口](../cute/layout/index_sequence.cpp) [ ]
- [018. cute::make_index_sequence - 生成从零到上界之前的编译期下标 - 源码接口](../cute/layout/make_index_sequence.cpp) [ ]
- [019. half_t - 半精度数值 - 先修](../cutlass/numeric/half_t.cu) [ ]
- [020. Array - 固定长度数组 - 先修](../cutlass/numeric/array.cu) [ ]
- [021. AlignedArray - 对齐由类型保证 - 先修](../cutlass/numeric/aligned_array.cu) [ ]
- [022. sizeof_bits - 按位计算访问宽度 - 先修](../cutlass/numeric/sizeof_bits.cpp) [ ]
- [023. bfloat16_t - 浮点元素的存储宽度 - 源码接口](../cutlass/numeric/bf16.cu) [ ]
- [024. float_e2m1_t - 表示有符号的四位浮点输入 - 源码接口](../cutlass/numeric/float_e2m1_t.cu) [ ]
- [025. float_ue8m0_t - 用八位指数表示正的缩放因子 - 代表实验](../cutlass/numeric/float_ue8m0_t.cu) [ ]
- [026. cutlass::ceil_div - 向上取整计算 tile 数量 - 源码接口](../cutlass/numeric/ceil_div.cu) [ ]
- [027. make_tensor - 视图, 自有存储和别名 - 先修](../cute/tensor/make_tensor.cu) [ ]
- [028. Tensor - 由构造结果推导张量类型 - 先修](../cute/tensor/tensor.cu) [ ]
- [029. value_type - 从张量类型取得元素类型 - 先修](../cute/tensor/value_type.cu) [ ]
- [030. make_coord - 用一组下标定位元素 - 先修](../cute/tensor/make_coord.cu) [ ]
- [031. _ - 切片时保留一轴 - 源码接口](../cute/tensor/underscore.cu) [ ]
- [032. make_identity_tensor - 用坐标追踪元素 - 先修](../cute/tensor/make_identity_tensor.cu) [ ]
- [033. tiled_divide - 块内位置与块编号 - 先修](../cute/tensor/tiled_divide.cu) [ ]
- [034. make_tile - 组合各轴分块描述 - 先修](../cute/tensor/make_tile.cu) [ ]
- [035. cute::Tile - 显式写出分块类型 - 先修](../cute/tensor/tile.cpp) [ ]
- [036. local_tile - 按块坐标选取元素 - 先修](../cute/tensor/local_tile.cu) [ ]
- [037. uint128_t - 128 位访问单位 - 先修](../cute/tensor/uint128.cpp) [ ]
- [038. make_gmem_ptr - 全局内存指针标签 - 先修](../cute/tensor/make_gmem_ptr.cu) [ ]
- [039. make_smem_ptr - 共享内存指针标签 - 先修](../cute/tensor/make_smem_ptr.cu) [ ]

## 线程复制与 warp 级乘加 (0/33)

- [040. fill - 写入同一个值 - 先修](../cute/algorithm/fill.cu) [ ]
- [041. clear - 将所有位置清零 - 先修](../cute/algorithm/clear.cu) [ ]
- [042. make_fragment_like - 创建独立片段 - 先修](../cute/algorithm/make_fragment_like.cu) [ ]
- [043. copy - 分配片段与复制数据 - 先修](../cute/algorithm/copy.cu) [ ]
- [044. gemm - 沿共同轴累加 - 先修](../cute/algorithm/gemm.cu) [ ]
- [045. UniversalCopy - 指定一次赋值的访问类型 - 先修](../cute/atom/universal_copy.cu) [ ]
- [046. Copy_Traits - 复制操作的 traits 类型 - 先修](../cute/atom/copy_traits.cpp) [ ]
- [047. Copy_Atom - 将复制操作与元素类型绑定 - 先修](../cute/atom/copy_atom.cu) [ ]
- [048. Copy_Atom::NumValSrc - 源操作数中包含的逻辑元素数 - 先修](../cute/atom/copy_atom_num_val_src.cpp) [ ]
- [049. Copy_Atom::NumValDst - 目标操作数中包含的逻辑元素数 - 先修](../cute/atom/copy_atom_num_val_dst.cpp) [ ]
- [050. make_tiled_copy - 把线程布局和值布局组合为复制计划 - 先修](../cute/atom/make_tiled_copy.cu) [ ]
- [051. get_slice - 选取编号对应的线程对象 - 先修](../cute/atom/get_slice.cu) [ ]
- [052. get_thread_slice - 按编号取得复制对象 - 先修](../cute/atom/get_thread_slice.cu) [ ]
- [053. partition_S - 线程从哪里读 - 先修](../cute/atom/partition_s.cu) [ ]
- [054. partition_D - 线程向哪里写 - 先修](../cute/atom/partition_d.cu) [ ]
- [055. SM80_16x8x16_F16F16F16F16_TN - warp 级 mma.sync指令家族 - 先修](../cute/atom/sm80_mma.cpp) [ ]
- [056. ARegisters - 每个线程的 A 寄存器 - 先修](../cute/atom/a_registers.cpp) [ ]
- [057. BRegisters - 每个线程的 B 寄存器 - 先修](../cute/atom/b_registers.cpp) [ ]
- [058. CRegisters - 每个线程的 C 寄存器 - 先修](../cute/atom/c_registers.cpp) [ ]
- [059. MMA_Traits - 乘加操作的 traits 类型 - 先修](../cute/atom/mma_traits.cpp) [ ]
- [060. MMA_Traits::Shape_MNK - 读取乘加的 M, N, K - 先修](../cute/atom/mma_traits_shape_mnk.cpp) [ ]
- [061. MMA_Atom - 把乘加操作封装为原子 - 先修](../cute/atom/mma_atom.cpp) [ ]
- [062. make_tiled_mma - 从单个原子构造乘加计划 - 先修](../cute/atom/make_tiled_mma.cu) [ ]
- [063. partition_A - 定位线程的左输入 - 先修](../cute/atom/partition_a.cu) [ ]
- [064. partition_B - 定位线程的右输入 - 先修](../cute/atom/partition_b.cu) [ ]
- [065. partition_C - 线程持有的输出视图 - 先修](../cute/atom/partition_c.cu) [ ]
- [066. partition_fragment_C - 私有输出片段 - 先修](../cute/atom/partition_fragment_c.cu) [ ]
- [067. partition_fragment_A - 左输入的私有片段 - 先修](../cute/atom/partition_fragment_a.cu) [ ]
- [068. partition_fragment_B - 右输入的私有片段 - 先修](../cute/atom/partition_fragment_b.cu) [ ]
- [069. 组合 - 区分乘加的输入片段和输出片段 - 先修](../cute/atom/mma_accumulate.cu) [ ]
- [070. SM80_16x8x16_F16F16F16F16_TN - warp 级 mma.sync设备验证 - 代表实验](../cute/atom/sm80_mma_f16_f32.cu) [ ]
- [071. MMA_Traits::ValTypeA - 读取操作 A 的逻辑元素类型 - 先修](../cute/atom/mma_traits_val_type_a.cpp) [ ]
- [072. MMA_Traits::ValTypeB - 读取操作 B 的逻辑元素类型 - 先修](../cute/atom/mma_traits_val_type_b.cpp) [ ]

## 屏障, TMA, 流水线与 cluster (0/66)

- [073. Layout_K_SW128_Atom - 128 字节重排的连续方向 - 先修](../cute/arch/layout_k_sw128.cu) [ ]
- [074. Layout_MN_SW128_Atom - 128 字节重排的连续方向 - 先修](../cute/arch/layout_mn_sw128.cu) [ ]
- [075. tile_to_shape - 扩展布局到指定形状 - 先修](../cute/arch/tile_to_shape.cu) [ ]
- [076. fence_barrier_init - 发布屏障初始化 - 源码接口](../cute/arch/fence_barrier_init.cu) [ ]
- [077. ClusterBarrier - 共享内存中的屏障对象 - 先修](../cute/arch/cluster_barrier_type.cu) [ ]
- [078. ClusterBarrier::init - 初始化到达计数 - 源码接口](../cute/arch/cluster_barrier_init.cu) [ ]
- [079. ClusterBarrier::arrive - 登记一次到达 - 源码接口](../cute/arch/cluster_barrier_arrive.cu) [ ]
- [080. ClusterBarrier::wait - 等待指定相位结束 - 源码接口](../cute/arch/cluster_barrier_wait.cu) [ ]
- [081. ClusterTransactionBarrier - 到达计数和事务字节数 - 源码接口](../cute/arch/transaction_barrier.cu) [ ]
- [082. ClusterTransactionBarrier::arrive_and_expect_tx - 到达并登记事务字节数 - 源码接口](../cute/arch/arrive_and_expect_tx.cu) [ ]
- [083. fence_view_async_shared - 共享内存的异步可见性 - 先修](../cute/arch/fence_view_async_shared.cu) [ ]
- [084. SM90_TMA_LOAD - TMA 读入 - 先修](../cute/arch/sm90_tma_load.cu) [ ]
- [085. SM90_TMA_STORE - TMA 写出 - 先修](../cute/arch/sm90_tma_store.cu) [ ]
- [086. make_tma_copy - 用两种布局构造传输计划 - 先修](../cute/arch/make_tma_copy.cu) [ ]
- [087. get_tma_tensor - 按全局形状生成坐标视图 - 先修](../cute/arch/get_tma_tensor.cu) [ ]
- [088. tma_store_arrive - 提交异步写出组 - 源码接口](../cute/arch/tma_store_arrive.cu) [ ]
- [089. tma_store_wait - 等待写出组读取完毕 - 源码接口](../cute/arch/tma_store_wait.cu) [ ]
- [090. with - 绑定加载完成屏障 - 先修](../cute/arch/with.cu) [ ]
- [091. 组合 - 一个 warp 协同完成 TMA 往返复制 - 先修](../cute/arch/tma_roundtrip.cu) [ ]
- [092. ScaleOut - 是否使用旧的累加值 - 源码接口](../cute/arch/scale_out.cpp) [ ]
- [093. MMA_64x8x32_F32E4M3E4M3_SS_TN - WGMMA 共享内存 A, B指令家族 - 源码接口](../cute/arch/gmma_n8.cpp) [ ]
- [094. float_e4m3_t - FP8 元素宽度 - 源码接口](../cute/arch/float_e4m3.cu) [ ]
- [095. LayoutType - 共享内存布局的编码 - 源码接口](../cute/arch/layout_type.cpp) [ ]
- [096. GmmaDescriptor - 字节偏移的编码单位 - 源码接口](../cute/arch/gmma_descriptor.cu) [ ]
- [097. Layout_K_SW32_Atom - K 连续的 32 字节基本布局 - 先修](../cute/arch/layout_k_sw32_atom.cu) [ ]
- [098. Layout_MN_INTER_Atom - MN 连续的 16 字节基本布局 - 先修](../cute/arch/layout_mn_inter_atom.cu) [ ]
- [099. cast_smem_ptr_to_uint - 取得共享内存地址空间中的字节地址 - 源码接口](../cute/arch/cast_smem_ptr_to_uint.cu) [ ]
- [100. GmmaDescriptor::reg32_ - 访问 GMMA 描述符的低高 32 位 - 源码接口](../cute/arch/gmma_descriptor_reg32.cu) [ ]
- [101. make_tma_atom - 以单个块构造传输原子 - 先修](../cute/tma/make_tma_atom.cu) [ ]
- [102. get_tma_descriptor - 取出描述符地址 - 先修](../cute/tma/get_tma_descriptor.cu) [ ]
- [103. prefetch_tma_descriptor - 预取描述符 - 源码接口](../cute/tma/prefetch_tma_descriptor.cu) [ ]
- [104. SM90_TMA_LOAD_MULTICAST - 构造多播加载计划 - 先修](../cute/tma/multicast.cu) [ ]
- [105. TmaDescriptor - 描述一个全局张量映射 - 源码接口](../cute/tma/tma_descriptor.cu) [ ]
- [106. CacheHintSm90 - 编码 Hopper 的 TMA 缓存提示 - 源码接口](../cute/tma/cache_hint_sm90.cpp) [ ]
- [107. tma_store_fence - 向 TMA 发布共享内存写入 - 源码接口](../cute/tma/tma_store_fence.cu) [ ]
- [108. SM90_TMA_LOAD_2D - 从 2 维描述符读取一块 - 源码接口](../cute/tma/load_2d.cu) [ ]
- [109. SM90_TMA_STORE_2D - 向 2 维全局张量写回 - 源码接口](../cute/tma/store_2d.cu) [ ]
- [110. SM90_TMA_REDUCE_ADD_2D - 向 2 维全局张量累加 - 源码接口](../cute/tma/reduce_add_2d.cu) [ ]
- [111. SM90_TMA_LOAD_3D - 从 3 维描述符读取一块 - 源码接口](../cute/tma/load_3d.cu) [ ]
- [112. SM90_TMA_STORE_3D - 向 3 维全局张量写回 - 源码接口](../cute/tma/store_3d.cu) [ ]
- [113. SM90_TMA_REDUCE_ADD_3D - 向 3 维全局张量累加 - 源码接口](../cute/tma/reduce_add_3d.cu) [ ]
- [114. tma_desc_commit_group - 提交描述符相关的异步操作组 - 源码接口](../cute/tma/tma_desc_commit_group.cu) [ ]
- [115. tma_desc_wait_group - 等待已提交组的源读取结束 - 源码接口](../cute/tma/tma_desc_wait_group.cu) [ ]
- [116. SM90_BULK_COPY_S2G - 把共享内存的一段连续字节写回全局内存 - 源码接口](../cute/tma/bulk_copy_s2g.cu) [ ]
- [117. SM90_TMA_LOAD_4D - 加载 4 维张量的一块 - 源码接口](../cute/tma/load_4d.cu) [ ]
- [118. SM90_TMA_LOAD_5D - 加载 5 维张量的一块 - 源码接口](../cute/tma/load_5d.cu) [ ]
- [119. NumThreadsPerWarp - 一个 warp 的线程数 - 先修](../cutlass/pipeline/warp_size.cpp) [ ]
- [120. NumThreadsPerWarpGroup - 一个 warpgroup 的线程数 - 先修](../cutlass/pipeline/warpgroup_size.cpp) [ ]
- [121. canonical_warp_idx_sync - 获得块内一致的 warp 编号 - 源码接口](../cutlass/pipeline/warp_idx.cu) [ ]
- [122. elect_one_sync - 从一个 warp 选出发起者 - 源码接口](../cutlass/pipeline/elect.cu) [ ]
- [123. NamedBarrier - 保存屏障编号与参与线程数 - 源码接口](../cutlass/pipeline/named_barrier.cu) [ ]
- [124. ReservedNamedBarriers - 区分库保留编号与用户屏障编号 - 先修](../cutlass/pipeline/reserved_named_barriers.cpp) [ ]
- [125. NamedBarrier::sync - 在指定编号屏障同步 - 源码接口](../cutlass/pipeline/named_barrier_sync.cu) [ ]
- [126. Status - 区分成功和失败 - 先修](../cutlass/gemm/status.cpp) [ ]
- [127. ClusterLaunchParams - 描述线程块怎样组成集群 - 先修](../cute/cluster/cluster_launch_params.cu) [ ]
- [128. launch_kernel_on_cluster - 按集群配置提交 kernel - 先修](../cute/cluster/cluster_launch.cu) [ ]
- [129. block_rank_in_cluster - 读取当前块在集群内的编号 - 源码接口](../cute/cluster/cluster_rank.cu) [ ]
- [130. cluster_sync - 同步集群内的块 - 先修](../cute/cluster/cluster_sync.cu) [ ]
- [131. cluster_wait - 等到已到达的集群屏障完成 - 源码接口](../cute/cluster/cluster_wait.cu) [ ]
- [132. cluster_arrive_relaxed - 把集群到达与等待拆成两步 - 源码接口](../cute/cluster/cluster_arrive_relaxed.cu) [ ]
- [133. SM90_TMA_LOAD_MULTICAST_2D - 把 2 维 tile 送到两个线程块 - 源码接口](../cute/cluster/tma_multicast_2d.cu) [ ]
- [134. SM90_TMA_LOAD_MULTICAST_3D - 把 3 维 tile 送到两个线程块 - 源码接口](../cute/cluster/tma_multicast_3d.cu) [ ]
- [135. block_id_in_cluster - 读取集群内的三维块坐标 - 先修](../cute/cluster/block_id_in_cluster.cu) [ ]
- [136. SM90_TMA_LOAD_MULTICAST_4D - 向两个块多播 4 维张量的一块 - 源码接口](../cute/cluster/tma_multicast_4d.cu) [ ]
- [137. SM90_TMA_LOAD_MULTICAST_5D - 向两个块多播 5 维张量的一块 - 源码接口](../cute/cluster/tma_multicast_5d.cu) [ ]
- [138. cluster_id_in_grid - 读取网格中的集群坐标 - 源码接口](../cute/cluster/cluster_id_in_grid.cu) [ ]

## WGMMA, 设备调度与尾处理 (0/15)

- [139. GMMA::Major - 选择输入连续方向 - 源码接口](../cute/gmma/major.cpp) [ ]
- [140. make_fragment_A - 从已分片的 A 构造操作数 - 先修](../cute/gmma/make_fragment_a.cu) [ ]
- [141. make_fragment_B - 从已分片的 B 构造操作数 - 先修](../cute/gmma/make_fragment_b.cu) [ ]
- [142. warpgroup_arrive - 为异步矩阵乘建立寄存器顺序 - 源码接口](../cute/gmma/warpgroup_arrive.cu) [ ]
- [143. warpgroup_commit_batch - 提交当前异步乘加组 - 源码接口](../cute/gmma/warpgroup_commit_batch.cu) [ ]
- [144. warpgroup_wait - 等到只剩指定数量的未完成组 - 源码接口](../cute/gmma/warpgroup_wait.cu) [ ]
- [145. 组合 - 让整个 warpgroup 检查同一个内积 - 先修](../cute/gmma/shared_operands.cu) [ ]
- [146. warpgroup_reg_dealloc - 减少每线程的寄存器预算 - 源码接口](../cute/gmma/warpgroup_reg_dealloc.cu) [ ]
- [147. warpgroup_reg_alloc - 增加每线程的寄存器预算 - 源码接口](../cute/gmma/warpgroup_reg_alloc.cu) [ ]
- [148. warpgroup_fence_operand - 约束编译器对累加值的排序 - 源码接口](../cute/gmma/warpgroup_fence_operand.cu) [ ]
- [149. fma - 直接提交 WGMMA 寄存器乘加 - 源码接口](../cute/gmma/fma.cu) [ ]
- [150. MMA_64x8x8_F32TF32TF32_RS_TN - WGMMA 寄存器 A, 共享内存 B指令家族 - 源码接口](../cute/gmma/rs_tf32.cpp) [ ]
- [151. MMA_64x8x32_F32E4M3E4M3_SS_TN - WGMMA 共享内存 A, B设备验证 - 代表实验](../cute/gmma/mma_64x8x16_f32bf16bf16_ss.cu) [ ]
- [152. MMA_64x8x8_F32TF32TF32_RS_TN - WGMMA 寄存器 A, 共享内存 B设备验证 - 代表实验](../cute/gmma/mma_64x8x32_f32e4m3e4m3_rs_tn.cu) [ ]
- [153. cute::tuple - 组合不同类型的参数 - 源码接口](../cutlass/epilogue/tuple.cu) [ ]
