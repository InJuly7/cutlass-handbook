# FlashMLA · Hopper · 学习进度 0/190

SM90 dense decode、sparse decode、sparse prefill 与 SplitKV 合并。

源码匹配 116 · 必要先修 67 · 代表实验 7。

源码匹配包含项目对同类指令的包装；必要先修取自 demo 元数据。
按编号学习，已学的共享 demo 可直接跳过。✅ 已学 · ⬜ 未学，完成时间格式 MM-DD HH:MM。
修改勾选后运行 `python3 tools/learning.py progress`，同步到 [总学习进度](../LEARNING.md)。

## 布局、张量、数值与编译期基础（0/53）

- [001. Int · 编译期整数 · 源码接口](../cute/layout/int.cpp) ⬜
- [002. min · 限制预览范围 · 源码接口](../cute/layout/min.cu) ⬜
- [003. max · 比较两段空间需求 · 源码接口](../cute/layout/max.cu) ⬜
- [004. make_shape · 按轴排列长度 · 源码接口](../cute/layout/make_shape.cu) ⬜
- [005. Shape · 显式写出形状类型 · 源码接口](../cute/layout/shape.cpp) ⬜
- [006. rank · 最外层有几个轴 · 先修](../cute/layout/rank.cu) ⬜
- [007. get · 按下标取一项 · 先修](../cute/layout/get.cu) ⬜
- [008. make_stride · 沿每个轴走一步有多远 · 源码接口](../cute/layout/make_stride.cu) ⬜
- [009. Stride · 显式写出步长类型 · 源码接口](../cute/layout/stride_type.cpp) ⬜
- [010. make_layout · 坐标如何变成偏移 · 源码接口](../cute/layout/make_layout.cu) ⬜
- [011. size · 有多少个逻辑位置 · 源码接口](../cute/layout/size.cu) ⬜
- [012. cosize · 偏移覆盖多少格 · 先修](../cute/layout/cosize.cu) ⬜
- [013. stride · 读取某一轴的步长 · 先修](../cute/layout/stride.cu) ⬜
- [014. GenRowMajor · 行主序 · 源码接口](../cute/layout/gen_row_major.cu) ⬜
- [015. GenColMajor · 列主序 · 先修](../cute/layout/gen_col_major.cu) ⬜
- [016. composition · 组合两个布局 · 源码接口](../cute/layout/composition.cu) ⬜
- [017. Swizzle · 按位重排偏移 · 先修](../cute/layout/swizzle.cu) ⬜
- [018. logical_divide · 拆分布局的轴 · 先修](../cute/layout/logical_divide.cu) ⬜
- [019. cute::Layout · 显式指定布局类型 · 源码接口](../cute/layout/layout.cpp) ⬜
- [020. cosize_v · 按类型确定存储跨度 · 源码接口](../cute/layout/cosize_v.cpp) ⬜
- [021. cute::shape · 从布局取回形状 · 先修](../cute/layout/shape_of.cu) ⬜
- [022. ceil_div · 计算覆盖范围所需的块数 · 源码接口](../cute/layout/ceil_div.cu) ⬜
- [023. LayoutRight · 末轴连续的紧凑布局 · 源码接口](../cute/layout/layout_right.cu) ⬜
- [024. coalesce · 合并可线性表达的相邻模式 · 源码接口](../cute/layout/coalesce.cu) ⬜
- [025. flatten · 展开层次形状和布局 · 源码接口](../cute/layout/flatten.cu) ⬜
- [026. half_t · 半精度数值 · 源码接口](../cutlass/numeric/half_t.cu) ⬜
- [027. Array · 固定长度数组 · 先修](../cutlass/numeric/array.cu) ⬜
- [028. AlignedArray · 对齐由类型保证 · 先修](../cutlass/numeric/aligned_array.cu) ⬜
- [029. bfloat16_t · 浮点元素的存储宽度 · 源码接口](../cutlass/numeric/bf16.cu) ⬜
- [030. cutlass::ceil_div · 向上取整计算 tile 数量 · 源码接口](../cutlass/numeric/ceil_div.cu) ⬜
- [031. make_tensor · 视图、自有存储和别名 · 源码接口](../cute/tensor/make_tensor.cu) ⬜
- [032. Tensor · 由构造结果推导张量类型 · 源码接口](../cute/tensor/tensor.cu) ⬜
- [033. value_type · 从张量类型取得元素类型 · 先修](../cute/tensor/value_type.cu) ⬜
- [034. make_coord · 用一组下标定位元素 · 源码接口](../cute/tensor/make_coord.cu) ⬜
- [035. _ · 切片时保留一轴 · 源码接口](../cute/tensor/underscore.cu) ⬜
- [036. data · 取得切片的存储起点 · 源码接口](../cute/tensor/data.cu) ⬜
- [037. make_identity_tensor · 用坐标追踪元素 · 先修](../cute/tensor/make_identity_tensor.cu) ⬜
- [038. tiled_divide · 块内位置与块编号 · 先修](../cute/tensor/tiled_divide.cu) ⬜
- [039. make_tile · 组合各轴分块描述 · 先修](../cute/tensor/make_tile.cu) ⬜
- [040. cute::Tile · 显式写出分块类型 · 源码接口](../cute/tensor/tile.cpp) ⬜
- [041. local_tile · 按块坐标选取元素 · 源码接口](../cute/tensor/local_tile.cu) ⬜
- [042. group_modes · 把相邻轴合成一个可索引的轴 · 先修](../cute/tensor/group_modes.cu) ⬜
- [043. select · 提取指定的轴 · 先修](../cute/tensor/select.cu) ⬜
- [044. Step · 分块时忽略一个轴 · 源码接口](../cute/tensor/step.cu) ⬜
- [045. uint128_t · 128 位访问单位 · 源码接口](../cute/tensor/uint128.cpp) ⬜
- [046. make_gmem_ptr · 全局内存指针标签 · 源码接口](../cute/tensor/make_gmem_ptr.cu) ⬜
- [047. make_smem_ptr · 共享内存指针标签 · 源码接口](../cute/tensor/make_smem_ptr.cu) ⬜
- [048. flat_divide · 将块内轴和块号轴并列 · 源码接口](../cute/tensor/flat_divide.cu) ⬜
- [049. array_aligned · 按布局和字节对齐分配存储 · 源码接口](../cute/tensor/array_aligned.cu) ⬜
- [050. cute::Coord · 显式构造坐标类型 · 源码接口](../cute/tensor/coord_type.cu) ⬜
- [051. Tensor::layout · 取出张量的布局对象 · 源码接口](../cute/tensor/tensor_layout.cu) ⬜
- [052. cute::layout · 通过自由函数取得张量布局 · 源码接口](../cute/tensor/layout_of.cu) ⬜
- [053. thread0 · 只让整个网格的首线程执行 · 源码接口](../cute/util/thread0.cu) ⬜

## 线程复制与 warp 级乘加（0/48）

- [054. fill · 写入同一个值 · 源码接口](../cute/algorithm/fill.cu) ⬜
- [055. clear · 将所有位置清零 · 先修](../cute/algorithm/clear.cu) ⬜
- [056. make_fragment_like · 创建独立片段 · 先修](../cute/algorithm/make_fragment_like.cu) ⬜
- [057. copy · 分配片段与复制数据 · 源码接口](../cute/algorithm/copy.cu) ⬜
- [058. make_tensor_like · 为带空位的视图创建紧凑副本 · 源码接口](../cute/algorithm/make_tensor_like.cu) ⬜
- [059. gemm · 沿共同轴累加 · 源码接口](../cute/algorithm/gemm.cu) ⬜
- [060. UniversalCopy · 指定一次赋值的访问类型 · 先修](../cute/atom/universal_copy.cu) ⬜
- [061. Copy_Traits · 复制操作的 traits 类型 · 先修](../cute/atom/copy_traits.cpp) ⬜
- [062. Copy_Atom · 将复制操作与元素类型绑定 · 源码接口](../cute/atom/copy_atom.cu) ⬜
- [063. Copy_Atom::NumValSrc · 源操作数中包含的逻辑元素数 · 先修](../cute/atom/copy_atom_num_val_src.cpp) ⬜
- [064. Copy_Atom::NumValDst · 目标操作数中包含的逻辑元素数 · 先修](../cute/atom/copy_atom_num_val_dst.cpp) ⬜
- [065. make_tiled_copy · 把线程布局和值布局组合为复制计划 · 先修](../cute/atom/make_tiled_copy.cu) ⬜
- [066. get_slice · 选取编号对应的线程对象 · 源码接口](../cute/atom/get_slice.cu) ⬜
- [067. get_thread_slice · 按编号取得复制对象 · 先修](../cute/atom/get_thread_slice.cu) ⬜
- [068. partition_S · 线程从哪里读 · 源码接口](../cute/atom/partition_s.cu) ⬜
- [069. partition_D · 线程向哪里写 · 源码接口](../cute/atom/partition_d.cu) ⬜
- [070. SM80_16x8x16_F16F16F16F16_TN · warp 级 mma.sync指令家族 · 先修](../cute/atom/sm80_mma.cpp) ⬜
- [071. ARegisters · 每个线程的 A 寄存器 · 先修](../cute/atom/a_registers.cpp) ⬜
- [072. BRegisters · 每个线程的 B 寄存器 · 先修](../cute/atom/b_registers.cpp) ⬜
- [073. CRegisters · 每个线程的 C 寄存器 · 先修](../cute/atom/c_registers.cpp) ⬜
- [074. DRegisters · 每个线程的 D 寄存器 · 先修](../cute/atom/d_registers.cpp) ⬜
- [075. MMA_Traits · 乘加操作的 traits 类型 · 先修](../cute/atom/mma_traits.cpp) ⬜
- [076. MMA_Traits::Shape_MNK · 读取乘加的 M、N、K · 先修](../cute/atom/mma_traits_shape_mnk.cpp) ⬜
- [077. MMA_Atom · 把乘加操作封装为原子 · 先修](../cute/atom/mma_atom.cpp) ⬜
- [078. make_tiled_mma · 从单个原子构造乘加计划 · 源码接口](../cute/atom/make_tiled_mma.cu) ⬜
- [079. TiledMMA · 从返回值推导乘加计划类型 · 源码接口](../cute/atom/tiled_mma.cpp) ⬜
- [080. tile_size · 读取三个轴的覆盖范围 · 先修](../cute/atom/tile_size.cu) ⬜
- [081. print · 查看乘加布局 · 源码接口](../cute/atom/print.cpp) ⬜
- [082. partition_A · 定位线程的左输入 · 先修](../cute/atom/partition_a.cu) ⬜
- [083. partition_B · 定位线程的右输入 · 先修](../cute/atom/partition_b.cu) ⬜
- [084. partition_C · 线程持有的输出视图 · 先修](../cute/atom/partition_c.cu) ⬜
- [085. partition_fragment_C · 私有输出片段 · 源码接口](../cute/atom/partition_fragment_c.cu) ⬜
- [086. partition_fragment_A · 左输入的私有片段 · 源码接口](../cute/atom/partition_fragment_a.cu) ⬜
- [087. partition_fragment_B · 右输入的私有片段 · 源码接口](../cute/atom/partition_fragment_b.cu) ⬜
- [088. SM75_U32x4_LDSM_N · warp 从共享内存加载四块矩阵 · 源码接口](../cute/atom/ldsm.cu) ⬜
- [089. make_tiled_copy_A · 由乘加分工推导左输入加载计划 · 源码接口](../cute/atom/make_tiled_copy_a.cu) ⬜
- [090. make_tiled_copy_B · 从 B 反推加载分工 · 先修](../cute/atom/make_tiled_copy_b.cu) ⬜
- [091. make_tiled_copy_C · 从输出反推写回分工 · 源码接口](../cute/atom/make_tiled_copy_c.cu) ⬜
- [092. retile_D · 重排片段视图 · 源码接口](../cute/atom/retile_d.cu) ⬜
- [093. retile_S · 用复制源的索引查看寄存器 · 源码接口](../cute/atom/retile_s.cu) ⬜
- [094. 组合 · 区分乘加的输入片段和输出片段 · 代表实验](../cute/atom/mma_accumulate.cu) ⬜
- [095. SM80_16x8x16_F16F16F16F16_TN · warp 级 mma.sync设备验证 · 代表实验](../cute/atom/sm80_mma_f16_f32.cu) ⬜
- [096. partition_shape_A · 预先计算 A 的线程分片形状 · 源码接口](../cute/atom/partition_shape_a.cu) ⬜
- [097. TiledCopy · 把复制计划表示为具名类型 · 源码接口](../cute/atom/tiled_copy_type.cu) ⬜
- [098. ThrCopy · 显式表达复制计划中某个线程的视图 · 源码接口](../cute/atom/thr_copy.cu) ⬜
- [099. cute::ThrMMA · 用具名类型表示 MMA 的线程切片 · 源码接口](../cute/atom/thr_mma.cu) ⬜
- [100. MMA_Traits::ValTypeA · 读取操作 A 的逻辑元素类型 · 先修](../cute/atom/mma_traits_val_type_a.cpp) ⬜
- [101. MMA_Traits::ValTypeB · 读取操作 B 的逻辑元素类型 · 先修](../cute/atom/mma_traits_val_type_b.cpp) ⬜

## 屏障、TMA、流水线与 cluster（0/64）

- [102. Layout_K_SW128_Atom · 128 字节重排的连续方向 · 源码接口](../cute/arch/layout_k_sw128.cu) ⬜
- [103. Layout_MN_SW128_Atom · 128 字节重排的连续方向 · 源码接口](../cute/arch/layout_mn_sw128.cu) ⬜
- [104. tile_to_shape · 扩展布局到指定形状 · 源码接口](../cute/arch/tile_to_shape.cu) ⬜
- [105. SRegisters · 一次复制的源操作数 · 先修](../cute/arch/s_registers.cu) ⬜
- [106. cp_async_fence · 提交当前组 · 先修](../cute/arch/cp_async_fence.cu) ⬜
- [107. cp_async_wait · 指定允许剩余的组数 · 先修](../cute/arch/cp_async_wait.cu) ⬜
- [108. SM80_CP_ASYNC_CACHEALWAYS · 异步复制的访问宽度 · 先修](../cute/arch/cp_async_load.cu) ⬜
- [109. fence_barrier_init · 发布屏障初始化 · 源码接口](../cute/arch/fence_barrier_init.cu) ⬜
- [110. ClusterBarrier · 共享内存中的屏障对象 · 先修](../cute/arch/cluster_barrier_type.cu) ⬜
- [111. ClusterBarrier::init · 初始化到达计数 · 源码接口](../cute/arch/cluster_barrier_init.cu) ⬜
- [112. ClusterBarrier::arrive · 登记一次到达 · 源码接口](../cute/arch/cluster_barrier_arrive.cu) ⬜
- [113. ClusterBarrier::wait · 等待指定相位结束 · 源码接口](../cute/arch/cluster_barrier_wait.cu) ⬜
- [114. ClusterTransactionBarrier · 到达计数和事务字节数 · 源码接口](../cute/arch/transaction_barrier.cu) ⬜
- [115. ClusterTransactionBarrier::arrive_and_expect_tx · 到达并登记事务字节数 · 源码接口](../cute/arch/arrive_and_expect_tx.cu) ⬜
- [116. fence_view_async_shared · 共享内存的异步可见性 · 源码接口](../cute/arch/fence_view_async_shared.cu) ⬜
- [117. SM90_TMA_LOAD · TMA 读入 · 源码接口](../cute/arch/sm90_tma_load.cu) ⬜
- [118. SM90_TMA_STORE · TMA 写出 · 源码接口](../cute/arch/sm90_tma_store.cu) ⬜
- [119. make_tma_copy · 用两种布局构造传输计划 · 源码接口](../cute/arch/make_tma_copy.cu) ⬜
- [120. get_tma_tensor · 按全局形状生成坐标视图 · 源码接口](../cute/arch/get_tma_tensor.cu) ⬜
- [121. tma_store_arrive · 提交异步写出组 · 源码接口](../cute/arch/tma_store_arrive.cu) ⬜
- [122. tma_store_wait · 等待写出组读取完毕 · 源码接口](../cute/arch/tma_store_wait.cu) ⬜
- [123. with · 绑定加载完成屏障 · 源码接口](../cute/arch/with.cu) ⬜
- [124. 组合 · 一个 warp 协同完成 TMA 往返复制 · 代表实验](../cute/arch/tma_roundtrip.cu) ⬜
- [125. ScaleOut · 是否使用旧的累加值 · 源码接口](../cute/arch/scale_out.cpp) ⬜
- [126. MMA_64x8x32_F32E4M3E4M3_SS_TN · WGMMA 共享内存 A、B指令家族 · 源码接口](../cute/arch/gmma_n8.cpp) ⬜
- [127. float_e4m3_t · FP8 元素宽度 · 源码接口](../cute/arch/float_e4m3.cu) ⬜
- [128. LayoutType · 共享内存布局的编码 · 先修](../cute/arch/layout_type.cpp) ⬜
- [129. GmmaDescriptor · 字节偏移的编码单位 · 先修](../cute/arch/gmma_descriptor.cu) ⬜
- [130. Layout_K_INTER_Atom · K 连续的 16 字节基本布局 · 先修](../cute/arch/layout_k_inter_atom.cu) ⬜
- [131. Layout_K_SW32_Atom · K 连续的 32 字节基本布局 · 先修](../cute/arch/layout_k_sw32_atom.cu) ⬜
- [132. Layout_MN_INTER_Atom · MN 连续的 16 字节基本布局 · 先修](../cute/arch/layout_mn_inter_atom.cu) ⬜
- [133. cast_smem_ptr_to_uint · 取得共享内存地址空间中的字节地址 · 源码接口](../cute/arch/cast_smem_ptr_to_uint.cu) ⬜
- [134. cpasync_barrier_arrive · 把异步复制完成接到 mbarrier · 先修](../cute/arch/cpasync_barrier_arrive.cu) ⬜
- [135. cpasync_barrier_arrive_noinc · 用已登记的到达等待异步复制 · 源码接口](../cute/arch/cpasync_barrier_arrive_noinc.cu) ⬜
- [136. GmmaDescriptor::reg32_ · 访问 GMMA 描述符的低高 32 位 · 先修](../cute/arch/gmma_descriptor_reg32.cu) ⬜
- [137. cute::SM90::GMMA::DescriptorIterator · 移动 Hopper GMMA 共享操作数描述符 · 源码接口](../cute/arch/descriptor_iterator.cu) ⬜
- [138. ClusterTransactionBarrier::ValueType · 读取共享内存屏障的存储类型 · 源码接口](../cute/arch/transaction_barrier_value_type.cpp) ⬜
- [139. make_tma_atom · 以单个块构造传输原子 · 先修](../cute/tma/make_tma_atom.cu) ⬜
- [140. get_tma_descriptor · 取出描述符地址 · 源码接口](../cute/tma/get_tma_descriptor.cu) ⬜
- [141. prefetch_tma_descriptor · 预取描述符 · 源码接口](../cute/tma/prefetch_tma_descriptor.cu) ⬜
- [142. tma_partition · 配对全局坐标和共享内存 · 先修](../cute/tma/tma_partition.cu) ⬜
- [143. TmaDescriptor · 描述一个全局张量映射 · 源码接口](../cute/tma/tma_descriptor.cu) ⬜
- [144. CacheHintSm90 · 编码 Hopper 的 TMA 缓存提示 · 源码接口](../cute/tma/cache_hint_sm90.cpp) ⬜
- [145. tma_store_fence · 向 TMA 发布共享内存写入 · 先修](../cute/tma/tma_store_fence.cu) ⬜
- [146. SM90_TMA_LOAD_2D · 从 2 维描述符读取一块 · 先修](../cute/tma/load_2d.cu) ⬜
- [147. SM90_TMA_STORE_2D · 向 2 维全局张量写回 · 先修](../cute/tma/store_2d.cu) ⬜
- [148. SM90_TMA_LOAD_3D · 从 3 维描述符读取一块 · 先修](../cute/tma/load_3d.cu) ⬜
- [149. SM90_TMA_STORE_3D · 向 3 维全局张量写回 · 源码接口](../cute/tma/store_3d.cu) ⬜
- [150. SM90_BULK_COPY_S2G · 把共享内存的一段连续字节写回全局内存 · 源码接口](../cute/tma/bulk_copy_s2g.cu) ⬜
- [151. cute::prefetch · 用复制原子预取 TMA 源数据 · 源码接口](../cute/tma/prefetch.cu) ⬜
- [152. SM90_TMA_LOAD_4D · 加载 4 维张量的一块 · 先修](../cute/tma/load_4d.cu) ⬜
- [153. SM90_TMA_LOAD_5D · 加载 5 维张量的一块 · 先修](../cute/tma/load_5d.cu) ⬜
- [154. SM90_TMA_STORE_5D · 向五维全局张量写回 · 源码接口](../cute/tma/store_5d.cu) ⬜
- [155. NumThreadsPerWarp · 一个 warp 的线程数 · 先修](../cutlass/pipeline/warp_size.cpp) ⬜
- [156. NumThreadsPerWarpGroup · 一个 warpgroup 的线程数 · 先修](../cutlass/pipeline/warpgroup_size.cpp) ⬜
- [157. canonical_warp_idx_sync · 获得块内一致的 warp 编号 · 源码接口](../cutlass/pipeline/warp_idx.cu) ⬜
- [158. canonical_warp_group_idx · 获得块内 warpgroup 编号 · 源码接口](../cutlass/pipeline/group_idx.cu) ⬜
- [159. elect_one_sync · 从一个 warp 选出发起者 · 源码接口](../cutlass/pipeline/elect.cu) ⬜
- [160. NamedBarrier · 按编号同步指定数量的线程 · 源码接口](../cutlass/pipeline/named_barrier.cu) ⬜
- [161. NamedBarrier::arrive · 让生产 warp 到达后继续 · 源码接口](../cutlass/pipeline/named_barrier_arrive.cu) ⬜
- [162. NamedBarrier::arrive_and_wait · 在同一命名屏障到达并等待其他 warp · 源码接口](../cutlass/pipeline/named_barrier_arrive_and_wait.cu) ⬜
- [163. Status · 区分成功和失败 · 源码接口](../cutlass/gemm/status.cpp) ⬜
- [164. ClusterLaunchParams · 描述线程块怎样组成集群 · 源码接口](../cute/cluster/cluster_launch_params.cu) ⬜
- [165. launch_kernel_on_cluster · 按集群配置提交 kernel · 源码接口](../cute/cluster/cluster_launch.cu) ⬜

## WGMMA、设备调度与尾处理（0/22）

- [166. GMMA::Major · 选择输入连续方向 · 源码接口](../cute/gmma/major.cpp) ⬜
- [167. ss_op_selector · 根据静态块形状选择指令 · 源码接口](../cute/gmma/ss_op_selector.cpp) ⬜
- [168. SM90_U32x4_STSM_N · 非转置写入共享内存 · 源码接口](../cute/gmma/stsm.cu) ⬜
- [169. make_fragment_A · 从已分片的 A 构造操作数 · 先修](../cute/gmma/make_fragment_a.cu) ⬜
- [170. make_fragment_B · 从已分片的 B 构造操作数 · 先修](../cute/gmma/make_fragment_b.cu) ⬜
- [171. warpgroup_arrive · 为异步矩阵乘建立寄存器顺序 · 源码接口](../cute/gmma/warpgroup_arrive.cu) ⬜
- [172. warpgroup_commit_batch · 提交当前异步乘加组 · 源码接口](../cute/gmma/warpgroup_commit_batch.cu) ⬜
- [173. warpgroup_wait · 等到只剩指定数量的未完成组 · 源码接口](../cute/gmma/warpgroup_wait.cu) ⬜
- [174. 组合 · 让整个 warpgroup 检查同一个内积 · 先修](../cute/gmma/shared_operands.cu) ⬜
- [175. warpgroup_reg_dealloc · 减少每线程的寄存器预算 · 源码接口](../cute/gmma/warpgroup_reg_dealloc.cu) ⬜
- [176. warpgroup_reg_alloc · 增加每线程的寄存器预算 · 源码接口](../cute/gmma/warpgroup_reg_alloc.cu) ⬜
- [177. warpgroup_fence_operand · 约束编译器对累加值的排序 · 源码接口](../cute/gmma/warpgroup_fence_operand.cu) ⬜
- [178. fma · 直接提交 WGMMA 寄存器乘加 · 先修](../cute/gmma/fma.cu) ⬜
- [179. MMA_64x8x8_F32TF32TF32_RS_TN · WGMMA 寄存器 A、共享内存 B指令家族 · 源码接口](../cute/gmma/rs_tf32.cpp) ⬜
- [180. MMA_64x8x32_F32E4M3E4M3_SS_TN · WGMMA 共享内存 A、B设备验证 · 先修](../cute/gmma/mma_64x8x16_f32bf16bf16_ss.cu) ⬜
- [181. MMA_64x8x8_F32TF32TF32_RS_TN · WGMMA 寄存器 A、共享内存 B设备验证 · 代表实验](../cute/gmma/mma_64x8x32_f32e4m3e4m3_rs_tn.cu) ⬜
- [182. rs_op_selector · 选择寄存器 A 与共享内存 B 的 GMMA · 源码接口](../cute/gmma/rs_op_selector.cpp) ⬜
- [183. TiledMMA::FrgTypeA · 检查 A 片段的存储形式 · 先修](../cute/gmma/tiled_mma_frg_type_a.cpp) ⬜
- [184. TiledMMA::accumulate_ · 控制 WGMMA 是否保留累加片段 · 源码接口](../cute/gmma/tiled_mma_accumulate.cu) ⬜
- [185. Layout_SW128_Atom · 按主序选择 128 字节 swizzle 原子 · 源码接口](../cute/gmma/layout_sw128_atom.cpp) ⬜
- [186. Layout_INTER_Atom · 按主序选择无 swizzle 的交错原子 · 源码接口](../cute/gmma/layout_inter_atom.cpp) ⬜
- [187. iter_adaptor::get · 逐层取得被包装的指针 · 源码接口](../cute/gmma/iter_adaptor_get.cu) ⬜

## 组合实验（0/3）

- [188. 组合 · 分块计算注意力并重标定旧输出 · 代表实验](../cute/algorithm/online_attention.cu) ⬜
- [189. 组合 · 按 log-sum-exp 合并独立的 KV 分片 · 代表实验](../cute/algorithm/split_kv_combine.cu) ⬜
- [190. 组合 · 按线程配对源、片段和目标 · 代表实验](../cute/atom/tiled_copy.cu) ⬜
