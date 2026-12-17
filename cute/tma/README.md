# TMA 描述符与分片

从单个静态块开始. 描述符保存全局地址和布局, 坐标指定实际访问区域. 组合实验把同一份数据送到共享内存后逐项核对.

SM100 双 CTA 加载示例分开核对普通加载、多播掩码和坐标维度的 PTX 操作数。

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

- [ ] [TmaDescriptor · 描述一个全局张量映射](tma_descriptor.cu)
  - `TmaDescriptor` 记录全局地址、形状、步长和 TMA 传输配置, 可按值作为只读 kernel 参数.
  - 从 atom 取出描述符, 按值传给 kernel 后仍能用它预取. 普通设备指针继续指向原数据.
  - 先修 [prefetch_tma_descriptor.cu](prefetch_tma_descriptor.cu)

- [ ] [CacheHintSm90 · 编码 Hopper 的 TMA 缓存提示](cache_hint_sm90.cpp)
  - `CacheHintSm90` 为直接 TMA load 提供 L2 淘汰优先级编码.
  - 默认、优先淘汰、最后淘汰使用三个不同编码, 类型的底层宽度为 64 位.
  - 先修 [sm90_tma_load.cu](../arch/sm90_tma_load.cu)

- [ ] [tma_store_fence · 向 TMA 发布共享内存写入](tma_store_fence.cu)
  - `tma_store_fence` 从普通共享内存访问切换到异步访问前发布先前的写入.
  - 单线程填完一块共享内存后发布并发起写回. 同步后逐项核对写回的值.
  - 先修 [get_tma_descriptor.cu](get_tma_descriptor.cu), [tma_store_wait.cu](../arch/tma_store_wait.cu), [tma_store_arrive.cu](../arch/tma_store_arrive.cu), [tma_roundtrip.cu](../arch/tma_roundtrip.cu)

- [ ] [SM90_TMA_LOAD_2D · 从 2 维描述符读取一块](load_2d.cu)
  - `SM90_TMA_LOAD_2D` 用原始描述符、完成屏障、共享内存地址和各轴坐标发起拷贝.
  - 从坐标 (0, 2) 读取连续 16 个 float. 完成屏障翻转 phase 后, 逐项核对源位置和值.
  - 先修 [tma_descriptor.cu](tma_descriptor.cu), [cache_hint_sm90.cpp](cache_hint_sm90.cpp), [transaction_barrier.cu](../arch/transaction_barrier.cu)

- [ ] [SM90_TMA_STORE_2D · 向 2 维全局张量写回](store_2d.cu)
  - `SM90_TMA_STORE_2D` 把共享内存的 tile 覆盖写到描述符指定的全局 tile.
  - 仅写入从坐标 (0, 2) 开始的 16 个元素. 区域外保持初值 5, 区域内等于输入.
  - 先修 [tma_descriptor.cu](tma_descriptor.cu), [tma_store_fence.cu](tma_store_fence.cu), [tma_store_arrive.cu](../arch/tma_store_arrive.cu), [tma_store_wait.cu](../arch/tma_store_wait.cu)

- [ ] [SM90_TMA_REDUCE_ADD_2D · 向 2 维全局张量累加](reduce_add_2d.cu)
  - `SM90_TMA_REDUCE_ADD_2D` 把共享内存的 tile 逐元素加到描述符指定的全局 tile.
  - 仅写入从坐标 (0, 2) 开始的 16 个元素. 区域外保持初值 5, 区域内等于初值加输入.
  - 先修 [tma_descriptor.cu](tma_descriptor.cu), [tma_store_fence.cu](tma_store_fence.cu), [tma_store_arrive.cu](../arch/tma_store_arrive.cu), [tma_store_wait.cu](../arch/tma_store_wait.cu), [store_2d.cu](store_2d.cu)

- [ ] [SM90_TMA_LOAD_3D · 从 3 维描述符读取一块](load_3d.cu)
  - `SM90_TMA_LOAD_3D` 用原始描述符、完成屏障、共享内存地址和各轴坐标发起拷贝.
  - 从坐标 (0, 2, 1) 读取连续 16 个 float. 完成屏障翻转 phase 后, 逐项核对源位置和值.
  - 先修 [tma_descriptor.cu](tma_descriptor.cu), [cache_hint_sm90.cpp](cache_hint_sm90.cpp), [transaction_barrier.cu](../arch/transaction_barrier.cu), [load_2d.cu](load_2d.cu)

- [ ] [SM90_TMA_STORE_3D · 向 3 维全局张量写回](store_3d.cu)
  - `SM90_TMA_STORE_3D` 把共享内存的 tile 覆盖写到描述符指定的全局 tile.
  - 仅写入从坐标 (0, 2, 1) 开始的 16 个元素. 区域外保持初值 5, 区域内等于输入.
  - 先修 [tma_descriptor.cu](tma_descriptor.cu), [tma_store_fence.cu](tma_store_fence.cu), [tma_store_arrive.cu](../arch/tma_store_arrive.cu), [tma_store_wait.cu](../arch/tma_store_wait.cu), [store_2d.cu](store_2d.cu)

- [ ] [SM90_TMA_REDUCE_ADD_3D · 向 3 维全局张量累加](reduce_add_3d.cu)
  - `SM90_TMA_REDUCE_ADD_3D` 把共享内存的 tile 逐元素加到描述符指定的全局 tile.
  - 仅写入从坐标 (0, 2, 1) 开始的 16 个元素. 区域外保持初值 5, 区域内等于初值加输入.
  - 先修 [tma_descriptor.cu](tma_descriptor.cu), [tma_store_fence.cu](tma_store_fence.cu), [tma_store_arrive.cu](../arch/tma_store_arrive.cu), [tma_store_wait.cu](../arch/tma_store_wait.cu), [reduce_add_2d.cu](reduce_add_2d.cu), [store_3d.cu](store_3d.cu)

- [ ] [tma_desc_commit_group · 提交描述符相关的异步操作组](tma_desc_commit_group.cu)
  - `tma_desc_commit_group` 提交当前线程的 bulk async-group. 与 tma_store_arrive 使用相同的底层提交指令.
  - 提交一个实际写出组并用 tma_store_wait<0>() 等待. kernel 结束后核对写出的 16 个元素与区域外的哨兵值.
  - 先修 [tma_store_wait.cu](../arch/tma_store_wait.cu), [store_2d.cu](store_2d.cu)

- [ ] [tma_desc_wait_group · 等待已提交组的源读取结束](tma_desc_wait_group.cu)
  - `tma_desc_wait_group` 等待本线程此前提交组读完源数据. 对应 tma_store_wait<0> 的读取等待.
  - 提交一个实际写出组并用 tma_desc_wait_group() 等待. kernel 结束后核对写出的 16 个元素与区域外的哨兵值.
  - 先修 [tma_store_wait.cu](../arch/tma_store_wait.cu), [tma_desc_commit_group.cu](tma_desc_commit_group.cu), [store_2d.cu](store_2d.cu)

- [ ] [make_tma_copy_A_sm90 · 从 MNK 构造 A 操作数的 TMA 计划](make_tma_copy_a_sm90.cu)
  - `make_tma_copy_A_sm90` 保留 M 和 K 两轴生成 tile, 多播参与者取自集群 N 轴.
  - 对于 MNK = (8, 4, 16), 提取 8×16 的 tile. 改变集群 N 轴后, 计划参与者数量从 1 变为 2.
  - 先修 [multicast.cu](multicast.cu), [tile_size.cpp](../atom/tile_size.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp)

- [ ] [make_tma_copy_B_sm90 · 从 MNK 构造 B 操作数的 TMA 计划](make_tma_copy_b_sm90.cu)
  - `make_tma_copy_B_sm90` 保留 N 和 K 两轴生成 tile, 多播参与者取自集群 M 轴.
  - 对于 MNK = (8, 4, 16), 提取 4×16 的 tile. 改变集群 M 轴后, 计划参与者数量从 1 变为 2.
  - 先修 [multicast.cu](multicast.cu), [tile_size.cpp](../atom/tile_size.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp)

- [ ] [make_tma_copy_C_sm90 · 为 C/D 矩阵建立二维 TMA 计划](make_tma_copy_c_sm90.cu)
  - `make_tma_copy_C_sm90` 从 CTA 形状 MNK 中取 M、N 两轴构造 C/D TMA 计划.
  - 保持 M、N 相同并改变 K, 核对两个写出计划的 tile 形状与参与者数量一致.
  - 先修 [make_tma_copy_a_sm90.cu](make_tma_copy_a_sm90.cu), [make_tma_copy_b_sm90.cu](make_tma_copy_b_sm90.cu), [sm90_tma_store.cu](../arch/sm90_tma_store.cu)

- [ ] [create_tma_multicast_mask · 从 CTA 布局计算 TMA 多播位掩码](create_tma_multicast_mask.cpp)
  - `create_tma_multicast_mask` 给定 cluster 布局，在固定坐标上沿指定的轴枚举接收 CTA，把每个 rank 映射到一位.
  - 2×2 cluster 中分别枚举 M 和 N；验证两组接收节点的 rank 位掩码.
  - 先修 [make_layout.cpp](../layout/make_layout.cpp), [underscore.cpp](../tensor/underscore.cpp), [local_tile.cpp](../tensor/local_tile.cpp)

- [ ] [CacheHintSm100 · 选择 SM100 TMA 的 L2 驱逐提示](cache_hint_sm100.cpp)
  - `CacheHintSm100` 为 Blackwell TMA 操作选择常规、优先或延后驱逐的提示编码.
  - 在主机核对三个策略的 64 位值, 执行 TMA 指令由对应设备完成.
  - 先修 [cache_hint_sm90.cpp](cache_hint_sm90.cpp)

- [ ] [SM90_BULK_COPY_G2S · 按字节传输连续的全局内存区间](bulk_copy_g2s.cu)
  - `SM90_BULK_COPY_G2S` 发出全局到共享内存的 bulk copy. 调用方用事务屏障登记预期字节数.
  - 一个 warp 搬运 128 字节. 每个 lane 等待同一事务相位并检查自己的值.
  - 先修 [copy.cpp](../algorithm/copy.cpp), [transaction_barrier.cu](../arch/transaction_barrier.cu), [fence_barrier_init.cu](../arch/fence_barrier_init.cu)

- [ ] [SM90_BULK_COPY_S2G · 把共享内存的一段连续字节写回全局内存](bulk_copy_s2g.cu)
  - `SM90_BULK_COPY_S2G` 从共享地址、全局地址和大小发出 bulk copy, 由 bulk group 管理完成.
  - 每个 lane 填一个共享值. 单 lane 发布写入并提交传输组, 主机检查全部 32 个元素.
  - 先修 [copy.cpp](../algorithm/copy.cpp), [tma_store_fence.cu](tma_store_fence.cu), [tma_store_arrive.cu](../arch/tma_store_arrive.cu), [tma_store_wait.cu](../arch/tma_store_wait.cu)

- [ ] [cute::prefetch · 用复制原子预取 TMA 源数据](prefetch.cu)
  - `cute::prefetch` 按 TMA 源分片坐标发出全局数据预取提示, 无需物化共享内存目标.
  - 仅首 lane 预取有效 tile. 同步后检查源内容, 并通过生成的 PTX 查验数据预取指令.
  - CUDA 目标架构 `sm_90a`
  - 先修 [tma_partition.cu](tma_partition.cu)

- [ ] [SM100_TMA_2SM_LOAD · 普通双 CTA TMA 加载](sm100_tma_2sm_load.cu)
  - `SM100_TMA_2SM_LOAD` 普通双 CTA TMA 加载
  - 由参与的 CTA 发出张量拷贝，完成字节数计入 CTA 0 的屏障.
  - 各编译入口传入从 1 到 5 个坐标，核对同一操作类型按参数个数选出相应维度.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [make_tma_atom.cu](make_tma_atom.cu)

- [ ] [SM100_TMA_2SM_LOAD_2D · 普通双 CTA TMA 加载](sm100_tma_2sm_load_2d.cu)
  - `SM100_TMA_2SM_LOAD_2D` 普通双 CTA TMA 加载
  - 由参与的 CTA 发出张量拷贝，完成字节数计入 CTA 0 的屏障.
  - 设备入口接收 2 个 32 位张量坐标，核对生成 2D 的 cta_group::2 指令.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [make_tma_atom.cu](make_tma_atom.cu)

- [ ] [SM100_TMA_2SM_LOAD_3D · 普通双 CTA TMA 加载](sm100_tma_2sm_load_3d.cu)
  - `SM100_TMA_2SM_LOAD_3D` 普通双 CTA TMA 加载
  - 由参与的 CTA 发出张量拷贝，完成字节数计入 CTA 0 的屏障.
  - 设备入口接收 3 个 32 位张量坐标，核对生成 3D 的 cta_group::2 指令.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [make_tma_atom.cu](make_tma_atom.cu)

- [ ] [SM100_TMA_2SM_LOAD_4D · 普通双 CTA TMA 加载](sm100_tma_2sm_load_4d.cu)
  - `SM100_TMA_2SM_LOAD_4D` 普通双 CTA TMA 加载
  - 由参与的 CTA 发出张量拷贝，完成字节数计入 CTA 0 的屏障.
  - 设备入口接收 4 个 32 位张量坐标，核对生成 4D 的 cta_group::2 指令.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [make_tma_atom.cu](make_tma_atom.cu)

- [ ] [SM100_TMA_2SM_LOAD_5D · 普通双 CTA TMA 加载](sm100_tma_2sm_load_5d.cu)
  - `SM100_TMA_2SM_LOAD_5D` 普通双 CTA TMA 加载
  - 由参与的 CTA 发出张量拷贝，完成字节数计入 CTA 0 的屏障.
  - 设备入口接收 5 个 32 位张量坐标，核对生成 5D 的 cta_group::2 指令.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [make_tma_atom.cu](make_tma_atom.cu)

- [ ] [SM100_TMA_2SM_LOAD_MULTICAST · 多播双 CTA TMA 加载](sm100_tma_2sm_load_multicast.cu)
  - `SM100_TMA_2SM_LOAD_MULTICAST` 多播双 CTA TMA 加载
  - 由参与的 CTA 发出张量拷贝，完成字节数计入 CTA 0 的屏障.
  - 各编译入口传入从 1 到 5 个坐标，核对同一操作类型按参数个数选出相应维度.
  - 额外传入 16 位 CTA 多播掩码，核对 PTX 的 multicast::cluster 限定名.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [make_tma_atom.cu](make_tma_atom.cu)

- [ ] [SM90_TMA_LOAD_4D · 加载 4 维张量的一块](load_4d.cu)
  - `SM90_TMA_LOAD_4D` 加载 4 维张量的一块
  - 通过带填充的轴步长保留各轴. 从 (0, 1, 1, 1) 加载 16 个 float, 核对全局偏移 672 开始的元素.
  - CUDA 目标架构 `sm_90a`
  - 先修 [load_3d.cu](load_3d.cu)

- [ ] [SM90_TMA_LOAD_5D · 加载 5 维张量的一块](load_5d.cu)
  - `SM90_TMA_LOAD_5D` 加载 5 维张量的一块
  - 通过带填充的轴步长保留各轴. 从 (0, 1, 1, 1, 1) 加载 16 个 float, 核对全局偏移 2720 开始的元素.
  - CUDA 目标架构 `sm_90a`
  - 先修 [load_4d.cu](load_4d.cu)

- [ ] [SM90_TMA_REDUCE_ADD · 按坐标参数个数选择张量累加指令](reduce_add.cu)
  - `SM90_TMA_REDUCE_ADD` 按坐标参数个数选择张量累加指令
  - 传入三个坐标选择 3D 路径. 全局目标初值为 5, 逐项确认目标 tile 累加且邻接元素仍为 5.
  - CUDA 目标架构 `sm_90a`
  - 先修 [reduce_add_3d.cu](reduce_add_3d.cu)

- [ ] [SM90_BULK_COPY_AUTO · 根据张量地址空间选择 bulk copy 方向](bulk_copy_auto.cu)
  - `SM90_BULK_COPY_AUTO` 根据张量地址空间选择 bulk copy 方向
  - 同一操作类型根据源和目的张量的地址空间切换方向, 以共同的连续布局选择传输宽度. 加载绑定事务屏障, 写回提交并等待 bulk group.
  - CUDA 目标架构 `sm_90a`
  - 先修 [bulk_copy_g2s.cu](bulk_copy_g2s.cu), [bulk_copy_s2g.cu](bulk_copy_s2g.cu), [with.cu](../arch/with.cu), [copy_traits.cpp](../atom/copy_traits.cpp), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp)

- [ ] [tma_descriptor_fence_acquire · 取得全局描述符的可见性](descriptor_acquire.cu)
  - `tma_descriptor_fence_acquire` 取得全局描述符的可见性
  - 从全局内存的描述符地址执行 128 字节 acquire. 随后读取坐标 (0, 1), 验证两个轴及 tile 数据.
  - CUDA 目标架构 `sm_90a`
  - 先修 [load_2d.cu](load_2d.cu)

- [ ] [tma_descriptor_cp_fence_release · 复制并发布共享内存中的描述符](descriptor_publish.cu)
  - `tma_descriptor_cp_fence_release` 复制并发布共享内存中的描述符
  - 一个 warp 从共享内存向全局复制并发布 128 字节描述符, 发出加载的 lane 先 acquire, 再检查 tile.
  - CUDA 目标架构 `sm_90a`
  - 先修 [load_2d.cu](load_2d.cu), [descriptor_acquire.cu](descriptor_acquire.cu)

- [ ] [tma_descriptor_replace_addr_in_shared_mem · 替换共享描述符的全局基址](descriptor_replace_address.cu)
  - `tma_descriptor_replace_addr_in_shared_mem` 替换共享描述符的全局基址
  - 将基址改为同一分配的后半部分. 发布和 acquire 后, 坐标 (0, 1) 读取新基址的第二行.
  - CUDA 目标架构 `sm_90a`
  - 先修 [load_2d.cu](load_2d.cu), [descriptor_publish.cu](descriptor_publish.cu)

- [ ] [tma_descriptor_replace_dims_strides_in_shared_mem · 替换共享描述符的形状和字节步长](descriptor_replace_shape_stride.cu)
  - `tma_descriptor_replace_dims_strides_in_shared_mem` 替换共享描述符的形状和字节步长
  - 将行数从 4 改为 2, 行步长从 64 字节改为 128 字节. 保持坐标 (0, 1) 不变, 校验它现从元素 32 开始.
  - CUDA 目标架构 `sm_90a`
  - 先修 [load_2d.cu](load_2d.cu), [descriptor_publish.cu](descriptor_publish.cu), [array.cpp](../../cutlass/numeric/array.cpp), [array.cpp](../layout/array.cpp)

- [ ] [SM90_TMA_LOAD_IM2COL · 以 im2col 坐标读取通道块](load_im2col.cu)
  - `SM90_TMA_LOAD_IM2COL` 以 im2col 坐标读取通道块
  - 用 im2col 描述符对 (通道 0, 宽度 1, 批次 1) 读取 16 个连续通道, 校验全局偏移 80 对应的 tile.卷积窗口的宽度偏移单独传入, 本例取零.
  - CUDA 目标架构 `sm_90a`
  - 先修 [load_3d.cu](load_3d.cu)

- [ ] [SM90_TMA_STORE_IM2COL · 以 im2col 坐标写回通道块](store_im2col.cu)
  - `SM90_TMA_STORE_IM2COL` 以 im2col 坐标写回通道块
  - 用 im2col 描述符对 (通道 0, 宽度 1, 批次 1) 写回 16 个连续通道, 校验全局偏移 80 对应的 tile.
  - CUDA 目标架构 `sm_90a`
  - 先修 [store_3d.cu](store_3d.cu)

- [ ] [make_tma_atom_A_sm100 · 按 Blackwell MMA 的 A 分片构造 TMA atom](make_tma_atom_a_sm100.cu)
  - `make_tma_atom_A_sm100` 按 Blackwell MMA 的 A 分片构造 TMA atom
  - 一个不对称的 (128, 256, 64) tile 将 A 的全局坐标映射为 (128, 64). 在主机检查双 CTA 加载描述符和坐标视图.
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm100_mma_f16bf16_2x1sm_ss.cu](../arch/sm100_mma_f16bf16_2x1sm_ss.cu), [umma_major.cpp](../arch/umma_major.cpp), [layout_k_sw128.cpp](../arch/layout_k_sw128.cpp), [tile_to_mma_shape.cpp](../arch/tile_to_mma_shape.cpp), [partition_shape_a.cpp](../atom/partition_shape_a.cpp), [make_tiled_mma.cpp](../atom/make_tiled_mma.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp), [sm100_tma_2sm_load.cu](sm100_tma_2sm_load.cu), [get_tma_descriptor.cu](get_tma_descriptor.cu), [get_tma_tensor.cu](../arch/get_tma_tensor.cu), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [make_tma_atom_B_sm100 · 按 Blackwell MMA 的 B 分片构造 TMA atom](make_tma_atom_b_sm100.cu)
  - `make_tma_atom_B_sm100` 按 Blackwell MMA 的 B 分片构造 TMA atom
  - 一个不对称的 (128, 256, 64) tile 将 B 的全局坐标映射为 (256, 64). 在主机检查双 CTA 加载描述符和坐标视图.
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm100_mma_f16bf16_2x1sm_ss.cu](../arch/sm100_mma_f16bf16_2x1sm_ss.cu), [umma_major.cpp](../arch/umma_major.cpp), [layout_k_sw128.cpp](../arch/layout_k_sw128.cpp), [tile_to_mma_shape.cpp](../arch/tile_to_mma_shape.cpp), [partition_shape_b.cpp](../atom/partition_shape_b.cpp), [make_tiled_mma.cpp](../atom/make_tiled_mma.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp), [sm100_tma_2sm_load.cu](sm100_tma_2sm_load.cu), [get_tma_descriptor.cu](get_tma_descriptor.cu), [get_tma_tensor.cu](../arch/get_tma_tensor.cu), [half_t.cpp](../../cutlass/numeric/half_t.cpp)
