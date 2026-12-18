# 内存指令与描述符

先看操作的类型和参数, 再通过组合实验验证实际传输. 自写设备示例每个线程块使用一个 warp.

Blackwell TMEM 的 ld/st/cp 与 UMMA 示例用设备入口验证参数和 PTX. SM100, SM103 和 SM120 各自使用元数据中标注的 CUDA 架构.

- [ ] [Layout_K_SW128_Atom - 128 字节重排的连续方向](layout_k_sw128.cu)
  - `Layout_K_SW128_Atom` 构造 K 方向连续的共享内存布局原子
  - 以 float 为单位时, 连续轴有 32 个元素. K 对应第 1 轴.
  - 实际 warp 按布局映射写入共享内存并读回每个逻辑位置, 验证重排未产生地址冲突.
  - 先修 [swizzle.cu](../layout/swizzle.cu), [size.cu](../layout/size.cu), [cosize.cu](../layout/cosize.cu)

- [ ] [Layout_MN_SW128_Atom - 128 字节重排的连续方向](layout_mn_sw128.cu)
  - `Layout_MN_SW128_Atom` 构造 MN 方向连续的共享内存布局原子
  - 以 float 为单位时, 连续轴有 32 个元素. MN 对应第 0 轴.
  - 实际 warp 按布局映射写入共享内存并读回每个逻辑位置, 验证重排未产生地址冲突.
  - 先修 [swizzle.cu](../layout/swizzle.cu), [size.cu](../layout/size.cu), [cosize.cu](../layout/cosize.cu)

- [ ] [tile_to_shape - 扩展布局到指定形状](tile_to_shape.cu)
  - `tile_to_shape` 将小布局按目标形状重复铺开, 可以保留独立的缓冲槽轴
  - tile_to_shape 扩展 GMMA 的 K 连续布局, 第三维是 stage
  - cosize 预留全部槽位, 单次事务只统计当前槽 A 和 B
  - 扩展带 Swizzle 的布局时, 先扩展内层布局, 再对完整偏移做重排. 8x32 的第二个块从偏移 256 开始, 其首个逻辑元素映到 288.
  - 先修 [layout_k_sw128.cu](layout_k_sw128.cu), [half_t.cu](../../cutlass/numeric/half_t.cu), [underscore.cu](../tensor/underscore.cu), [cosize.cu](../layout/cosize.cu)

- [ ] [SRegisters - 一次复制的源操作数](s_registers.cu)
  - `SRegisters` 复制操作声明的源寄存器数组类型.
  - 以 int4 为访问类型时源操作数为 16 字节.
  - 先修 [universal_copy.cu](../atom/universal_copy.cu)

- [ ] [cp_async_fence - 提交当前组](cp_async_fence.cu)
  - `cp_async_fence` 提交本线程之前尚未分组的复制
  - 没有待提交的复制时形成空组. 这里每个线程独立提交一个空组, 不读共享内存.
  - 先修 无

- [ ] [cp_async_wait - 指定允许剩余的组数](cp_async_wait.cu)
  - `cp_async_wait` 等到本线程最多剩指定数量的最近提交组未完成
  - 先提交一个空组. wait<1> 允许剩一组, wait<0> 要求全部完成. 实际数据检查见组合实验.
  - 先修 [cp_async_fence.cu](cp_async_fence.cu)

- [ ] [SM80_CP_ASYNC_CACHEALWAYS - 异步复制的访问宽度](cp_async_load.cu)
  - `SM80_CP_ASYNC_CACHEALWAYS` 发起全局到共享内存的异步复制
  - 每个 lane 通过 cachealways 异步复制一个 int4, 提交并等待后逐分量验证结果.
  - 先修 [d_registers.cpp](../atom/d_registers.cpp), [s_registers.cu](s_registers.cu), [cp_async_wait.cu](cp_async_wait.cu)

- [ ] [SM80_CP_ASYNC_CACHEGLOBAL - 一次异步复制 16 字节](cp_async_cacheglobal.cu)
  - `SM80_CP_ASYNC_CACHEGLOBAL` 以 .cg 缓存策略从全局内存异步搬到共享内存. 该操作要求单次访问为 16 字节.
  - 每个线程复制一个 int4, 提交并等待自己的组后读回. 验证四个分量, 不测缓存命中率.
  - 先修 [cp_async_wait.cu](cp_async_wait.cu), [copy.cu](../algorithm/copy.cu)

- [ ] [组合 - 跨线程读取两组异步复制的结果](cp_async.cu)
  - 每个线程各提交两组. 等第一组后同步读取相邻线程的数据, 再排空第二组并逐项核对.
  - 先修 [cp_async_wait.cu](cp_async_wait.cu), [copy.cu](../algorithm/copy.cu), [cp_async_load.cu](cp_async_load.cu)

- [ ] [fence_barrier_init - 发布屏障初始化](fence_barrier_init.cu)
  - `fence_barrier_init` 让屏障初始化对异步操作可见
  - 检查一个 warp 可发出初始化栅栏. 该操作本身不登记事务字节数.
  - 先修 无

- [ ] [ClusterBarrier - 共享内存中的屏障对象](cluster_barrier_type.cu)
  - `ClusterBarrier` Hopper mbarrier 的 CUTLASS 封装. 屏障存储须位于共享内存, 通过初始化方法设置.
  - 完整对象不能直接默认构造, 底层占一个 uint64_t.
  - 先修 无

- [ ] [ClusterBarrier::init - 初始化到达计数](cluster_barrier_init.cu)
  - `ClusterBarrier::init` 在共享内存初始化屏障, 并指定每轮预期的到达次数.
  - 线程 0 初始化一个期待 32 次到达的屏障, 发布初始化供其他线程使用.
  - 先修 [cluster_barrier_type.cu](cluster_barrier_type.cu), [fence_barrier_init.cu](fence_barrier_init.cu)

- [ ] [ClusterBarrier::arrive - 登记一次到达](cluster_barrier_arrive.cu)
  - `ClusterBarrier::arrive` 对当前相位登记一次到达. 达到初始化计数后, 相位推进.
  - 32 个线程分别登记一次到达, 满足初始化的到达数.
  - 先修 [cluster_barrier_init.cu](cluster_barrier_init.cu)

- [ ] [ClusterBarrier::wait - 等待指定相位结束](cluster_barrier_wait.cu)
  - `ClusterBarrier::wait` 等待当前指定的相位完成.
  - 每一轮各线程先写入并到达, 等待后核对邻居的值, 两轮使用相反相位.
  - 先修 [cluster_barrier_arrive.cu](cluster_barrier_arrive.cu)

- [ ] [ClusterTransactionBarrier - 到达计数和事务字节数](transaction_barrier.cu)
  - `ClusterTransactionBarrier` 继承普通屏障的到达计数与相位, 额外跟踪异步事务的字节数.
  - 事务屏障继承 ClusterBarrier 的初始化, 到达与等待接口, 占用同样的共享存储. 使用继承接口完成一轮普通到达.
  - 先修 [cluster_barrier_wait.cu](cluster_barrier_wait.cu)

- [ ] [ClusterTransactionBarrier::arrive_and_expect_tx - 到达并登记事务字节数](arrive_and_expect_tx.cu)
  - `ClusterTransactionBarrier::arrive_and_expect_tx` 登记一次到达并增加本轮等待的事务字节数.
  - 登记零字节事务后, 只有到达计数决定相位何时完成. 非零事务由后面的 complete_transaction 和 TMA 实验验证.
  - 先修 [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [fence_view_async_shared - 共享内存的异步可见性](fence_view_async_shared.cu)
  - `fence_view_async_shared` 在普通共享内存访问和异步访问之间建立可见性顺序
  - 普通写入后发出栅栏. 这里只检查指令可执行, 跨访问方式的复制另用组合实验验证.
  - 先修 无

- [ ] [SM90_TMA_LOAD - TMA 读入](sm90_tma_load.cu)
  - `SM90_TMA_LOAD` 描述从全局内存读到共享内存的操作
  - 这里仅构造操作标签, 不会产生内存传输.
  - 先修 无

- [ ] [SM90_TMA_STORE - TMA 写出](sm90_tma_store.cu)
  - `SM90_TMA_STORE` 描述从共享内存写回全局内存的操作
  - 这里仅构造操作标签, 不会产生内存传输.
  - 先修 无

- [ ] [make_tma_copy - 用两种布局构造传输计划](make_tma_copy.cu)
  - `make_tma_copy` 绑定全局张量和共享布局以构造 TMA 搬运对象
  - 末参数 1 表示单播, 读写计划各有一个逻辑参与者. 构造描述符不发起复制.
  - 先修 [sm90_tma_load.cu](sm90_tma_load.cu), [sm90_tma_store.cu](sm90_tma_store.cu), [tile_to_shape.cu](tile_to_shape.cu), [layout_mn_sw128.cu](layout_mn_sw128.cu), [make_tensor.cu](../tensor/make_tensor.cu), [make_gmem_ptr.cu](../tensor/make_gmem_ptr.cu)

- [ ] [get_tma_tensor - 按全局形状生成坐标视图](get_tma_tensor.cu)
  - `get_tma_tensor` 返回用来指定搬运位置的坐标张量
  - 把 32x8 TMA 坐标张量传到设备, 实际 lane 访问不同坐标并核对逻辑位置, 而不读取全局内存中的 float.
  - 先修 [make_tma_copy.cu](make_tma_copy.cu), [get.cu](../layout/get.cu)

- [ ] [tma_store_arrive - 提交异步写出组](tma_store_arrive.cu)
  - `tma_store_arrive` 提交本线程发起的 TMA 写出组
  - 本例提交一个空组, 不读取共享内存. 有数据的写出见组合实验.
  - 先修 [sm90_tma_store.cu](sm90_tma_store.cu)

- [ ] [tma_store_wait - 等待写出组读取完毕](tma_store_wait.cu)
  - `tma_store_wait` 等待指定数量以外的写出组完成共享内存读取
  - 参数 0 要求没有待读取的组. 这里用空组验证调用, 不以此判断全局写回对主机可见.
  - 先修 [tma_store_arrive.cu](tma_store_arrive.cu)

- [ ] [with - 绑定加载完成屏障](with.cu)
  - `with` 把加载描述符和完成屏障绑定成可执行的加载对象.
  - 在真实共享内存屏障上绑定 TMA 加载计划, 线程 0 提交一次 1024 字节加载; 整个 warp 等待相位结束并核对数据.
  - 先修 [make_tma_copy.cu](make_tma_copy.cu), [transaction_barrier.cu](transaction_barrier.cu), [get_tma_tensor.cu](get_tma_tensor.cu), [arrive_and_expect_tx.cu](arrive_and_expect_tx.cu), [make_smem_ptr.cu](../tensor/make_smem_ptr.cu), [partition_s.cu](../atom/partition_s.cu), [partition_d.cu](../atom/partition_d.cu), [copy.cu](../algorithm/copy.cu)

- [ ] [组合 - 一个 warp 协同完成 TMA 往返复制](tma_roundtrip.cu)
  - 32 个线程共享一个屏障, 只有线程 0 提交操作, 全部线程等待 1024 字节到达.
  - 主机同步后验证全部 256 个元素.
  - 先修 [get_tma_tensor.cu](get_tma_tensor.cu), [make_smem_ptr.cu](../tensor/make_smem_ptr.cu), [partition_s.cu](../atom/partition_s.cu), [partition_d.cu](../atom/partition_d.cu), [transaction_barrier.cu](transaction_barrier.cu), [fence_view_async_shared.cu](fence_view_async_shared.cu), [tma_store_wait.cu](tma_store_wait.cu), [with.cu](with.cu), [arrive_and_expect_tx.cu](arrive_and_expect_tx.cu)

- [ ] [ScaleOut - 是否使用旧的累加值](scale_out.cpp)
  - `ScaleOut` Zero 忽略原累加值, One 保留其贡献.
  - 这里检查两个控制值的编码, 不发起矩阵乘加.
  - 先修 无

- [ ] [MMA_64x8x32_F32E4M3E4M3_SS_TN - WGMMA 共享内存 A, B指令家族](gmma_n8.cpp)
  - `MMA_64x8x32_F32E4M3E4M3_SS_TN` WGMMA 共享内存 A, B, 通过类型选择 tile 形状及输入和累加格式.
  - 同一指令家族包含 71 个已归档变体, 见 demo 元数据.
  - 比较 64x8 和 64x64 的输出 tile, 分别在 128 个线程之间分摊. 检查累加器数量.
  - 指令类型的形状或数据格式变化属于同一指令家族. 后续设备实验验证代表性用法.
  - 先修 [c_registers.cpp](../atom/c_registers.cpp)

- [ ] [float_e4m3_t - FP8 元素宽度](float_e4m3.cu)
  - `float_e4m3_t` 用 4 位指数与 3 位尾数表示的八位浮点类型
  - 单个值占 1 字节, 128 个值占 128 字节.
  - 先修 无

- [ ] [LayoutType - 共享内存布局的编码](layout_type.cpp)
  - `LayoutType` 选择 GMMA 描述符采用的地址排列方式.
  - INTERLEAVE 对应 0, B128, B64, B32 分别对应 1, 2, 3.
  - 先修 无

- [ ] [GmmaDescriptor - 字节偏移的编码单位](gmma_descriptor.cu)
  - `GmmaDescriptor` 编码共享内存操作数的起点, 步长和排列方式
  - GmmaDescriptor 的起点和步长以 16 字节为单位
  - B128 布局下 8 行 FP8 数据共 1024 字节, 编码步长为 64
  - 先修 [float_e4m3.cu](float_e4m3.cu), [layout_k_sw128.cu](layout_k_sw128.cu), [layout_type.cpp](layout_type.cpp)

- [ ] [Layout_K_INTER_Atom - K 连续的 16 字节基本布局](layout_k_inter_atom.cu)
  - `Layout_K_INTER_Atom` 给出 GMMA 共享内存布局的基本单元. 第 1 轴为连续方向, 不做异或重排.
  - 将 float 换成 half, 连续轴的元素数从 4 增至 8, 总字节数不变.
  - 实际 warp 按布局映射写入共享内存并读回每个逻辑位置, 验证重排未产生地址冲突.
  - 先修 [size.cu](../layout/size.cu), [half_t.cu](../../cutlass/numeric/half_t.cu), [cosize.cu](../layout/cosize.cu)

- [ ] [Layout_K_SW32_Atom - K 连续的 32 字节基本布局](layout_k_sw32_atom.cu)
  - `Layout_K_SW32_Atom` 给出 GMMA 共享内存布局的基本单元. 第 1 轴为连续方向, 以 32 字节为重排宽度.
  - 将 float 换成 half, 连续轴的元素数从 8 增至 16, 总字节数不变.
  - 实际 warp 按布局映射写入共享内存并读回每个逻辑位置, 验证重排未产生地址冲突.
  - 先修 [size.cu](../layout/size.cu), [half_t.cu](../../cutlass/numeric/half_t.cu), [cosize.cu](../layout/cosize.cu)

- [ ] [Layout_K_SW64_Atom - K 连续的 64 字节基本布局](layout_k_sw64_atom.cu)
  - `Layout_K_SW64_Atom` 给出 GMMA 共享内存布局的基本单元. 第 1 轴为连续方向, 以 64 字节为重排宽度.
  - 将 float 换成 half, 连续轴的元素数从 16 增至 32, 总字节数不变.
  - 实际 warp 按布局映射写入共享内存并读回每个逻辑位置, 验证重排未产生地址冲突.
  - 先修 [size.cu](../layout/size.cu), [half_t.cu](../../cutlass/numeric/half_t.cu), [cosize.cu](../layout/cosize.cu)

- [ ] [Layout_MN_INTER_Atom - MN 连续的 16 字节基本布局](layout_mn_inter_atom.cu)
  - `Layout_MN_INTER_Atom` 给出 GMMA 共享内存布局的基本单元. 第 0 轴为连续方向, 不做异或重排.
  - 将 float 换成 half, 连续轴的元素数从 4 增至 8, 总字节数不变.
  - 实际 warp 按布局映射写入共享内存并读回每个逻辑位置, 验证重排未产生地址冲突.
  - 先修 [size.cu](../layout/size.cu), [half_t.cu](../../cutlass/numeric/half_t.cu), [cosize.cu](../layout/cosize.cu)

- [ ] [cast_smem_ptr_to_uint - 取得共享内存地址空间中的字节地址](cast_smem_ptr_to_uint.cu)
  - `cast_smem_ptr_to_uint` 为设备指令把共享存储的通用指针转换为 32 位地址.
  - 核对相邻 uint32_t 地址相差 4 字节, 并与 CUDA 的共享地址转换结果一致.
  - 先修 [make_smem_ptr.cu](../tensor/make_smem_ptr.cu)

- [ ] [SM80_CP_ASYNC_CACHEGLOBAL_ZFILL - 在无效载入位置补零](cp_async_cacheglobal_zfill.cu)
  - `SM80_CP_ASYNC_CACHEGLOBAL_ZFILL` 用同一条 16 字节异步指令选择读取源向量或向共享内存写零.
  - 源数据始终非零, 共享目的预填哨兵. 等待异步组后, 偶数 lane 读到输入, 奇数 lane 读到四个零.
  - 先修 [cp_async.cu](cp_async.cu), [cp_async_cacheglobal.cu](cp_async_cacheglobal.cu)

- [ ] [cpasync_barrier_arrive - 把异步复制完成接到 mbarrier](cpasync_barrier_arrive.cu)
  - `cpasync_barrier_arrive` 复制发起线程向屏障加上延迟到达, 等待该线程之前发出的异步复制.
  - 用一个显式到达和每个 lane 的异步到达等待全 warp 的复制完成.
  - 先修 [cp_async_load.cu](cp_async_load.cu), [transaction_barrier.cu](transaction_barrier.cu), [arrive_and_expect_tx.cu](arrive_and_expect_tx.cu)

- [ ] [cpasync_barrier_arrive_noinc - 用已登记的到达等待异步复制](cpasync_barrier_arrive_noinc.cu)
  - `cpasync_barrier_arrive_noinc` 完成事件消耗已登记的到达计数.
  - 用 32 个已登记的到达等待整个 warp 的异步复制完成.
  - 先修 [cp_async_load.cu](cp_async_load.cu), [transaction_barrier.cu](transaction_barrier.cu), [cpasync_barrier_arrive.cu](cpasync_barrier_arrive.cu)

- [ ] [cutlass::arch::cp_async_fence - 提交本线程发出的异步复制](cutlass_cp_async_fence.cu)
  - `cutlass::arch::cp_async_fence` CUTLASS arch 接口发出 commit_group, 将此前发送的复制纳入当前组.
  - 一个 warp 每个 lane 发出一次向量复制, 等待后核对共享内存数据.
  - 先修 [cp_async_load.cu](cp_async_load.cu), [cp_async_wait.cu](cp_async_wait.cu)

- [ ] [cutlass::arch::cp_async_wait - 等待本线程的异步复制组](cutlass_cp_async_wait.cu)
  - `cutlass::arch::cp_async_wait` 零参数的模板特化等待全部复制. 正参数允许保留指定数量的最新组.
  - 一个 warp 每个 lane 发出一次向量复制, 等待后核对共享内存数据.
  - 先修 [cp_async_load.cu](cp_async_load.cu), [cutlass_cp_async_fence.cu](cutlass_cp_async_fence.cu)

- [ ] [complete_transaction - 扣减屏障等待的事务字节数](complete_transaction.cu)
  - `complete_transaction` 在模拟异步传输完成时显式扣减 ClusterTransactionBarrier 的待完成字节数; 事务结束和到达计数共同推进相位.
  - 一个 warp 协作, lane 0 先填充一个共享值, 再分两次完成 8 字节, 所有 lane 等待后检查该值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [transaction_barrier.cu](transaction_barrier.cu), [arrive_and_expect_tx.cu](arrive_and_expect_tx.cu)

- [ ] [GmmaDescriptor::reg32_ - 访问 GMMA 描述符的低高 32 位](gmma_descriptor_reg32.cu)
  - `GmmaDescriptor::reg32_` 访问 GMMA 描述符的低高 32 位
  - 把 64 位描述符拆成两个 32 位字, 修改低字中的共享地址偏移, 验证高字和布局类型保持不变.
  - 先修 [gmma_descriptor.cu](gmma_descriptor.cu)

- [ ] [cute::SM90::GMMA::DescriptorIterator - 移动 Hopper GMMA 共享操作数描述符](descriptor_iterator.cu)
  - `cute::SM90::GMMA::DescriptorIterator` 解引用得到硬件描述符. 偏移沿其低 32 位表示递增.
  - 对同一个起点描述符做两次位置计算, 核对地址单位为 16 字节且高位的步长字段保持一致.
  - 先修 [gmma_descriptor.cu](gmma_descriptor.cu), [gmma_descriptor_reg32.cu](gmma_descriptor_reg32.cu)

- [ ] [ClusterTransactionBarrier::ValueType - 读取共享内存屏障的存储类型](transaction_barrier_value_type.cpp)
  - `ClusterTransactionBarrier::ValueType` 读取共享内存屏障的存储类型
  - 事务屏障的 ValueType 为 64 位无符号整数, 可用原始共享内存保存屏障.
  - 先修 [transaction_barrier.cu](transaction_barrier.cu)
