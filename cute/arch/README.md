# 内存指令与描述符

先看操作的类型和参数, 再通过组合实验验证实际传输. 自写设备示例每个线程块使用一个 warp.

Blackwell TMEM 的 ld/st/cp 与 UMMA 示例用设备入口验证参数和 PTX。SM100、SM103 和 SM120 各自使用元数据中标注的 CUDA 架构。

- [ ] [Layout_K_SW128_Atom · 128 字节重排的连续方向](layout_k_sw128.cpp)
  - `Layout_K_SW128_Atom` 构造 K 方向连续的共享内存布局原子
  - 以 float 为单位时, 连续轴有 32 个元素. K 对应第 1 轴.
  - 先修 [swizzle.cpp](../layout/swizzle.cpp), [size.cpp](../layout/size.cpp)

- [ ] [Layout_MN_SW128_Atom · 128 字节重排的连续方向](layout_mn_sw128.cpp)
  - `Layout_MN_SW128_Atom` 构造 MN 方向连续的共享内存布局原子
  - 以 float 为单位时, 连续轴有 32 个元素. MN 对应第 0 轴.
  - 先修 [swizzle.cpp](../layout/swizzle.cpp), [size.cpp](../layout/size.cpp)

- [ ] [tile_to_shape · 扩展布局到指定形状](tile_to_shape.cpp)
  - `tile_to_shape` 将小布局按目标形状重复铺开, 可以保留独立的缓冲槽轴
  - tile_to_shape 扩展 GMMA 的 K 连续布局, 第三维是 stage
  - cosize 预留全部槽位, 单次事务只统计当前槽 A 和 B
  - 扩展带 Swizzle 的布局时, 先扩展内层布局, 再对完整偏移做重排. 8×32 的第二个块从偏移 256 开始, 其首个逻辑元素映到 288.
  - 先修 [layout_k_sw128.cpp](layout_k_sw128.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp), [underscore.cpp](../tensor/underscore.cpp), [cosize.cpp](../layout/cosize.cpp)

- [ ] [SRegisters · 一次复制的源操作数](s_registers.cu)
  - `SRegisters` 复制操作声明的源寄存器数组类型.
  - 以 int4 为访问类型时源操作数为 16 字节.
  - 先修 [universal_copy.cpp](../atom/universal_copy.cpp)

- [ ] [SM80_CP_ASYNC_CACHEALWAYS · 异步复制的访问宽度](cp_async_load.cu)
  - `SM80_CP_ASYNC_CACHEALWAYS` 发起全局到共享内存的异步复制
  - int4 作为访问类型时, 一次搬运 16 字节. 这里只核对指令类型, 提交与等待见组合实验.
  - 先修 [d_registers.cpp](../atom/d_registers.cpp), [s_registers.cu](s_registers.cu)

- [ ] [cp_async_fence · 提交当前组](cp_async_fence.cu)
  - `cp_async_fence` 提交本线程之前尚未分组的复制
  - 没有待提交的复制时形成空组. 这里每个线程独立提交一个空组, 不读共享内存.
  - 先修 [cp_async_load.cu](cp_async_load.cu)

- [ ] [cp_async_wait · 指定允许剩余的组数](cp_async_wait.cu)
  - `cp_async_wait` 等到本线程最多剩指定数量的最近提交组未完成
  - 先提交一个空组. wait<1> 允许剩一组, wait<0> 要求全部完成. 实际数据检查见组合实验.
  - 先修 [cp_async_fence.cu](cp_async_fence.cu)

- [ ] [SM80_CP_ASYNC_CACHEGLOBAL · 一次异步复制 16 字节](cp_async_cacheglobal.cu)
  - `SM80_CP_ASYNC_CACHEGLOBAL` 以 .cg 缓存策略从全局内存异步搬到共享内存. 该操作要求单次访问为 16 字节.
  - 每个线程复制一个 int4, 提交并等待自己的组后读回. 验证四个分量, 不测缓存命中率.
  - 先修 [cp_async_wait.cu](cp_async_wait.cu), [copy.cpp](../algorithm/copy.cpp)

- [ ] [组合 · 从位布局推导一次异步搬运的元素数](cacheglobal_atom.cpp)
  - 一个线程的一次 .cg 访问有 128 位. Copy_Atom 将它解释为 8 个 half, 一个 warp 共搬运 512 字节. 这里只验证类型和布局.
  - 先修 [cp_async_cacheglobal.cu](cp_async_cacheglobal.cu), [copy_atom.cpp](../atom/copy_atom.cpp), [uint128.cpp](../tensor/uint128.cpp)

- [ ] [组合 · 跨线程读取两组异步复制的结果](cp_async.cu)
  - 每个线程各提交两组. 等第一组后同步读取相邻线程的数据, 再排空第二组并逐项核对.
  - 先修 [cp_async_wait.cu](cp_async_wait.cu), [copy.cpp](../algorithm/copy.cpp)

- [ ] [fence_barrier_init · 发布屏障初始化](fence_barrier_init.cu)
  - `fence_barrier_init` 让屏障初始化对异步操作可见
  - 检查一个 warp 可发出初始化栅栏. 该操作本身不登记事务字节数.
  - 先修 无

- [ ] [ClusterTransactionBarrier · 到达计数和事务字节数](transaction_barrier.cu)
  - `ClusterTransactionBarrier` 按到达数和事务字节数跟踪完成状态
  - 只有线程 0 初始化并到达一次. 请求 0 个事务字节, 所有线程都可以等到第 0 相位结束.
  - 先修 [fence_barrier_init.cu](fence_barrier_init.cu)

- [ ] [fence_view_async_shared · 共享内存的异步可见性](fence_view_async_shared.cu)
  - `fence_view_async_shared` 在普通共享内存访问和异步访问之间建立可见性顺序
  - 普通写入后发出栅栏. 这里只检查指令可执行, 跨访问方式的复制另用组合实验验证.
  - 先修 无

- [ ] [SM90_TMA_LOAD · TMA 读入](sm90_tma_load.cu)
  - `SM90_TMA_LOAD` 描述从全局内存读到共享内存的操作
  - 这里仅构造操作标签, 不会产生内存传输.
  - 先修 无

- [ ] [SM90_TMA_STORE · TMA 写出](sm90_tma_store.cu)
  - `SM90_TMA_STORE` 描述从共享内存写回全局内存的操作
  - 这里仅构造操作标签, 不会产生内存传输.
  - 先修 无

- [ ] [make_tma_copy · 用两种布局构造传输计划](make_tma_copy.cu)
  - `make_tma_copy` 绑定全局张量和共享布局以构造 TMA 搬运对象
  - 末参数 1 表示单播, 读写计划各有一个逻辑参与者. 构造描述符不发起复制.
  - 先修 [sm90_tma_load.cu](sm90_tma_load.cu), [sm90_tma_store.cu](sm90_tma_store.cu), [tile_to_shape.cpp](tile_to_shape.cpp), [layout_mn_sw128.cpp](layout_mn_sw128.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp)

- [ ] [get_tma_tensor · 按全局形状生成坐标视图](get_tma_tensor.cu)
  - `get_tma_tensor` 返回用来指定搬运位置的坐标张量
  - 生成的坐标张量保留两个轴的长度 32 和 8, 不读取全局内存中的 float.
  - 先修 [make_tma_copy.cu](make_tma_copy.cu)

- [ ] [tma_store_arrive · 提交异步写出组](tma_store_arrive.cu)
  - `tma_store_arrive` 提交本线程发起的 TMA 写出组
  - 本例提交一个空组, 不读取共享内存. 有数据的写出见组合实验.
  - 先修 [sm90_tma_store.cu](sm90_tma_store.cu)

- [ ] [tma_store_wait · 等待写出组读取完毕](tma_store_wait.cu)
  - `tma_store_wait` 等待指定数量以外的写出组完成共享内存读取
  - 参数 0 要求没有待读取的组. 这里用空组验证调用, 不以此判断全局写回对主机可见.
  - 先修 [tma_store_arrive.cu](tma_store_arrive.cu)

- [ ] [with · 绑定加载完成屏障](with.cu)
  - `with` 把加载描述符和完成屏障绑定成可执行的加载对象.
  - 只在 decltype 中验证返回类型发生变化. 实际执行时必须使用已初始化的共享内存屏障.
  - 先修 [make_tma_copy.cu](make_tma_copy.cu), [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [组合 · 一个 warp 协同完成 TMA 往返复制](tma_roundtrip.cu)
  - 32 个线程共享一个屏障, 只有线程 0 提交操作, 全部线程等待 1024 字节到达.
  - 主机同步后验证全部 256 个元素.
  - 先修 [get_tma_tensor.cu](get_tma_tensor.cu), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [partition_s.cpp](../atom/partition_s.cpp), [partition_d.cpp](../atom/partition_d.cpp), [transaction_barrier.cu](transaction_barrier.cu), [fence_view_async_shared.cu](fence_view_async_shared.cu), [tma_store_wait.cu](tma_store_wait.cu), [with.cu](with.cu)

- [ ] [ScaleOut · 是否使用旧的累加值](scale_out.cpp)
  - `ScaleOut` Zero 忽略原累加值, One 保留其贡献.
  - 这里检查两个控制值的编码, 不发起矩阵乘加.
  - 先修 无

- [ ] [MMA_64x8x32_F32E4M3E4M3_SS_TN · WGMMA 共享内存 A、B指令家族](gmma_n8.cpp)
  - `MMA_64x8x32_F32E4M3E4M3_SS_TN` WGMMA 共享内存 A、B，通过类型选择 tile 形状及输入和累加格式。
  - 同一指令家族包含 71 个已归档变体，见 demo 元数据。
  - 比较 64×8 和 64×64 的输出 tile，分别在 128 个线程之间分摊。检查累加器数量。
  - 指令类型的形状或数据格式变化属于同一指令家族。后续设备实验验证代表性用法。
  - 先修 [c_registers.cpp](../atom/c_registers.cpp)

- [ ] [fma · 验证寄存器展开后的签名](gmma_fma.cpp)
  - `fma` 一次矩阵乘加指令的入口, 此处只在 decltype 中检查参数类型
  - MMA 的 CRegisters 是每线程的输出数组, 64*N 个元素分给 128 个线程
  - make_index_sequence 把数组下标展开成 fma 所需的独立引用
  - 先修 [c_registers.cpp](../atom/c_registers.cpp), [scale_out.cpp](scale_out.cpp), [gmma_n8.cpp](gmma_n8.cpp)

- [ ] [float_e4m3_t · FP8 元素宽度](float_e4m3.cpp)
  - `float_e4m3_t` 用 4 位指数与 3 位尾数表示的八位浮点类型
  - 单个值占 1 字节, 128 个值占 128 字节.
  - 先修 无

- [ ] [LayoutType · 共享内存布局的编码](layout_type.cpp)
  - `LayoutType` 选择 GMMA 描述符采用的地址排列方式.
  - INTERLEAVE 对应 0，B128、B64、B32 分别对应 1、2、3。
  - 先修 无

- [ ] [GmmaDescriptor · 字节偏移的编码单位](gmma_descriptor.cpp)
  - `GmmaDescriptor` 编码共享内存操作数的起点、步长和排列方式
  - GmmaDescriptor 的起点和步长以 16 字节为单位
  - B128 布局下 8 行 FP8 数据共 1024 字节, 编码步长为 64
  - 先修 [float_e4m3.cpp](float_e4m3.cpp), [layout_k_sw128.cpp](layout_k_sw128.cpp), [layout_type.cpp](layout_type.cpp)

- [ ] [Layout_K_INTER_Atom · K 连续的 16 字节基本布局](layout_k_inter_atom.cpp)
  - `Layout_K_INTER_Atom` 给出 GMMA 共享内存布局的基本单元. 第 1 轴为连续方向, 不做异或重排.
  - 将 float 换成 half, 连续轴的元素数从 4 增至 8, 总字节数不变.
  - 先修 [size.cpp](../layout/size.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [Layout_K_SW32_Atom · K 连续的 32 字节基本布局](layout_k_sw32_atom.cpp)
  - `Layout_K_SW32_Atom` 给出 GMMA 共享内存布局的基本单元. 第 1 轴为连续方向, 以 32 字节为重排宽度.
  - 将 float 换成 half, 连续轴的元素数从 8 增至 16, 总字节数不变.
  - 先修 [size.cpp](../layout/size.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [Layout_K_SW64_Atom · K 连续的 64 字节基本布局](layout_k_sw64_atom.cpp)
  - `Layout_K_SW64_Atom` 给出 GMMA 共享内存布局的基本单元. 第 1 轴为连续方向, 以 64 字节为重排宽度.
  - 将 float 换成 half, 连续轴的元素数从 16 增至 32, 总字节数不变.
  - 先修 [size.cpp](../layout/size.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [Layout_MN_INTER_Atom · MN 连续的 16 字节基本布局](layout_mn_inter_atom.cpp)
  - `Layout_MN_INTER_Atom` 给出 GMMA 共享内存布局的基本单元. 第 0 轴为连续方向, 不做异或重排.
  - 将 float 换成 half, 连续轴的元素数从 4 增至 8, 总字节数不变.
  - 先修 [size.cpp](../layout/size.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [Layout_MN_SW32_Atom · MN 连续的 32 字节基本布局](layout_mn_sw32_atom.cpp)
  - `Layout_MN_SW32_Atom` 给出 GMMA 共享内存布局的基本单元. 第 0 轴为连续方向, 以 32 字节为重排宽度.
  - 将 float 换成 half, 连续轴的元素数从 8 增至 16, 总字节数不变.
  - 先修 [size.cpp](../layout/size.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [Layout_MN_SW64_Atom · MN 连续的 64 字节基本布局](layout_mn_sw64_atom.cpp)
  - `Layout_MN_SW64_Atom` 给出 GMMA 共享内存布局的基本单元. 第 0 轴为连续方向, 以 64 字节为重排宽度.
  - 将 float 换成 half, 连续轴的元素数从 16 增至 32, 总字节数不变.
  - 先修 [size.cpp](../layout/size.cpp), [half_t.cpp](../../cutlass/numeric/half_t.cpp)

- [ ] [cast_smem_ptr_to_uint · 取得共享内存地址空间中的字节地址](cast_smem_ptr_to_uint.cu)
  - `cast_smem_ptr_to_uint` 为设备指令把共享存储的通用指针转换为 32 位地址.
  - 核对相邻 uint32_t 地址相差 4 字节, 并与 CUDA 的共享地址转换结果一致.
  - 先修 [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp)

- [ ] [SM80_CP_ASYNC_CACHEGLOBAL_ZFILL · 在无效载入位置补零](cp_async_cacheglobal_zfill.cu)
  - `SM80_CP_ASYNC_CACHEGLOBAL_ZFILL` 用同一条 16 字节异步指令选择读取源向量或向共享内存写零.
  - 源数据始终非零, 共享目的预填哨兵. 等待异步组后, 偶数 lane 读到输入, 奇数 lane 读到四个零.
  - 先修 [cp_async.cu](cp_async.cu), [cp_async_cacheglobal.cu](cp_async_cacheglobal.cu)

- [ ] [CacheOperation · 为异步复制选择缓存策略](cache_operation.cpp)
  - `CacheOperation` 以编译期策略指定复制访问全局内存时使用的缓存层级。
  - 模拟上游按访问宽度选策略的写法。用 CacheOperation::Kind 作为编译期策略参数。16 字节的向量读取选择 Global，4 字节读取选择 Always。
  - 先修 无

- [ ] [cp_async_zfill · 按谓词加载或清零一个向量](cutlass_cp_async_zfill.cu)
  - `cp_async_zfill` CUTLASS 低级接口以字节数和缓存策略为模板参数, 以谓词决定是否加载
  - 同一个 warp 验证两个路径. 当谓词为假, 原先非零的共享内存被整向量清零.
  - 先修 [cp_async_cacheglobal_zfill.cu](cp_async_cacheglobal_zfill.cu), [cache_operation.cpp](cache_operation.cpp)

- [ ] [cpasync_barrier_arrive · 把异步复制完成接到 mbarrier](cpasync_barrier_arrive.cu)
  - `cpasync_barrier_arrive` 复制发起线程向屏障加上延迟到达, 等待该线程之前发出的异步复制.
  - 用一个显式到达和每个 lane 的异步到达等待全 warp 的复制完成.
  - 先修 [cp_async_load.cu](cp_async_load.cu), [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [cpasync_barrier_arrive_noinc · 用已登记的到达等待异步复制](cpasync_barrier_arrive_noinc.cu)
  - `cpasync_barrier_arrive_noinc` 完成事件消耗已登记的到达计数.
  - 用 32 个已登记的到达等待整个 warp 的异步复制完成.
  - 先修 [cp_async_load.cu](cp_async_load.cu), [transaction_barrier.cu](transaction_barrier.cu), [cpasync_barrier_arrive.cu](cpasync_barrier_arrive.cu)

- [ ] [cutlass::arch::cp_async_fence · 提交本线程发出的异步复制](cutlass_cp_async_fence.cu)
  - `cutlass::arch::cp_async_fence` CUTLASS arch 接口发出 commit_group, 将此前发送的复制纳入当前组.
  - 一个 warp 每个 lane 发出一次向量复制, 等待后核对共享内存数据.
  - 先修 [cp_async_load.cu](cp_async_load.cu), [cp_async_wait.cu](cp_async_wait.cu)

- [ ] [cutlass::arch::cp_async_wait · 等待本线程的异步复制组](cutlass_cp_async_wait.cu)
  - `cutlass::arch::cp_async_wait` 零参数的模板特化等待全部复制. 正参数允许保留指定数量的最新组.
  - 一个 warp 每个 lane 发出一次向量复制, 等待后核对共享内存数据.
  - 先修 [cp_async_load.cu](cp_async_load.cu), [cutlass_cp_async_fence.cu](cutlass_cp_async_fence.cu)

- [ ] [cutlass::arch::cp_async · 按谓词从全局内存异步复制到共享内存](cutlass_cp_async.cu)
  - `cutlass::arch::cp_async` 用模板参数指定字节数与缓存策略。谓词为假时，目标保留原值。
  - 一个 warp 分别使用 Always 与 Global 复制 16 字节。提交并等待后，核对有效 lane 的首末分量及无效 lane 的哨兵值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [cache_operation.cpp](cache_operation.cpp), [cutlass_cp_async_wait.cu](cutlass_cp_async_wait.cu)

- [ ] [complete_transaction · 扣减屏障等待的事务字节数](complete_transaction.cu)
  - `complete_transaction` 在模拟异步传输完成时显式扣减 ClusterTransactionBarrier 的待完成字节数；事务结束和到达计数共同推进相位。
  - 一个 warp 协作，lane 0 先填充一个共享值，再分两次完成 8 字节，所有 lane 等待后检查该值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [initialize_barrier · 初始化原始共享内存屏障](initialize_barrier.cu)
  - `initialize_barrier` 以指定到达数初始化一个 64 位共享内存屏障
  - 到达数设为 32，每个 lane 上报一次，连续两个相位都完成并读回邻居写入的值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fence_barrier_init.cu](fence_barrier_init.cu), [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [arrive_barrier · 报告一次线程到达](arrive_barrier.cu)
  - `arrive_barrier` 将当前相位的待到达计数减一
  - 每个 lane 用原始屏障接口各到达一次，连续完成两个相位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fence_barrier_init.cu](fence_barrier_init.cu), [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [wait_barrier · 等待指定奇偶相位完成](wait_barrier.cu)
  - `wait_barrier` 阻塞到共享内存屏障的指定奇偶相位完成
  - 分别等待 0 和 1 两个相位，每个 lane 断言邻居已经写入该相位的数据。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fence_barrier_init.cu](fence_barrier_init.cu), [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [set_barrier_transaction_bytes · 增加待完成字节数并报告到达](set_barrier_transaction_bytes.cu)
  - `set_barrier_transaction_bytes` 以字节数登记异步事务，同时报告一次到达
  - 每个相位登记并完成 4 字节，等待结束后由整个 warp 核对共享数据。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fence_barrier_init.cu](fence_barrier_init.cu), [transaction_barrier.cu](transaction_barrier.cu), [complete_transaction.cu](complete_transaction.cu)

- [ ] [cute::SM90::GMMA::DescriptorIterator · 移动 Hopper GMMA 共享操作数描述符](descriptor_iterator.cpp)
  - `cute::SM90::GMMA::DescriptorIterator` 解引用得到硬件描述符。偏移沿其低 32 位表示递增。
  - 对同一个起点描述符做两次位置计算，核对地址单位为 16 字节且高位的步长字段保持一致。
  - 先修 [gmma_descriptor.cpp](gmma_descriptor.cpp)

- [ ] [SM75_U32x1_LDSM_N · 按行映射加载 1 个共享内存矩阵](sm75_u32x1_ldsm_n.cu)
  - `SM75_U32x1_LDSM_N` 按行映射加载 1 个共享内存矩阵
  - 一个 warp 读 1 个 8×8 矩阵. 各 lane 校验每个 32 位寄存器的低、高 16 位, 对应源矩阵同行的两个元素.
  - CUDA 目标架构 `sm_90a`
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [copy.cpp](../algorithm/copy.cpp)

- [ ] [SM75_U16x2_LDSM_T · 按转置映射加载 1 个共享内存矩阵](sm75_u16x2_ldsm_t.cu)
  - `SM75_U16x2_LDSM_T` 按转置映射加载 1 个共享内存矩阵
  - 一个 warp 读 1 个 8×8 矩阵. 各 lane 校验每个 32 位寄存器的低、高 16 位, 对应源矩阵同列的两个元素.
  - CUDA 目标架构 `sm_90a`
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [copy.cpp](../algorithm/copy.cpp)

- [ ] [SM75_U32x2_LDSM_N · 按行映射加载 2 个共享内存矩阵](sm75_u32x2_ldsm_n.cu)
  - `SM75_U32x2_LDSM_N` 按行映射加载 2 个共享内存矩阵
  - 一个 warp 读 2 个 8×8 矩阵. 各 lane 校验每个 32 位寄存器的低、高 16 位, 对应源矩阵同行的两个元素.
  - CUDA 目标架构 `sm_90a`
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [copy.cpp](../algorithm/copy.cpp), [sm75_u32x1_ldsm_n.cu](sm75_u32x1_ldsm_n.cu)

- [ ] [SM75_U16x4_LDSM_T · 按转置映射加载 2 个共享内存矩阵](sm75_u16x4_ldsm_t.cu)
  - `SM75_U16x4_LDSM_T` 按转置映射加载 2 个共享内存矩阵
  - 一个 warp 读 2 个 8×8 矩阵. 各 lane 校验每个 32 位寄存器的低、高 16 位, 对应源矩阵同列的两个元素.
  - CUDA 目标架构 `sm_90a`
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [copy.cpp](../algorithm/copy.cpp), [sm75_u16x2_ldsm_t.cu](sm75_u16x2_ldsm_t.cu)

- [ ] [SM80_CP_ASYNC_CACHEALWAYS_ZFILL · 在缓存全层级的异步加载中补零](cp_async_cachealways_zfill.cu)
  - `SM80_CP_ASYNC_CACHEALWAYS_ZFILL` 在缓存全层级的异步加载中补零
  - 每 lane 请求 4 字节. 提交并等待异步组后, 偶数 lane 读到源值, 奇数 lane 的共享位置从哨兵变为零.
  - CUDA 目标架构 `sm_90a`
  - 先修 [cp_async_cacheglobal_zfill.cu](cp_async_cacheglobal_zfill.cu)
