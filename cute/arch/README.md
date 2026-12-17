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

- [ ] [MMA_64x8x32_F32E4M3E4M3_SS_TN · 每线程的累加器数量](gmma_n8.cpp)
  - `MMA_64x8x32_F32E4M3E4M3_SS_TN` SM90 上由 4 个 warp 协作的 FP8 输入、FP32 累加操作类型.
  - 该指令覆盖 64×8 个输出, 在 128 个线程之间分摊. 只检查类型.
  - 先修 [c_registers.cpp](../atom/c_registers.cpp)

- [ ] [MMA_64x64x32_F32E4M3E4M3_SS_TN · 每线程的累加器数量](gmma_n64.cpp)
  - `MMA_64x64x32_F32E4M3E4M3_SS_TN` SM90 上由 4 个 warp 协作的 FP8 输入、FP32 累加操作类型.
  - 该指令覆盖 64×64 个输出, 在 128 个线程之间分摊. 只检查类型.
  - 先修 [c_registers.cpp](../atom/c_registers.cpp)

- [ ] [fma · 验证寄存器展开后的签名](gmma_fma.cpp)
  - `fma` 一次矩阵乘加指令的入口, 此处只在 decltype 中检查参数类型
  - MMA 的 CRegisters 是每线程的输出数组, 64*N 个元素分给 128 个线程
  - make_index_sequence 把数组下标展开成 fma 所需的独立引用
  - 先修 [c_registers.cpp](../atom/c_registers.cpp), [scale_out.cpp](scale_out.cpp), [gmma_n8.cpp](gmma_n8.cpp), [gmma_n64.cpp](gmma_n64.cpp)

- [ ] [float_e4m3_t · FP8 元素宽度](float_e4m3.cpp)
  - `float_e4m3_t` 用 4 位指数与 3 位尾数表示的八位浮点类型
  - 单个值占 1 字节, 128 个值占 128 字节.
  - 先修 无

- [ ] [LayoutType · 共享内存布局的编码](layout_type.cpp)
  - `LayoutType` 选择 GMMA 描述符采用的地址排列方式.
  - INTERLEAVE 对应 0，B128、B64、B32 分别对应 1、2、3。
  - 先修 无

- [ ] [UMMA::LayoutType · 编码 Blackwell 共享布局](umma_layout_type.cpp)
  - `UMMA::LayoutType` 指定 UMMA 共享存储描述符中用于硬件寻址的布局编码.
  - 验证无重排、128B 重排及其 BASE32B 变体各自的编码, 同时核对 64B 和 32B 重排.
  - 先修 [layout_type.cpp](layout_type.cpp)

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

- [ ] [umma_arrive · 把 UMMA 完成连接到屏障](umma_arrive.cu)
  - `umma_arrive` 为调用方已发出的 UMMA 操作登记完成到达. 调用方提供已初始化的共享屏障.
  - 编译设备函数, 检查生成 tcgen05.commit.cta_group::1.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [umma_arrive_multicast · 把 UMMA 完成连接到屏障](umma_arrive_multicast.cu)
  - `umma_arrive_multicast` 为调用方已发出的 UMMA 操作登记完成到达. 调用方提供已初始化的共享屏障与目标 CTA 掩码.
  - 编译设备函数, 检查生成 tcgen05.commit.cta_group::1 且带 cluster 多播掩码.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [umma_arrive_multicast_2x1SM · 把 UMMA 完成连接到屏障](umma_arrive_multicast_2x1sm.cu)
  - `umma_arrive_multicast_2x1SM` 为调用方已发出的 UMMA 操作登记完成到达. 调用方提供已初始化的共享屏障与目标 CTA 掩码.
  - 编译设备函数, 检查生成 tcgen05.commit.cta_group::2 且带 cluster 多播掩码.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [transaction_barrier.cu](transaction_barrier.cu)

- [ ] [fence_view_async_tmem_load · 等待 TMEM 传输完成](fence_view_async_tmem_load.cu)
  - `fence_view_async_tmem_load` 在设备函数中等待调用线程已发出的 TMEM 加载再读取结果.
  - 编译设备函数, 检查生成 tcgen05.wait::ld.sync.aligned.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 无

- [ ] [fence_view_async_tmem_store · 等待 TMEM 传输完成](fence_view_async_tmem_store.cu)
  - `fence_view_async_tmem_store` 在设备函数中等待调用线程已发出的 TMEM 存储完成再释放缓冲.
  - 编译设备函数, 检查生成 tcgen05.wait::st.sync.aligned.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 无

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

- [ ] [Allocator1Sm · 分配和释放 1 SM 的 TMEM 列](tmem_allocator_1sm.cu)
  - `Allocator1Sm` 由一个完整 warp 执行单 CTA 的 TMEM 分配.
  - 分配 32 列. 获取写入共享内存的地址, 核对列对齐, 然后交回分配许可并释放同一段列.
  - CUDA 目标架构 `sm_100a`
  - 先修 [make_tmem_ptr.cpp](../tensor/make_tmem_ptr.cpp)

- [ ] [tile_to_mma_shape · 由 UMMA 分片形状构造共享内存布局](tile_to_mma_shape.cpp)
  - `tile_to_mma_shape` 以 MMA 内部的两维坐标和外部重复数为输入, 展开原子布局后恢复同一层次.
  - 用两个 M 重复块和两个 K 重复块构造布局, 逐坐标核对分块视图的物理偏移.
  - 先修 [layout_k_sw128.cpp](layout_k_sw128.cpp), [tile_to_shape.cpp](tile_to_shape.cpp), [size.cpp](../layout/size.cpp), [shape_of.cpp](../layout/shape_of.cpp), [get.cpp](../layout/get.cpp), [local_tile.cpp](../tensor/local_tile.cpp)

- [ ] [umma_arrive_multicast_no_elect · 提交单 CTA 的 UMMA 完成到达](umma_arrive_multicast_no_elect.cu)
  - `umma_arrive_multicast_no_elect` 把一个 CTA 发出的 UMMA 完成信号多播到指定共享屏障。调用方负责选出唯一提交线程。
  - 设备函数生成 cta_group::1 多播提交指令，调用点内部无需再次选举发起线程。
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [umma_arrive_multicast.cu](umma_arrive_multicast.cu)

- [ ] [umma_arrive_multicast_2x1SM_no_elect · 提交双 CTA 的 UMMA 完成到达](umma_arrive_multicast_2x1sm_no_elect.cu)
  - `umma_arrive_multicast_2x1SM_no_elect` 向指定掩码中的屏障提交双 CTA 乘加的完成信号。调用方负责选出唯一提交线程。
  - 设备函数生成 cta_group::2 多播提交指令，保留调用方提供的 CTA 掩码。
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [umma_arrive_multicast_2x1sm.cu](umma_arrive_multicast_2x1sm.cu)

- [ ] [umma_arrive_2x1SM_sm0 · 向双 CTA 组的偶数 rank 屏障报到](umma_arrive_2x1sm_sm0.cu)
  - `umma_arrive_2x1SM_sm0` 把对共享屏障的到达通知定向到协作 CTA 对的第一个成员。
  - 设备函数清除 peer 地址位并生成 mbarrier.arrive，消费者可借此通知第一个 CTA 回收阶段。
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [umma_arrive_multicast_2x1sm.cu](umma_arrive_multicast_2x1sm.cu)

- [ ] [cute::UMMA::Major · 选择 UMMA 操作数的连续轴](umma_major.cpp)
  - `cute::UMMA::Major` 为共享内存矩阵描述符区分沿 K 连续与沿非归约轴连续。
  - 核对 K 和 MN 两个方向的不同描述符编码。
  - 先修 无

- [ ] [SM100_MMA_F16BF16_SS · 提交共享内存操作数的 BF16 MMA](sm100_mma_f16bf16_ss.cu)
  - `SM100_MMA_F16BF16_SS` 接受共享存储的 A 和 B 描述符，并将结果累加到 Tensor Memory。
  - 用 BF16 输入构造 M=64、N=64 的 TiledMMA，核对共享存储操作数的实现只需要一个 CTA。
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [bf16.cpp](../../cutlass/numeric/bf16.cpp), [umma_major.cpp](umma_major.cpp), [make_tiled_mma.cpp](../atom/make_tiled_mma.cpp), [size.cpp](../layout/size.cpp)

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

- [ ] [SM100_TMEM_LOAD_16dp256b16x · 16 条数据通道、256 位模式、重复 16 次的 TMEM 加载](sm100_tmem_load_16dp256b16x.cu)
  - `SM100_TMEM_LOAD_16dp256b16x` 16 条数据通道、256 位模式、重复 16 次的 TMEM 加载
  - 核对每 lane 的 64 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_16dp256b1x · 16 条数据通道、256 位模式、重复 1 次的 TMEM 加载](sm100_tmem_load_16dp256b1x.cu)
  - `SM100_TMEM_LOAD_16dp256b1x` 16 条数据通道、256 位模式、重复 1 次的 TMEM 加载
  - 核对每 lane 的 4 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_16dp256b2x · 16 条数据通道、256 位模式、重复 2 次的 TMEM 加载](sm100_tmem_load_16dp256b2x.cu)
  - `SM100_TMEM_LOAD_16dp256b2x` 16 条数据通道、256 位模式、重复 2 次的 TMEM 加载
  - 核对每 lane 的 8 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_16dp256b8x · 16 条数据通道、256 位模式、重复 8 次的 TMEM 加载](sm100_tmem_load_16dp256b8x.cu)
  - `SM100_TMEM_LOAD_16dp256b8x` 16 条数据通道、256 位模式、重复 8 次的 TMEM 加载
  - 核对每 lane 的 32 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_16dp32b16x · 16 条数据通道、32 位模式、重复 16 次的 TMEM 加载](sm100_tmem_load_16dp32b16x.cu)
  - `SM100_TMEM_LOAD_16dp32b16x` 16 条数据通道、32 位模式、重复 16 次的 TMEM 加载
  - 核对每 lane 的 16 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - PTX 的 16x32bx2 从两个位置取数，第二个位置使用固定立即数 16.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_16dp32b32x · 16 条数据通道、32 位模式、重复 32 次的 TMEM 加载](sm100_tmem_load_16dp32b32x.cu)
  - `SM100_TMEM_LOAD_16dp32b32x` 16 条数据通道、32 位模式、重复 32 次的 TMEM 加载
  - 核对每 lane 的 32 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - PTX 的 16x32bx2 从两个位置取数，第二个位置使用固定立即数 32.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_32dp32b128x · 32 条数据通道、32 位模式、重复 128 次的 TMEM 加载](sm100_tmem_load_32dp32b128x.cu)
  - `SM100_TMEM_LOAD_32dp32b128x` 32 条数据通道、32 位模式、重复 128 次的 TMEM 加载
  - 核对每 lane 的 128 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_32dp32b16x · 32 条数据通道、32 位模式、重复 16 次的 TMEM 加载](sm100_tmem_load_32dp32b16x.cu)
  - `SM100_TMEM_LOAD_32dp32b16x` 32 条数据通道、32 位模式、重复 16 次的 TMEM 加载
  - 核对每 lane 的 16 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_32dp32b2x · 32 条数据通道、32 位模式、重复 2 次的 TMEM 加载](sm100_tmem_load_32dp32b2x.cu)
  - `SM100_TMEM_LOAD_32dp32b2x` 32 条数据通道、32 位模式、重复 2 次的 TMEM 加载
  - 核对每 lane 的 2 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_32dp32b32x · 32 条数据通道、32 位模式、重复 32 次的 TMEM 加载](sm100_tmem_load_32dp32b32x.cu)
  - `SM100_TMEM_LOAD_32dp32b32x` 32 条数据通道、32 位模式、重复 32 次的 TMEM 加载
  - 核对每 lane 的 32 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_32dp32b4x · 32 条数据通道、32 位模式、重复 4 次的 TMEM 加载](sm100_tmem_load_32dp32b4x.cu)
  - `SM100_TMEM_LOAD_32dp32b4x` 32 条数据通道、32 位模式、重复 4 次的 TMEM 加载
  - 核对每 lane 的 4 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_32dp32b64x · 32 条数据通道、32 位模式、重复 64 次的 TMEM 加载](sm100_tmem_load_32dp32b64x.cu)
  - `SM100_TMEM_LOAD_32dp32b64x` 32 条数据通道、32 位模式、重复 64 次的 TMEM 加载
  - 核对每 lane 的 64 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_32dp32b8x · 32 条数据通道、32 位模式、重复 8 次的 TMEM 加载](sm100_tmem_load_32dp32b8x.cu)
  - `SM100_TMEM_LOAD_32dp32b8x` 32 条数据通道、32 位模式、重复 8 次的 TMEM 加载
  - 核对每 lane 的 8 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_LOAD_STAT_32dp32b32x · 32 条数据通道、32 位模式、重复 32 次的 TMEM 加载并规约](sm100_tmem_load_stat_32dp32b32x.cu)
  - `SM100_TMEM_LOAD_STAT_32dp32b32x` 32 条数据通道、32 位模式、重复 32 次的 TMEM 加载并规约
  - 核对每 lane 的 32 个 32 位输出寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - 额外返回一个 FP32 行最大值，通过 tcgen05.ld.red 的独立目的操作数写出.
  - CUDA 目标架构 `sm_103a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_load.cu](fence_view_async_tmem_load.cu)

- [ ] [SM100_TMEM_STORE_16dp128b16x · 16 条数据通道、128 位模式、重复 16 次的 TMEM 存储](sm100_tmem_store_16dp128b16x.cu)
  - `SM100_TMEM_STORE_16dp128b16x` 16 条数据通道、128 位模式、重复 16 次的 TMEM 存储
  - 核对每 lane 的 32 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_TMEM_STORE_16dp256b1x · 16 条数据通道、256 位模式、重复 1 次的 TMEM 存储](sm100_tmem_store_16dp256b1x.cu)
  - `SM100_TMEM_STORE_16dp256b1x` 16 条数据通道、256 位模式、重复 1 次的 TMEM 存储
  - 核对每 lane 的 4 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_TMEM_STORE_16dp256b4x · 16 条数据通道、256 位模式、重复 4 次的 TMEM 存储](sm100_tmem_store_16dp256b4x.cu)
  - `SM100_TMEM_STORE_16dp256b4x` 16 条数据通道、256 位模式、重复 4 次的 TMEM 存储
  - 核对每 lane 的 16 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_TMEM_STORE_32dp32b16x · 32 条数据通道、32 位模式、重复 16 次的 TMEM 存储](sm100_tmem_store_32dp32b16x.cu)
  - `SM100_TMEM_STORE_32dp32b16x` 32 条数据通道、32 位模式、重复 16 次的 TMEM 存储
  - 核对每 lane 的 16 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_TMEM_STORE_32dp32b1x · 32 条数据通道、32 位模式、重复 1 次的 TMEM 存储](sm100_tmem_store_32dp32b1x.cu)
  - `SM100_TMEM_STORE_32dp32b1x` 32 条数据通道、32 位模式、重复 1 次的 TMEM 存储
  - 核对每 lane 的 1 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_TMEM_STORE_32dp32b2x · 32 条数据通道、32 位模式、重复 2 次的 TMEM 存储](sm100_tmem_store_32dp32b2x.cu)
  - `SM100_TMEM_STORE_32dp32b2x` 32 条数据通道、32 位模式、重复 2 次的 TMEM 存储
  - 核对每 lane 的 2 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_TMEM_STORE_32dp32b32x · 32 条数据通道、32 位模式、重复 32 次的 TMEM 存储](sm100_tmem_store_32dp32b32x.cu)
  - `SM100_TMEM_STORE_32dp32b32x` 32 条数据通道、32 位模式、重复 32 次的 TMEM 存储
  - 核对每 lane 的 32 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_TMEM_STORE_32dp32b4x · 32 条数据通道、32 位模式、重复 4 次的 TMEM 存储](sm100_tmem_store_32dp32b4x.cu)
  - `SM100_TMEM_STORE_32dp32b4x` 32 条数据通道、32 位模式、重复 4 次的 TMEM 存储
  - 核对每 lane 的 4 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_TMEM_STORE_32dp32b8x · 32 条数据通道、32 位模式、重复 8 次的 TMEM 存储](sm100_tmem_store_32dp32b8x.cu)
  - `SM100_TMEM_STORE_32dp32b8x` 32 条数据通道、32 位模式、重复 8 次的 TMEM 存储
  - 核对每 lane 的 8 个 32 位输入寄存器和单个 TMEM 地址. 指令完成后使用对应 wait.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp), [fence_view_async_tmem_store.cu](fence_view_async_tmem_store.cu)

- [ ] [SM100_UTCCP_128dp256bit_1cta · 1 CTA 共享内存到 TMEM 搬运](sm100_utccp_128dp256bit_1cta.cu)
  - `SM100_UTCCP_128dp256bit_1cta` 1 CTA 共享内存到 TMEM 搬运
  - 把 64 位共享内存描述符和 32 位 TMEM 地址传给 1 CTA 版本的 copy，传输 128×256 位模式.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp)

- [ ] [SM100_UTCCP_4x32dp128bit_1cta · 1 CTA 共享内存到 TMEM 搬运](sm100_utccp_4x32dp128bit_1cta.cu)
  - `SM100_UTCCP_4x32dp128bit_1cta` 1 CTA 共享内存到 TMEM 搬运
  - 把 64 位共享内存描述符和 32 位 TMEM 地址传给 1 CTA 版本的 copy，以 warpx4 分发 32×128 位模式.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp)

- [ ] [SM100_UTCCP_4x32dp128bit_2cta · 2 CTA 共享内存到 TMEM 搬运](sm100_utccp_4x32dp128bit_2cta.cu)
  - `SM100_UTCCP_4x32dp128bit_2cta` 2 CTA 共享内存到 TMEM 搬运
  - 把 64 位共享内存描述符和 32 位 TMEM 地址传给 2 CTA 版本的 copy，以 warpx4 分发 32×128 位模式.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [s_registers.cu](s_registers.cu), [d_registers.cpp](../atom/d_registers.cpp)

- [ ] [SM100_MMA_F16BF16_2x1SM_SS · 2 CTA BF16 UMMA](sm100_mma_f16bf16_2x1sm_ss.cu)
  - `SM100_MMA_F16BF16_2x1SM_SS` 2 CTA BF16 UMMA，A 使用共享内存描述符，输出写入 Tensor Memory.
  - A 通过共享内存描述符传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp)

- [ ] [SM100_MMA_F16BF16_2x1SM_TS · 2 CTA BF16 UMMA](sm100_mma_f16bf16_2x1sm_ts.cu)
  - `SM100_MMA_F16BF16_2x1SM_TS` 2 CTA BF16 UMMA，A 使用TMEM 地址，输出写入 Tensor Memory.
  - A 通过TMEM 地址传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp)

- [ ] [SM100_MMA_F16BF16_TS · 1 CTA BF16 UMMA](sm100_mma_f16bf16_ts.cu)
  - `SM100_MMA_F16BF16_TS` 1 CTA BF16 UMMA，A 使用TMEM 地址，输出写入 Tensor Memory.
  - A 通过TMEM 地址传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp)

- [ ] [SM100_MMA_F8F6F4_2x1SM_SS · 2 CTA FP8 UMMA](sm100_mma_f8f6f4_2x1sm_ss.cu)
  - `SM100_MMA_F8F6F4_2x1SM_SS` 2 CTA FP8 UMMA，A 使用共享内存描述符，输出写入 Tensor Memory.
  - A 通过共享内存描述符传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [float_e4m3.cpp](float_e4m3.cpp)

- [ ] [SM100_MMA_F8F6F4_2x1SM_TS · 2 CTA FP8 UMMA](sm100_mma_f8f6f4_2x1sm_ts.cu)
  - `SM100_MMA_F8F6F4_2x1SM_TS` 2 CTA FP8 UMMA，A 使用TMEM 地址，输出写入 Tensor Memory.
  - A 通过TMEM 地址传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [float_e4m3.cpp](float_e4m3.cpp)

- [ ] [SM100_MMA_F8F6F4_SS · 1 CTA FP8 UMMA](sm100_mma_f8f6f4_ss.cu)
  - `SM100_MMA_F8F6F4_SS` 1 CTA FP8 UMMA，A 使用共享内存描述符，输出写入 Tensor Memory.
  - A 通过共享内存描述符传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [float_e4m3.cpp](float_e4m3.cpp)

- [ ] [SM100_MMA_F8F6F4_TS · 1 CTA FP8 UMMA](sm100_mma_f8f6f4_ts.cu)
  - `SM100_MMA_F8F6F4_TS` 1 CTA FP8 UMMA，A 使用TMEM 地址，输出写入 Tensor Memory.
  - A 通过TMEM 地址传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [float_e4m3.cpp](float_e4m3.cpp)

- [ ] [SM100_MMA_MXF4_SS · 1 CTA 块缩放 FP4 UMMA](sm100_mma_mxf4_ss.cu)
  - `SM100_MMA_MXF4_SS` 1 CTA 块缩放 FP4 UMMA，A 使用共享内存描述符，输出写入 Tensor Memory.
  - A 通过共享内存描述符传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - 分别编译 16 和 32 元素缩放块，两路缩放操作数都传 TMEM 地址，并区分 FP4 指令的块缩放限定名.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp), [float_ue4m3_t.cpp](../../cutlass/numeric/float_ue4m3_t.cpp), [float_ue8m0_t.cpp](../../cutlass/numeric/float_ue8m0_t.cpp)

- [ ] [SM100_MMA_TF32_TS · 1 CTA TF32 UMMA](sm100_mma_tf32_ts.cu)
  - `SM100_MMA_TF32_TS` 1 CTA TF32 UMMA，A 使用TMEM 地址，输出写入 Tensor Memory.
  - A 通过TMEM 地址传入，B 使用共享内存描述符，输出累加到指定的 TMEM 地址.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [sm100_mma_f16bf16_ss.cu](sm100_mma_f16bf16_ss.cu), [gmma_fma.cpp](gmma_fma.cpp), [a_registers.cpp](../atom/a_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [tfloat32_t.cpp](../../cutlass/numeric/tfloat32_t.cpp)

- [ ] [SM120_16x8x32_TN · 密集 16×8×32 MMA](sm120_16x8x32_tn.cu)
  - `SM120_16x8x32_TN` 由一个 warp 执行的 E2M1 输入、FP32 累加操作。密集 16×8×32 MMA.
  - 编译 16×8×32 的单 warp 操作，FP32 结果使用每 lane 四个寄存器.
  - CUDA 目标架构 `sm_120a`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [d_registers.cpp](../atom/d_registers.cpp), [gmma_fma.cpp](gmma_fma.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp)

- [ ] [SM120_16x8x32_TN_VS · 密集 块缩放 16×8×32 MMA](sm120_16x8x32_tn_vs.cu)
  - `SM120_16x8x32_TN_VS` 由一个 warp 执行的 E2M1 输入、FP32 累加操作。密集 块缩放 16×8×32 MMA.
  - 编译 16×8×32 的单 warp 操作，FP32 结果使用每 lane 四个寄存器.
  - 把 A 和 B 的独立缩放因子装入源寄存器.
  - CUDA 目标架构 `sm_120a`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [d_registers.cpp](../atom/d_registers.cpp), [gmma_fma.cpp](gmma_fma.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp), [float_ue8m0_t.cpp](../../cutlass/numeric/float_ue8m0_t.cpp)

- [ ] [SM120_16x8x64_TN_VS · 密集 块缩放 16×8×64 MMA](sm120_16x8x64_tn_vs.cu)
  - `SM120_16x8x64_TN_VS` 由一个 warp 执行的 E2M1 输入、FP32 累加操作。密集 块缩放 16×8×64 MMA.
  - 编译 16×8×64 的单 warp 操作，FP32 结果使用每 lane 四个寄存器.
  - 把 A 和 B 的独立缩放因子装入源寄存器.用 UE8M0 和 UE4M3 分别编译 VS=32、VS=16，核对 2X、4X 指令与缩放值宽度.
  - CUDA 目标架构 `sm_120a`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [d_registers.cpp](../atom/d_registers.cpp), [gmma_fma.cpp](gmma_fma.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp), [float_ue8m0_t.cpp](../../cutlass/numeric/float_ue8m0_t.cpp), [float_ue4m3_t.cpp](../../cutlass/numeric/float_ue4m3_t.cpp)

- [ ] [MMA_Traits::SFVecSize · 读取块缩放乘加的尺度粒度](mma_traits_sf_vec_size.cu)
  - `MMA_Traits::SFVecSize` 读取乘加指令在 K 轴上由一个尺度因子覆盖的输入元素数。
  - 核对 SM120 NVFP4 的 16 和 MXFP4 的 32。分别读 traits 的成员和乘加计划继承的同一成员。
  - CUDA 目标架构 `sm_120a`
  - 先修 [sm120_16x8x64_tn_vs.cu](sm120_16x8x64_tn_vs.cu), [mma_traits.cpp](../atom/mma_traits.cpp), [mma_atom.cpp](../atom/mma_atom.cpp), [make_tiled_mma.cpp](../atom/make_tiled_mma.cpp)

- [ ] [SM120_SPARSE_16x8x128_TN_VS · 结构化稀疏 块缩放 16×8×128 MMA](sm120_sparse_16x8x128_tn_vs.cu)
  - `SM120_SPARSE_16x8x128_TN_VS` 由一个 warp 执行的 E2M1 输入、FP32 累加操作。结构化稀疏 块缩放 16×8×128 MMA.
  - 编译 16×8×128 的单 warp 操作，FP32 结果使用每 lane 四个寄存器.
  - E 寄存器传入结构化稀疏元数据，生成 ordered_metadata 指令.
  - 把 A 和 B 的独立缩放因子装入源寄存器.用 UE8M0 和 UE4M3 分别编译 VS=64、VS=32，核对 2X、4X 指令与缩放值宽度.
  - CUDA 目标架构 `sm_120a`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [d_registers.cpp](../atom/d_registers.cpp), [gmma_fma.cpp](gmma_fma.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp), [float_ue8m0_t.cpp](../../cutlass/numeric/float_ue8m0_t.cpp), [float_ue4m3_t.cpp](../../cutlass/numeric/float_ue4m3_t.cpp)

- [ ] [SM120_SPARSE_16x8x64_TN · 结构化稀疏 16×8×64 MMA](sm120_sparse_16x8x64_tn.cu)
  - `SM120_SPARSE_16x8x64_TN` 由一个 warp 执行的 E2M1 输入、FP32 累加操作。结构化稀疏 16×8×64 MMA.
  - 编译 16×8×64 的单 warp 操作，FP32 结果使用每 lane 四个寄存器.
  - E 寄存器传入结构化稀疏元数据，生成 ordered_metadata 指令.
  - CUDA 目标架构 `sm_120a`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [d_registers.cpp](../atom/d_registers.cpp), [gmma_fma.cpp](gmma_fma.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp)

- [ ] [SM120_SPARSE_16x8x64_TN_VS · 结构化稀疏 块缩放 16×8×64 MMA](sm120_sparse_16x8x64_tn_vs.cu)
  - `SM120_SPARSE_16x8x64_TN_VS` 由一个 warp 执行的 E2M1 输入、FP32 累加操作。结构化稀疏 块缩放 16×8×64 MMA.
  - 编译 16×8×64 的单 warp 操作，FP32 结果使用每 lane 四个寄存器.
  - E 寄存器传入结构化稀疏元数据，生成 ordered_metadata 指令.
  - 把 A 和 B 的独立缩放因子装入源寄存器.
  - CUDA 目标架构 `sm_120a`
  - 验证方式为编译生成 PTX.
  - 先修 [a_registers.cpp](../atom/a_registers.cpp), [b_registers.cpp](../atom/b_registers.cpp), [c_registers.cpp](../atom/c_registers.cpp), [d_registers.cpp](../atom/d_registers.cpp), [gmma_fma.cpp](gmma_fma.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp), [float_ue8m0_t.cpp](../../cutlass/numeric/float_ue8m0_t.cpp)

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

- [ ] [cute::UMMA::ScaleIn · 指定 UMMA 输入的正负号](umma_scale_in.cpp)
  - `cute::UMMA::ScaleIn` 指定 UMMA 输入的正负号
  - 核对 One 和 Neg 的编码, 供构造指令描述符时分别选择 A 和 B 的乘数.
  - 先修 无

- [ ] [cute::UMMA::Saturate · 指定 UMMA 整数累加的饱和开关](umma_saturate.cpp)
  - `cute::UMMA::Saturate` 指定 UMMA 整数累加的饱和开关
  - 核对 False 和 True 的两个编码. 整数累加描述符使用该位表示饱和模式.
  - 先修 无

- [ ] [SmemDescriptor · 描述 UMMA 共享内存矩阵](umma_smem_descriptor.cpp)
  - `SmemDescriptor` 描述 UMMA 共享内存矩阵
  - 检查 64 位描述符的 16 字节地址单位、两个步长字段以及最高 3 位的布局编码.
  - 先修 无

- [ ] [UMMA::smem_desc · 标记 UMMA 共享内存操作数的连续轴](umma_smem_desc_tag.cpp)
  - `UMMA::smem_desc` 以连续轴为模板参数标记共享内存操作数，其值保留描述符迭代器接口
  - K 连续与 MN 连续是不同的标记类型。两者解引用都返回 SmemDescriptor，描述符存储本身保持 64 位。
  - 先修 [umma_major.cpp](umma_major.cpp), [umma_smem_descriptor.cpp](umma_smem_descriptor.cpp)

- [ ] [UMMA::tmem_frg_1sm · 构造单 SM 的 Tensor Memory 片段类型](umma_tmem_frg_1sm.cpp)
  - `UMMA::tmem_frg_1sm` 为一个 SM 描述 TMEM 片段的逻辑元素类型、存储类型和布局构造方式
  - 把一个逻辑 64×16 的 half_t 片段表示为 TMEM 张量。张量类型保留 half_t 元素类型。
  - 先修 [is_tmem.cpp](../tensor/is_tmem.cpp), [make_tensor.cpp](../tensor/make_tensor.cpp), [value_type.cpp](../tensor/value_type.cpp)

- [ ] [UMMA::TmemAllocMode · 为 Tensor Memory 片段选择分配模式](umma_tmem_alloc_mode.cpp)
  - `UMMA::TmemAllocMode` 选择允许或禁止半分区交错的 TMEM 布局策略
  - 1SM 片段默认使用 Interleaved。显式指定 NonInterleaved 会得到另一个片段类型，用于不能交错的 A 布局。
  - 先修 [umma_tmem_frg_1sm.cpp](umma_tmem_frg_1sm.cpp)

- [ ] [UMMA::tmem_frg_base · 识别 Tensor Memory 片段类型](umma_tmem_frg_base.cpp)
  - `UMMA::tmem_frg_base` 通过公共基类判断片段是否描述 Tensor Memory 的操作数
  - 单 SM 的 TMEM 片段继承这个标记。共享内存操作数的描述符类型不继承该标记。
  - 先修 [umma_tmem_frg_1sm.cpp](umma_tmem_frg_1sm.cpp), [umma_smem_desc_tag.cpp](umma_smem_desc_tag.cpp)

- [ ] [InstrDescriptor · 存放 UMMA 指令的 32 位配置](umma_instr_descriptor.cpp)
  - `InstrDescriptor` 存放 UMMA 指令的 32 位配置
  - 设置 M、N 和输出格式字段, 核对它们落在 32 位指令配置的指定位置.
  - 先修 无

- [ ] [InstrDescriptorBlockScaled · 存放含缩放因子配置的 UMMA 指令描述符](umma_instr_descriptor_block_scaled.cpp)
  - `InstrDescriptorBlockScaled` 存放含缩放因子配置的 UMMA 指令描述符
  - 分别设置 A 和 B 缩放因子 ID 及缩放格式, 检查它们各占独立的位域.
  - 先修 无

- [ ] [make_instr_desc · 构造普通 UMMA 指令描述符](make_instr_desc.cpp)
  - `make_instr_desc` 构造普通 UMMA 指令描述符
  - 从 BF16 输入、FP32 输出、64×128 指令形状及两个输入主轴生成配置, 逐项核对位域.
  - 先修 [umma_instr_descriptor.cpp](umma_instr_descriptor.cpp), [umma_major.cpp](umma_major.cpp), [bf16.cpp](../../cutlass/numeric/bf16.cpp)

- [ ] [make_instr_desc_block_scaled · 构造块缩放 UMMA 指令描述符](make_instr_desc_block_scaled.cpp)
  - `make_instr_desc_block_scaled` 构造块缩放 UMMA 指令描述符
  - 配置 E2M1 数据和 E8M0 缩放因子. 核对格式、形状与初始缩放 ID.
  - 先修 [umma_instr_descriptor_block_scaled.cpp](umma_instr_descriptor_block_scaled.cpp), [umma_major.cpp](umma_major.cpp), [float_e2m1_t.cpp](../../cutlass/numeric/float_e2m1_t.cpp), [float_ue8m0_t.cpp](../../cutlass/numeric/float_ue8m0_t.cpp)

- [ ] [make_runtime_instr_desc · 将指令配置放入运行时操作数](make_runtime_instr_desc.cpp)
  - `make_runtime_instr_desc` 将指令配置放入运行时操作数
  - 密集指令的 32 位配置放入 uint64_t 高半部, 低半部为零.
  - 先修 [make_instr_desc.cpp](make_instr_desc.cpp)

- [ ] [make_runtime_instr_desc_block_scaled · 从缩放 TMEM 地址补入运行时缩放 ID](make_runtime_instr_desc_block_scaled.cpp)
  - `make_runtime_instr_desc_block_scaled` 从缩放 TMEM 地址补入运行时缩放 ID
  - 构造最高两位不同的两个缩放地址, 验证 A 与 B 的 ID 写入各自位域, 其余配置保留.
  - 先修 [make_instr_desc_block_scaled.cpp](make_instr_desc_block_scaled.cpp)

- [ ] [Sm100TmemCapacityColumns · 读取 SM100 TMEM 的列容量](sm100_tmem_capacity_columns.cpp)
  - `Sm100TmemCapacityColumns` 读取 SM100 TMEM 的列容量
  - 校验总列数为 512. 用常量检查两份 256 列的分区刚好用满容量.
  - 先修 无

- [ ] [make_umma_desc · 从共享张量布局计算 UMMA 描述符](make_umma_desc.cu)
  - `make_umma_desc` 从共享张量布局计算 UMMA 描述符
  - 在 H20 构造两块 K 连续的 128 字节 swizzle 张量. 校验布局、版本和单位为 16 字节的基址差.
  - CUDA 目标架构 `sm_90a`
  - 先修 [umma_smem_descriptor.cpp](umma_smem_descriptor.cpp), [umma_major.cpp](umma_major.cpp), [umma_layout_type.cpp](umma_layout_type.cpp), [layout_k_sw128.cpp](layout_k_sw128.cpp), [tile_to_shape.cpp](tile_to_shape.cpp), [make_smem_ptr.cpp](../tensor/make_smem_ptr.cpp), [shape.cpp](../layout/shape.cpp)
