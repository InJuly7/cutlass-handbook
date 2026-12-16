# 设备复制与矩阵指令

SM80 和 SM90 表示指令所需的 GPU 架构. 异步复制的发起与完成分开观察. 仅检查类型或偏移的实验无需 GPU.

- [ ] [tile_to_shape · 扩展布局到指定形状](tile_to_shape.cpp)
  - `tile_to_shape` 将小布局按目标形状重复铺开, 可以保留独立的缓冲槽轴
  - tile_to_shape 扩展 GMMA 的 K 连续布局, 第三维是 stage
  - cosize 预留全部槽位, 单次事务只统计当前槽 A 和 B
  - 先修 [swizzle.cpp](../layout/swizzle.cpp), [cosize.cpp](../layout/cosize.cpp)

- [ ] [SM80_CP_ASYNC_CACHEALWAYS / cp_async_fence / cp_async_wait · 提交和等待复制组](cp_async.cu)
  - `SM80_CP_ASYNC_CACHEALWAYS` 发起全局到共享内存的异步复制
  - `cp_async_fence` 提交本线程之前尚未分组的复制
  - `cp_async_wait` 等到本线程最多剩指定数量的最近提交组未完成
  - cp_async_wait<1> 允许最近一组未完成, cp_async_wait<0> 排空. 读取相邻线程的数据前还要块同步.
  - 先修 [aligned_array.cpp](../atom/aligned_array.cpp)

- [ ] [make_tma_copy / get_tma_tensor / ClusterTransactionBarrier / tma_store_arrive / tma_store_wait · 按事务字节等待复制](make_tma_copy.cu)
  - `make_tma_copy` 绑定全局张量和共享布局以构造 TMA 搬运对象
  - `get_tma_tensor` 返回用来指定搬运位置的坐标张量
  - `ClusterTransactionBarrier` 按到达数和事务字节数跟踪完成状态
  - `tma_store_arrive` 提交本线程发起的 TMA 写出组
  - `tma_store_wait` 等待指定数量以外的写出组完成共享内存读取
  - 用 int 表示列步长, 使 32×8 的布局保留两轴. SW128 下连续轴有 32 个 float, 即 128 字节.
  - 加载等待 1024 字节到达. 写出提交后等待读完共享内存, 主机同步后逐项核对结果.
  - 先修 [tile_to_shape.cpp](tile_to_shape.cpp), [make_tiled_copy.cpp](../atom/make_tiled_copy.cpp), [make_gmem_ptr.cpp](../tensor/make_gmem_ptr.cpp)

- [ ] [fma · 验证寄存器展开后的签名](gmma_fma.cpp)
  - `fma` 一次矩阵乘加指令的入口, 此处只在 decltype 中检查参数类型
  - MMA 的 CRegisters 是每线程的输出数组, 64*N 个元素分给 128 个线程
  - make_index_sequence 把数组下标展开成 fma 所需的独立引用
  - 先修 [registers.cpp](../atom/registers.cpp)

- [ ] [GmmaDescriptor · 字节偏移的编码单位](gmma_descriptor.cpp)
  - `GmmaDescriptor` 编码共享内存操作数的起点、步长和排列方式
  - GmmaDescriptor 的起点和步长以 16 字节为单位
  - B128 布局下 8 行 FP8 数据共 1024 字节, 编码步长为 64
  - 先修 [gmma_fma.cpp](gmma_fma.cpp), [tile_to_shape.cpp](tile_to_shape.cpp)
