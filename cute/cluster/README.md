# 集群启动与同步

最小集群有两个线程块, 每个块仍只用一个 warp. 对照启动配置与设备端块编号.

- [ ] [ClusterLaunchParams · 描述线程块怎样组成集群](cluster_launch_params.cu)
  - `ClusterLaunchParams` 分别记录网格、线程块与集群形状, 以及动态共享内存字节数.
  - 网格沿 X 有 4 块, 每个集群包含 2 块. 每块仍只有一个 warp.
  - 先修 无

- [ ] [launch_kernel_on_cluster · 按集群配置提交 kernel](cluster_launch.cu)
  - `launch_kernel_on_cluster` 将集群形状随启动参数一同传给运行时. 返回状态后, 同步处检查设备执行结果.
  - 最小示例提交一个由两个块组成的集群, 两块各运行 32 个线程.
  - 先修 [cluster_launch_params.cu](cluster_launch_params.cu), [status.cpp](../../cutlass/gemm/status.cpp)

- [ ] [block_rank_in_cluster · 读取当前块在集群内的编号](cluster_rank.cu)
  - `block_rank_in_cluster` 返回块在所属集群内的线性序号.
  - 只有一个包含两块的集群, 其编号是 0 和 1.
  - 先修 [cluster_launch.cu](cluster_launch.cu)

- [ ] [cluster_sync · 同步集群内的块](cluster_sync.cu)
  - `cluster_sync` 等待同一集群的所有块都到达.
  - 由 2 个块组成的集群中的所有线程都参与. 主机等待同步成功.
  - 先修 [cluster_launch.cu](cluster_launch.cu)

- [ ] [cluster_wait · 等到已到达的集群屏障完成](cluster_wait.cu)
  - `cluster_wait` 等待当前集群屏障到达阶段完成, 与同一轮的 arrive 配对.
  - 此处核对函数签名. 执行时必须确保集群中所有参与线程都发出了到达信号.
  - 先修 [cluster_sync.cu](cluster_sync.cu)

- [ ] [cluster_arrive_relaxed · 把集群到达与等待拆成两步](cluster_arrive_relaxed.cu)
  - `cluster_arrive_relaxed` 发出集群屏障的到达信号. relaxed 形式不提供内存发布所需的顺序保证.
  - 两个块各用一个 warp, 全体执行到达再等待. 本例只验证同步能完成, 不用 relaxed 到达验证其他块的数据可见性.
  - 先修 [cluster_wait.cu](cluster_wait.cu)

- [ ] [SM90_TMA_LOAD_MULTICAST_2D · 把 2 维 tile 送到两个线程块](tma_multicast_2d.cu)
  - `SM90_TMA_LOAD_MULTICAST_2D` 按掩码选择目的线程块. 同一次复制向每个被选块的共享内存写入一份 tile.
  - 仅 rank 0 发出指令, 掩码 0b11 选择两个块. 两个块分别等待自身屏障, 并核对坐标 (0, 2) 的 16 个元素.
  - 多播目的地址分布在两个线程块, 每个块只启动一个 warp.
  - 先修 [load_2d.cu](../tma/load_2d.cu), [multicast.cu](../tma/multicast.cu), [cluster_rank.cu](cluster_rank.cu), [cluster_sync.cu](cluster_sync.cu)

- [ ] [SM90_TMA_LOAD_MULTICAST_3D · 把 3 维 tile 送到两个线程块](tma_multicast_3d.cu)
  - `SM90_TMA_LOAD_MULTICAST_3D` 按掩码选择目的线程块. 同一次复制向每个被选块的共享内存写入一份 tile.
  - 仅 rank 0 发出指令, 掩码 0b11 选择两个块. 两个块分别等待自身屏障, 并核对坐标 (0, 2, 1) 的 16 个元素.
  - 多播目的地址分布在两个线程块, 每个块只启动一个 warp.
  - 先修 [load_3d.cu](../tma/load_3d.cu), [multicast.cu](../tma/multicast.cu), [cluster_rank.cu](cluster_rank.cu), [cluster_sync.cu](cluster_sync.cu), [tma_multicast_2d.cu](tma_multicast_2d.cu)

- [ ] [block_id_in_cluster · 读取集群内的三维块坐标](block_id_in_cluster.cu)
  - `block_id_in_cluster` 以 dim3 返回当前 CTA 在所属 cluster 内的相对坐标.
  - 4×2 网格分成两个 2×2 集群, 验证坐标在每个集群内从零重新开始.
  - 先修 [cluster_rank.cu](cluster_rank.cu)

- [ ] [cute::cluster_shape · 读取 cluster 各轴的 CTA 数](cluster_shape.cu)
  - `cute::cluster_shape` 从设备端读取当前 cluster 的三维形状.
  - 在相同网格里分别启动 2×2 和 1×2 两种 cluster, 核对每个 CTA 都能读回对应的局部形状.
  - CUDA 目标架构 `sm_90a`
  - 先修 [block_id_in_cluster.cu](block_id_in_cluster.cu)

- [ ] [Allocator2Sm · 分配和释放 2 SM 的 TMEM 列](tmem_allocator_2sm.cu)
  - `Allocator2Sm` 由相邻两个 CTA 中编号相同的 warp 配对分配 TMEM.
  - 分配 32 列. 获取写入共享内存的地址, 核对列对齐, 然后交回分配许可并释放同一段列.
  - CUDA 目标架构 `sm_100a`
  - 先修 [make_tmem_ptr.cpp](../tensor/make_tmem_ptr.cpp), [tmem_allocator_1sm.cu](../arch/tmem_allocator_1sm.cu), [cluster_sync.cu](cluster_sync.cu), [cluster_launch.cu](cluster_launch.cu)

- [ ] [cute::set_block_rank · 映射到集群内指定 CTA 的共享地址](set_block_rank.cu)
  - `cute::set_block_rank` 把共享内存偏移映射到同一 cluster 内给定线性 rank 的 CTA。
  - 两个 CTA 各写一个共享值，再用对方的 rank 映射同一偏移并读回。两个块必须等到远程读取完成后才能退出。
  - CUDA 目标架构 `sm_90a`
  - 先修 [cast_smem_ptr_to_uint.cu](../arch/cast_smem_ptr_to_uint.cu), [cluster_rank.cu](cluster_rank.cu), [cluster_sync.cu](cluster_sync.cu), [cluster_launch.cu](cluster_launch.cu), [device_allocation.cu](../../cutlass/runtime/device_allocation.cu)

- [ ] [cutlass::ClusterLauncher::launch · 显式提交集群 kernel 参数](cluster_launcher_launch.cu)
  - `cutlass::ClusterLauncher::launch` 用宿主端参数地址数组提交 CUDA kernel, 并指定 grid、block、cluster 与流.
  - 由包含两个 block 的集群写出参数与 block 编号, 核对传入的标量与指针.
  - 先修 [cluster_launch.cu](cluster_launch.cu), [device_allocation.cu](../../cutlass/runtime/device_allocation.cu)

- [ ] [SM90_TMA_LOAD_MULTICAST_4D · 向两个块多播 4 维张量的一块](tma_multicast_4d.cu)
  - `SM90_TMA_LOAD_MULTICAST_4D` 向两个块多播 4 维张量的一块
  - 通过带填充的轴步长保留各轴. 从 (0, 1, 1, 1) 加载 16 个 float, 核对全局偏移 672 开始的元素.掩码 0b11 指定的两个线程块分别等待屏障并校验各自的副本.
  - 两个多播目的块各启动一个 warp.
  - CUDA 目标架构 `sm_90a`
  - 先修 [tma_multicast_3d.cu](tma_multicast_3d.cu), [load_4d.cu](../tma/load_4d.cu)

- [ ] [SM90_TMA_LOAD_MULTICAST_5D · 向两个块多播 5 维张量的一块](tma_multicast_5d.cu)
  - `SM90_TMA_LOAD_MULTICAST_5D` 向两个块多播 5 维张量的一块
  - 通过带填充的轴步长保留各轴. 从 (0, 1, 1, 1, 1) 加载 16 个 float, 核对全局偏移 2720 开始的元素.掩码 0b11 指定的两个线程块分别等待屏障并校验各自的副本.
  - 两个多播目的块各启动一个 warp.
  - CUDA 目标架构 `sm_90a`
  - 先修 [tma_multicast_4d.cu](tma_multicast_4d.cu), [load_5d.cu](../tma/load_5d.cu)

- [ ] [pipeline_init_arrive_relaxed · 开始等待流水线初始化同步](pipeline_init_arrive_relaxed.cu)
  - `pipeline_init_arrive_relaxed` 开始等待流水线初始化同步
  - 分别运行单 CTA 与双 CTA 集群. 发布共享屏障初始化并调用 arrive. 同步完成后验证本地或对端到达能翻转屏障相位.
  - 双 CTA 路径的每个线程块只启动一个 warp.
  - CUDA 目标架构 `sm_90a`
  - 先修 [cluster_sync.cu](cluster_sync.cu), [cluster_rank.cu](cluster_rank.cu), [cluster_launch.cu](cluster_launch.cu), [cluster_wait.cu](cluster_wait.cu), [cluster_barrier.cu](../../cutlass/pipeline/cluster_barrier.cu)

- [ ] [pipeline_init_wait · 等待流水线初始化同步完成](pipeline_init_wait.cu)
  - `pipeline_init_wait` 等待流水线初始化同步完成
  - 对单 CTA 使用块级同步, 双 CTA 则等待先前发出的集群 arrive. 以本地或对端屏障的到达与等待验证初始化已经发布.
  - 双 CTA 路径的每个线程块只启动一个 warp.
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_init_arrive_relaxed.cu](pipeline_init_arrive_relaxed.cu)

- [ ] [ColumnsPerAllocationSlice · 读取 Tensor Memory 分配粒度](tmem_columns_per_slice.cu)
  - `ColumnsPerAllocationSlice` 读取 Tensor Memory 分配粒度
  - 单 CTA 和双 CTA 分配器均以 32 列为最小分配切片. 用该粒度检查 64 列对应两个切片.
  - CUDA 目标架构 `sm_90a`
  - 先修 [tmem_allocator_2sm.cu](tmem_allocator_2sm.cu)
