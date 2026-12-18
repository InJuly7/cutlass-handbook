# 流水线状态

先用槽号和相位定位当前缓冲区. 再用单个 warp 观察谁发起传输、谁等待、何时能复用槽位. 同步操作由实际屏障完成.

- [ ] [PipelineState · 区分槽号与轮次](pipeline_state.cu)
  - `PipelineState` 记录流水线游标, 递增时更新槽号和相位
  - 每次递增切换槽位, 每绕一圈翻转相位. 读写游标独立, 递增操作本身不等待数据.
  - 显式构造 (槽号, 相位, 计数) 后, advance 可以一次跨过多个槽. 从槽 1 前进 5 步恰好跨两圈.
  - 先修 无

- [ ] [NumThreadsPerWarp · 一个 warp 的线程数](warp_size.cpp)
  - `NumThreadsPerWarp` 给出一个 warp 的固定线程数.
  - 每线程持有 4 个元素时, 一个 warp 共持有 128 个元素.
  - 先修 无

- [ ] [NumThreadsPerWarpGroup · 一个 warpgroup 的线程数](warpgroup_size.cpp)
  - `NumThreadsPerWarpGroup` 给出 Hopper 矩阵指令的协作组大小.
  - 128 个线程组成 4 个 warp.
  - 先修 [warp_size.cpp](warp_size.cpp)

- [ ] [canonical_warp_idx_sync · 获得块内一致的 warp 编号](warp_idx.cu)
  - `canonical_warp_idx_sync` 在一维线程块中, 让同一 warp 的线程得到相同的 warp 编号.
  - 这里特意使用两个 warp, 检查跨过线程 31 后编号由 0 变为 1.
  - 需要两个 warp 才能比较编号 0 和 1.
  - 先修 [warp_size.cpp](warp_size.cpp)

- [ ] [canonical_warp_group_idx · 获得块内 warpgroup 编号](group_idx.cu)
  - `canonical_warp_group_idx` 按每组 128 个线程返回组号.
  - 同一组的 4 个 warp 编号不同, 但组号均为 0.
  - 使用完整的 4 个 warp 验证它们共享一个组号.
  - 先修 [warp_idx.cu](warp_idx.cu), [warpgroup_size.cpp](warpgroup_size.cpp)

- [ ] [elect_one_sync · 从一个 warp 选出发起者](elect.cu)
  - `elect_one_sync` 在共同参与的线程中选出一个执行者, 不依赖其具体 lane 编号.
  - 全部 32 个线程参与投票. 选中位的数量恰好为 1.
  - 先修 无

- [ ] [ClusterBarrier · 按到达数完成一个相位](cluster_barrier.cu)
  - `ClusterBarrier` 屏障初始化后, 本相位收到足够的到达信号才能放行等待者.
  - 32 个线程每人到达一次, 先后完成相位 0 和相位 1.
  - 先修 [fence_barrier_init.cu](../../cute/arch/fence_barrier_init.cu)

- [ ] [NamedBarrier · 按编号同步指定数量的线程](named_barrier.cu)
  - `NamedBarrier` sync 接受参与线程数和屏障编号. 同一组线程使用相同的编号和计数.
  - 32 个线程各写一格, 同步后读取相邻线程写入的值.
  - 先修 无

- [ ] [PipelineTmaAsync · 配置流水线的参与者与事务大小](pipeline_tma_async.cu)
  - `PipelineTmaAsync` 用每槽一对屏障管理异步传输和槽位复用. Params 指定事务字节数、生产者和消费者.
  - 两槽流水线的两类屏障各有两个. transaction_bytes 是一次加载的字节数, 无需乘以槽数.
  - 先修 [pipeline_state.cu](pipeline_state.cu), [cluster_barrier.cu](cluster_barrier.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu)

- [ ] [make_producer_start_state · 从空槽开始写](producer_start.cu)
  - `make_producer_start_state` 初始化生产游标, 使它在第一次使用槽位时与默认消费游标处于相反相位.
  - 两个游标起点都是槽 0. 写游标初始相位为 1, 读游标为 0.
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu)

- [ ] [producer_get_barrier · 取当前槽的传输屏障](producer_get_barrier.cu)
  - `producer_get_barrier` 返回与生产游标对应的满槽屏障地址, 可传给 TMA 加载.
  - 切换到另一槽后地址不同, 绕回第一槽时地址相同而相位发生变化.
  - 先修 [producer_start.cu](producer_start.cu), [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [producer_acquire · 等待可写槽位](producer_acquire.cu)
  - `producer_acquire` 等待空槽屏障并由 leader 登记本轮预期字节数. 此调用不会自动推进游标.
  - 把事务字节数设为 0 以隔离屏障行为. 第一次取得空槽后槽号仍为 0.
  - 先修 [producer_start.cu](producer_start.cu), [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [consumer_wait · 等待当前槽完成事务](consumer_wait.cu)
  - `consumer_wait` 等待满槽屏障达到当前读相位, 不主动释放槽位.
  - 零字节事务由 leader 的到达完成, 所有消费者返回时读游标仍是初值.
  - 先修 [producer_acquire.cu](producer_acquire.cu)

- [ ] [consumer_release · 通知生产者允许复用槽位](consumer_release.cu)
  - `consumer_release` 消费者完成读取后, 向空槽屏障发送到达信号.
  - 两个槽循环使用 5 次. 所有 32 个消费者都释放后, 生产者才能再次获得同一槽.
  - 先修 [consumer_wait.cu](consumer_wait.cu)

- [ ] [producer_tail · 退出前等所有槽释放](producer_tail.cu)
  - `producer_tail` 从下一写入位置开始, 等待每个槽的空槽屏障. 参数按值传递.
  - 最后一次释放并递增游标后等待, 返回时调用方的游标仍指向槽 1.
  - 先修 [consumer_release.cu](consumer_release.cu)

- [ ] [组合 · 按事务完成信号复用两个槽位](tma_pipeline.cu)
  - 每轮只提交一个 1024 字节的加载. 全部线程等到写入完成才读取共享张量.
  - 三轮依次使用槽 0,1,0. 释放前清空该槽, 确认第三轮重新写入了数据.
  - 先修 [tma_partition.cu](../../cute/tma/tma_partition.cu), [with.cu](../../cute/arch/with.cu), [producer_get_barrier.cu](producer_get_barrier.cu), [producer_tail.cu](producer_tail.cu), [copy.cpp](../../cute/algorithm/copy.cpp), [fence_view_async_shared.cu](../../cute/arch/fence_view_async_shared.cu)

- [ ] [PipelineAsync · 用两组屏障管理普通共享内存槽](pipeline_async.cu)
  - `PipelineAsync` full 屏障通知消费者可读, empty 屏障通知生产者可重用槽位.
  - 用 2 个槽交接 3 次. 验证第一次与第三次使用相同槽位, 且每轮读取对应的值.
  - 先修 [producer_get_barrier.cu](producer_get_barrier.cu), [consumer_release.cu](consumer_release.cu), [cluster_barrier.cu](cluster_barrier.cu)

- [ ] [producer_commit · 向消费者发布当前槽](producer_commit.cu)
  - `producer_commit` 为当前写阶段的 full 屏障记一次生产者到达.
  - 写槽、提交、等待并读取, 连续交接 3 次. 每轮核对读到的是当前值.
  - 先修 [pipeline_async.cu](pipeline_async.cu)

- [ ] [BarrierStatus · 表示屏障探测的结果](barrier_status.cu)
  - `BarrierStatus` 用枚举区分当前阶段已完成和仍须等待。
  - 把布尔探测结果转换成枚举并验证已完成和未完成两种情况。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [ConsumerToken · 把探测状态交给消费者](consumer_token.cu)
  - `ConsumerToken` 保存消费者探测某一阶段时取得的屏障状态，可传给后续等待操作。
  - 从两种 BarrierStatus 构造令牌，分别验证其比较结果。
  - CUDA 目标架构 `sm_90a`
  - 先修 [barrier_status.cu](barrier_status.cu)

- [ ] [consumer_try_wait · 取得槽位等待令牌](consumer_try_wait.cu)
  - `consumer_try_wait` 尝试等待当前读槽, 把令牌传给 consumer_wait 以保证最终可读.
  - 提交前得到 WaitAgain, 提交后用同一令牌完成等待, 再检查得到 WaitDone. 验证 2 个槽经过 3 次交接.
  - 先修 [producer_commit.cu](producer_commit.cu), [consumer_token.cu](consumer_token.cu)

- [ ] [cutlass::Barrier · 用全局计数器交接已就绪的数据](global_barrier.cu)
  - `cutlass::Barrier` 用设备全局内存中的标志在两个 CTA 之间发布和等待数据.
  - 生产块写入 32 个元素后递增标志. 消费块等待标志到达再逐项读取. 每块只使用一个 warp.
  - 发布与等待分别由两个 CTA 执行. 每个 CTA 只用一个 warp.
  - 先修 无

- [ ] [NamedBarrier::arrive · 让生产 warp 到达后继续](named_barrier_arrive.cu)
  - `NamedBarrier::arrive` 发送到达信号. 同一编号的等待方仍需满足参与线程数.
  - 生产 warp 写入共享内存, 到达后继续. 消费 warp 等待相同编号后检查数据.
  - 生产 warp 和等待的消费 warp 各自参与同一个命名屏障.
  - 先修 [named_barrier.cu](named_barrier.cu)

- [ ] [ReservedNamedBarriers · 区分库保留编号与用户屏障编号](reserved_named_barriers.cpp)
  - `ReservedNamedBarriers` 枚举列出 CUTLASS 各子系统使用的命名屏障以及用户编号的起点.
  - 核对转置和尾处理使用不同保留编号，两者都在用户起点之前。
  - 先修 [named_barrier.cu](named_barrier.cu)

- [ ] [GenericBarrier · 选择 warp 内同步策略传递全局标志](generic_warp_barrier.cu)
  - `GenericBarrier` 全局标志的原子发布与读取保持不变. Sync 策略指定 CTA 内由哪些线程同步.
  - 两个 CTA 各用一个 warp. 生产 warp 写入后发布标志, 消费 warp 等待并逐项核对.
  - 先修 [global_barrier.cu](global_barrier.cu)

- [ ] [ClusterBarrier::try_wait · 探测共享屏障的相位是否已结束](cluster_barrier_try_wait.cu)
  - `ClusterBarrier::try_wait` 对给定相位发起一次带有限等待的探测并返回是否完成.
  - 检查同一个屏障在唯一一次到达之前和之后返回不同结果.
  - 先修 [cluster_barrier.cu](cluster_barrier.cu), [fence_barrier_init.cu](../../cute/arch/fence_barrier_init.cu)

- [ ] [cutlass::arch::synclog_emit_named_barrier_arrive · 记录命名屏障到达事件](synclog_named_barrier_arrive.cu)
  - `cutlass::arch::synclog_emit_named_barrier_arrive` 在同步日志中写入命名屏障的到达记录. 实际同步由单独的屏障指令执行.
  - 一个 warp 最终只写入一条日志. 核对事件类型、源位置、参与线程数和屏障编号.
  - CUDA 目标架构 `sm_90a`
  - NVCC 需要 `-rdc=true` 以链接设备变量.
  - 先修 [synclog_setup.cu](../runtime/synclog_setup.cu)

- [ ] [cutlass::arch::synclog_emit_named_barrier_arrive_and_wait · 记录命名屏障到达并等待事件](synclog_named_barrier_arrive_and_wait.cu)
  - `cutlass::arch::synclog_emit_named_barrier_arrive_and_wait` 在同步日志中写入命名屏障的到达并等待记录. 实际同步由单独的屏障指令执行.
  - 一个 warp 最终只写入一条日志. 核对事件类型、源位置、参与线程数和屏障编号.
  - CUDA 目标架构 `sm_90a`
  - NVCC 需要 `-rdc=true` 以链接设备变量.
  - 先修 [synclog_setup.cu](../runtime/synclog_setup.cu)

- [ ] [Pipeline::ThreadCategory · 标记流水线线程的参与角色](tma_thread_category.cu)
  - `Pipeline::ThreadCategory` role 字段区分生产者、消费者、双角色和不参与线程，参数默认角色为 NonParticipant。
  - 分别检查 PipelineTmaAsync 和 PipelineAsync 的线程角色及默认配置。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu), [pipeline_async.cu](pipeline_async.cu)

- [ ] [PipelineTransactionAsync · 验证生产者到达与事务字节计数](pipeline_transaction_async.cu)
  - `PipelineTransactionAsync` 通过事务屏障管理生产者写入，等待事务字节清零后允许消费者访问共享内存。
  - 用两个槽交接三次，模拟共享写入的事务完成，验证尚欠字节时消费者仍需等待。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_async.cu](pipeline_async.cu), [tma_thread_category.cu](tma_thread_category.cu), [consumer_try_wait.cu](consumer_try_wait.cu), [producer_commit.cu](producer_commit.cu), [complete_transaction.cu](../../cute/arch/complete_transaction.cu)

- [ ] [FullBarrier · 识别流水线满槽屏障](full_barrier.cu)
  - `FullBarrier` 识别流水线满槽屏障
  - 普通异步流水线的满槽使用 ClusterBarrier. 支持事务的流水线用 ClusterTransactionBarrier 追踪完成字节数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_transaction_async.cu](pipeline_transaction_async.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu), [cluster_barrier.cu](cluster_barrier.cu)

- [ ] [EmptyBarrier · 识别流水线空槽屏障](empty_barrier.cu)
  - `EmptyBarrier` 识别流水线空槽屏障
  - 普通流水线与事务流水线的空槽都用 ClusterBarrier. 每个流水线槽位各持有一个.
  - CUDA 目标架构 `sm_90a`
  - 先修 [full_barrier.cu](full_barrier.cu)

- [ ] [NamedBarrier::arrive_and_wait · 在同一命名屏障到达并等待其他 warp](named_barrier_arrive_and_wait.cu)
  - `NamedBarrier::arrive_and_wait` 在同一命名屏障到达并等待其他 warp
  - 两个 warp 分别写入共享内存的不同区域。经过同一个屏障后，读取对方的写入值。
  - 两个 warp 必须在同一个命名屏障交换共享内存数据。
  - CUDA 目标架构 `sm_90a`
  - 先修 [named_barrier.cu](named_barrier.cu), [named_barrier_arrive.cu](named_barrier_arrive.cu)

- [ ] [NumWarpsPerWarpGroup · 读取 warpgroup 的 warp 数量](warps_per_warpgroup.cpp)
  - `NumWarpsPerWarpGroup` 读取 warpgroup 的 warp 数量
  - Hopper 一个 warpgroup 有 4 个 warp，等于 128 个线程除以 32。
  - 先修 [warp_size.cpp](warp_size.cpp), [warpgroup_size.cpp](warpgroup_size.cpp)

- [ ] [initialize_barrier_array_pair_aligned · 批量初始化每个流水线槽的成对屏障](initialize_barrier_array_pair_aligned.cu)
  - `initialize_barrier_array_pair_aligned` 批量初始化每个流水线槽的成对屏障
  - 两个槽位的 full/empty 屏障各需一次到达；单 warp 逐个完成事务后等待对应相位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [cluster_barrier.cu](cluster_barrier.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu), [elect.cu](elect.cu), [fence_barrier_init.cu](../../cute/arch/fence_barrier_init.cu)

- [ ] [PipelineAsync::Params::producer_arv_count · 配置 full 屏障的生产到达次数](pipeline_async_producer_arv_count.cu)
  - `PipelineAsync::Params::producer_arv_count` 配置 full 屏障的生产到达次数
  - 32 个生产线程分别写入一格。收到全部 32 次到达后，一个消费者读取全部数据并释放槽位；两轮均复用同一槽。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_async.cu](pipeline_async.cu), [producer_commit.cu](producer_commit.cu), [consumer_release.cu](consumer_release.cu), [producer_acquire.cu](producer_acquire.cu), [consumer_wait.cu](consumer_wait.cu)

- [ ] [PipelineAsync::Params::consumer_arv_count · 配置 empty 屏障的消费到达次数](pipeline_async_consumer_arv_count.cu)
  - `PipelineAsync::Params::consumer_arv_count` 配置 empty 屏障的消费到达次数
  - 一个生产线程写入 32 个值，32 个消费者各自读取并到达。释放满 32 次后，下一轮才可复用同一槽。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_async.cu](pipeline_async.cu), [producer_commit.cu](producer_commit.cu), [consumer_release.cu](consumer_release.cu), [producer_acquire.cu](producer_acquire.cu), [consumer_wait.cu](consumer_wait.cu)

- [ ] [elect_one_leader_sync · 取得 warp 中被选中的线程及其 lane 编号](elect_one_leader_sync.cu)
  - `elect_one_leader_sync` 取得 warp 中被选中的线程及其 lane 编号
  - 整个 warp 同步选出一个线程，选中的 lane 编号与投票掩码一致，每个参与线程都能读取这个编号。
  - CUDA 目标架构 `sm_90a`
  - 先修 [elect.cu](elect.cu)

- [ ] [ClusterBarrier::test_wait · 非阻塞查询屏障相位完成状态](cluster_barrier_test_wait.cu)
  - `ClusterBarrier::test_wait` 非阻塞查询屏障相位完成状态
  - 一次到达之前查询返回未完成，完成该相位后查询返回已完成。
  - CUDA 目标架构 `sm_90a`
  - 先修 [cluster_barrier.cu](cluster_barrier.cu), [cluster_barrier_try_wait.cu](cluster_barrier_try_wait.cu), [fence_barrier_init.cu](../../cute/arch/fence_barrier_init.cu)
