# 流水线状态

先用槽号和相位定位当前缓冲区. 再用单个 warp 观察谁发起传输, 谁等待, 何时能复用槽位. 同步操作由实际屏障完成.

- [ ] [PipelineState - 构造流水线游标](pipeline_state.cu)
  - `PipelineState` 保存固定槽数的流水线游标, 支持默认和显式构造及递增.
  - 默认构造零起点游标, 也可指定槽号, 相位和累计计数. 递增游标更新状态, 不执行数据传输.
  - 先修 无

- [ ] [PipelineState::index - 两个槽交替](pipeline_state_index.cu)
  - `PipelineState::index` 两个槽交替, 槽号序列为 0, 1, 0, 1.
  - 两个槽交替, 槽号序列为 0, 1, 0, 1.
  - 先修 [pipeline_state.cu](pipeline_state.cu)

- [ ] [PipelineState::phase - 每绕过所有槽位翻转相位](pipeline_state_phase.cu)
  - `PipelineState::phase` 每绕过所有槽位翻转相位, 双槽每两步翻转一次.
  - 每绕过所有槽位翻转相位, 双槽每两步翻转一次.
  - 先修 [pipeline_state.cu](pipeline_state.cu)

- [ ] [PipelineState::count - 计数不会随槽号回绕](pipeline_state_count.cu)
  - `PipelineState::count` 计数不会随槽号回绕, 每递增一次累计计数加一.
  - 计数不会随槽号回绕, 每递增一次累计计数加一.
  - 先修 [pipeline_state.cu](pipeline_state.cu)

- [ ] [PipelineState::advance - 一次跨过多个槽](pipeline_state_advance.cu)
  - `PipelineState::advance` 将游标推进给定的步数并更新三个状态字段.
  - 三槽游标由 (1,0,1) 前进 5 步跨越两圈, 到达 (0,0,6).
  - 先修 [pipeline_state_index.cu](pipeline_state_index.cu), [pipeline_state_phase.cu](pipeline_state_phase.cu), [pipeline_state_count.cu](pipeline_state_count.cu)

- [ ] [NumThreadsPerWarp - 一个 warp 的线程数](warp_size.cpp)
  - `NumThreadsPerWarp` 给出一个 warp 的固定线程数.
  - 每线程持有 4 个元素时, 一个 warp 共持有 128 个元素.
  - 先修 无

- [ ] [NumThreadsPerWarpGroup - 一个 warpgroup 的线程数](warpgroup_size.cpp)
  - `NumThreadsPerWarpGroup` 给出 Hopper 矩阵指令的协作组大小.
  - 128 个线程组成 4 个 warp.
  - 先修 [warp_size.cpp](warp_size.cpp)

- [ ] [canonical_warp_idx_sync - 获得块内一致的 warp 编号](warp_idx.cu)
  - `canonical_warp_idx_sync` 在一维线程块中, 让同一 warp 的线程得到相同的 warp 编号.
  - 这里特意使用两个 warp, 检查跨过线程 31 后编号由 0 变为 1.
  - 需要两个 warp 才能比较编号 0 和 1.
  - 先修 [warp_size.cpp](warp_size.cpp)

- [ ] [canonical_warp_group_idx - 获得块内 warpgroup 编号](group_idx.cu)
  - `canonical_warp_group_idx` 按每组 128 个线程返回组号.
  - 同一组的 4 个 warp 编号不同, 但组号均为 0.
  - 使用完整的 4 个 warp 验证它们共享一个组号.
  - 先修 [warp_idx.cu](warp_idx.cu), [warpgroup_size.cpp](warpgroup_size.cpp)

- [ ] [elect_one_sync - 从一个 warp 选出发起者](elect.cu)
  - `elect_one_sync` 在共同参与的线程中选出一个执行者, 不依赖其具体 lane 编号.
  - 全部 32 个线程参与投票. 选中位的数量恰好为 1.
  - 先修 无

- [ ] [组合 - 按到达数完成连续两个屏障相位](cluster_barrier.cu)
  - 32 个线程每人到达一次, 先后完成相位 0 和相位 1.
  - 先修 [cluster_barrier_wait.cu](../../cute/arch/cluster_barrier_wait.cu)

- [ ] [NamedBarrier - 保存屏障编号与参与线程数](named_barrier.cu)
  - `NamedBarrier` 保存参与线程数和用户屏障编号, 以便后续同步操作重用.
  - 用户屏障构造函数接受参与线程数和用户编号. 一个 warp 的线程数为 32, 用户编号从 0 开始.
  - 先修 无

- [ ] [PipelineTmaAsync - 定义多槽 TMA 流水线类型](pipeline_tma_async.cu)
  - `PipelineTmaAsync` 用每槽一对屏障管理异步传输和槽位复用. Params 指定事务字节数, 生产者和消费者.
  - 两槽流水线拥有两槽的游标类型和共享屏障存储类型. 后续依次配置角色, 参与者和事务大小.
  - 先修 [pipeline_state.cu](pipeline_state.cu), [cluster_barrier.cu](cluster_barrier.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu)

- [ ] [Pipeline::ThreadCategory - 标记流水线线程的参与角色](tma_thread_category.cu)
  - `Pipeline::ThreadCategory` role 字段区分生产者, 消费者, 双角色和不参与线程, 参数默认角色为 NonParticipant.
  - TMA 流水线的 Params 默认 NonParticipant, 使用四个枚举值配置线程角色. PipelineAsync 使用相同角色语义.
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu)

- [ ] [PipelineTmaAsync::Params::transaction_bytes - 每次 TMA 事务等待的字节数, 与槽数无关](tma_transaction_bytes.cu)
  - `PipelineTmaAsync::Params::transaction_bytes` 每次 TMA 事务等待的字节数, 与槽数无关.
  - 每次 TMA 事务等待的字节数, 与槽数无关.
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu)

- [ ] [PipelineTmaAsync::Params::num_consumers - 指定消费端参加释放屏障的线程数](tma_num_consumers.cu)
  - `PipelineTmaAsync::Params::num_consumers` 指定消费端参加释放屏障的线程数.
  - 指定消费端参加释放屏障的线程数.
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu)

- [ ] [PipelineTmaAsync::Params::is_leader - 一个 warp 中只有 lane 0 被标记为登记事务的 leader](tma_is_leader.cu)
  - `PipelineTmaAsync::Params::is_leader` 一个 warp 中只有 lane 0 被标记为登记事务的 leader.
  - 一个 warp 中只有 lane 0 被标记为登记事务的 leader.
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu)

- [ ] [PipelineTmaAsync::SharedStorage::full_barrier_ - 每个槽对应一个 full 屏障, 记录生产完成](tma_full_barriers.cu)
  - `PipelineTmaAsync::SharedStorage::full_barrier_` 每个槽对应一个 full 屏障, 记录生产完成.
  - 每个槽对应一个 full 屏障, 记录生产完成. 两槽对应两个数组元素.
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu)

- [ ] [PipelineTmaAsync::SharedStorage::empty_barrier_ - 每个槽对应一个 empty 屏障, 记录消费释放](tma_empty_barriers.cu)
  - `PipelineTmaAsync::SharedStorage::empty_barrier_` 每个槽对应一个 empty 屏障, 记录消费释放.
  - 每个槽对应一个 empty 屏障, 记录消费释放. 两槽对应两个数组元素.
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu)

- [ ] [make_producer_start_state - 从空槽开始写](producer_start.cu)
  - `make_producer_start_state` 初始化生产游标, 使它在第一次使用槽位时与默认消费游标处于相反相位.
  - 两个游标起点都是槽 0. 写游标初始相位为 1, 读游标为 0.
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [pipeline_state_phase.cu](pipeline_state_phase.cu)

- [ ] [producer_get_barrier - 取当前槽的传输屏障](producer_get_barrier.cu)
  - `producer_get_barrier` 返回与生产游标对应的满槽屏障地址, 可传给 TMA 加载.
  - 切换到另一槽后地址不同, 绕回第一槽时地址相同而相位发生变化.
  - 先修 [producer_start.cu](producer_start.cu), [make_shape.cu](../../cute/layout/make_shape.cu), [pipeline_state_phase.cu](pipeline_state_phase.cu), [tma_thread_category.cu](tma_thread_category.cu), [tma_transaction_bytes.cu](tma_transaction_bytes.cu), [tma_num_consumers.cu](tma_num_consumers.cu), [tma_is_leader.cu](tma_is_leader.cu)

- [ ] [producer_acquire - 等待可写槽位](producer_acquire.cu)
  - `producer_acquire` 等待空槽屏障并由 leader 登记本轮预期字节数. 此调用不会自动推进游标.
  - 把事务字节数设为 0 以隔离屏障行为. 第一次取得空槽后槽号仍为 0.
  - 先修 [producer_start.cu](producer_start.cu), [make_shape.cu](../../cute/layout/make_shape.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [pipeline_state_phase.cu](pipeline_state_phase.cu), [tma_thread_category.cu](tma_thread_category.cu), [tma_transaction_bytes.cu](tma_transaction_bytes.cu), [tma_num_consumers.cu](tma_num_consumers.cu), [tma_is_leader.cu](tma_is_leader.cu)

- [ ] [consumer_wait - 等待当前槽完成事务](consumer_wait.cu)
  - `consumer_wait` 等待满槽屏障达到当前读相位, 不主动释放槽位.
  - 零字节事务由 leader 的到达完成, 所有消费者返回时读游标仍是初值.
  - 先修 [producer_acquire.cu](producer_acquire.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [pipeline_state_phase.cu](pipeline_state_phase.cu), [tma_thread_category.cu](tma_thread_category.cu), [tma_transaction_bytes.cu](tma_transaction_bytes.cu), [tma_num_consumers.cu](tma_num_consumers.cu), [tma_is_leader.cu](tma_is_leader.cu)

- [ ] [consumer_release - 通知生产者允许复用槽位](consumer_release.cu)
  - `consumer_release` 消费者完成读取后, 向空槽屏障发送到达信号.
  - 两个槽循环使用 5 次. 所有 32 个消费者都释放后, 生产者才能再次获得同一槽.
  - 先修 [consumer_wait.cu](consumer_wait.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [tma_thread_category.cu](tma_thread_category.cu), [tma_transaction_bytes.cu](tma_transaction_bytes.cu), [tma_num_consumers.cu](tma_num_consumers.cu), [tma_is_leader.cu](tma_is_leader.cu)

- [ ] [producer_tail - 退出前等所有槽释放](producer_tail.cu)
  - `producer_tail` 从下一写入位置开始, 等待每个槽的空槽屏障. 参数按值传递.
  - 最后一次释放并递增游标后等待, 返回时调用方的游标仍指向槽 1.
  - 先修 [consumer_release.cu](consumer_release.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [tma_thread_category.cu](tma_thread_category.cu), [tma_transaction_bytes.cu](tma_transaction_bytes.cu), [tma_num_consumers.cu](tma_num_consumers.cu), [tma_is_leader.cu](tma_is_leader.cu)

- [ ] [组合 - 按事务完成信号复用两个槽位](tma_pipeline.cu)
  - 每轮只提交一个 1024 字节的加载. 全部线程等到写入完成才读取共享张量.
  - 三轮依次使用槽 0,1,0. 释放前清空该槽, 确认第三轮重新写入了数据.
  - 先修 [tma_partition.cu](../../cute/tma/tma_partition.cu), [with.cu](../../cute/arch/with.cu), [producer_get_barrier.cu](producer_get_barrier.cu), [producer_tail.cu](producer_tail.cu), [fence_view_async_shared.cu](../../cute/arch/fence_view_async_shared.cu)

- [ ] [PipelineAsync - 用两组屏障管理普通共享内存槽](pipeline_async.cu)
  - `PipelineAsync` full 屏障通知消费者可读, empty 屏障通知生产者可重用槽位.
  - 用 2 个槽交接 3 次. 验证第一次与第三次使用相同槽位, 且每轮读取对应的值.
  - 先修 [producer_get_barrier.cu](producer_get_barrier.cu), [consumer_release.cu](consumer_release.cu), [cluster_barrier.cu](cluster_barrier.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [pipeline_state_phase.cu](pipeline_state_phase.cu), [tma_thread_category.cu](tma_thread_category.cu)

- [ ] [producer_commit - 向消费者发布当前槽](producer_commit.cu)
  - `producer_commit` 为当前写阶段的 full 屏障记一次生产者到达.
  - 写槽, 提交, 等待并读取, 连续交接 3 次. 每轮核对读到的是当前值.
  - 先修 [pipeline_async.cu](pipeline_async.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [pipeline_state_phase.cu](pipeline_state_phase.cu), [tma_thread_category.cu](tma_thread_category.cu)

- [ ] [BarrierStatus - 表示屏障探测的结果](barrier_status.cu)
  - `BarrierStatus` 用枚举区分当前阶段已完成和仍须等待.
  - 把布尔探测结果转换成枚举并验证已完成和未完成两种情况.
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [ConsumerToken - 把探测状态交给消费者](consumer_token.cu)
  - `ConsumerToken` 保存消费者探测某一阶段时取得的屏障状态, 可传给后续等待操作.
  - 从两种 BarrierStatus 构造令牌, 分别验证其比较结果.
  - CUDA 目标架构 `sm_90a`
  - 先修 [barrier_status.cu](barrier_status.cu)

- [ ] [consumer_try_wait - 取得槽位等待令牌](consumer_try_wait.cu)
  - `consumer_try_wait` 尝试等待当前读槽, 把令牌传给 consumer_wait 以保证最终可读.
  - 提交前得到 WaitAgain, 提交后用同一令牌完成等待, 再检查得到 WaitDone. 验证 2 个槽经过 3 次交接.
  - 先修 [producer_commit.cu](producer_commit.cu), [consumer_token.cu](consumer_token.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [pipeline_state_phase.cu](pipeline_state_phase.cu), [tma_thread_category.cu](tma_thread_category.cu)

- [ ] [cutlass::Barrier - 全局计数信号量类型](global_barrier.cu)
  - `cutlass::Barrier` 用设备全局内存中的标志在两个 CTA 之间发布和等待数据.
  - cutlass::Barrier 是使用 CTA 同步策略的全局计数信号量类型; 默认计数初值为零.
  - 先修 无

- [ ] [NamedBarrier::arrive - 让生产 warp 到达后继续](named_barrier_arrive.cu)
  - `NamedBarrier::arrive` 发送到达信号. 同一编号的等待方仍需满足参与线程数.
  - 生产 warp 写入共享内存, 到达后继续. 消费 warp 等待相同编号后检查数据.
  - 生产 warp 和等待的消费 warp 各自参与同一个命名屏障.
  - 先修 [named_barrier.cu](named_barrier.cu)

- [ ] [ReservedNamedBarriers - 区分库保留编号与用户屏障编号](reserved_named_barriers.cpp)
  - `ReservedNamedBarriers` 枚举列出 CUTLASS 各子系统使用的命名屏障以及用户编号的起点.
  - 核对转置和尾处理使用不同保留编号, 两者都在用户起点之前.
  - 先修 [named_barrier.cu](named_barrier.cu)

- [ ] [NamedBarrier::sync - 在指定编号屏障同步](named_barrier_sync.cu)
  - `NamedBarrier::sync` 让指定数量的线程在同一编号的命名屏障汇合.
  - 32 个线程各写一格, 同步后读取相邻线程写入的值.
  - 重载可接收 ReservedNamedBarriers 枚举值, 使用库保留的屏障编号; 第二次同步后读取另一个 lane 发布的值.
  - 先修 [named_barrier.cu](named_barrier.cu), [reserved_named_barriers.cpp](reserved_named_barriers.cpp)

- [ ] [cutlass::detail::SyncwarpSync - 使用 warp 同步策略](syncwarp_sync.cu)
  - `cutlass::detail::SyncwarpSync` GenericBarrier 可选的 warp 同步策略.
  - SyncwarpSync 是不保存数据的同步策略类型, 可以作为 GenericBarrier 的同步策略模板实参.
  - 先修 无

- [ ] [SyncwarpSync::sync - 同步同一 warp 的线程](syncwarp_sync_member.cu)
  - `SyncwarpSync::sync` 策略类的静态同步成员, 执行 warp 范围的同步.
  - 每个线程写共享内存, 策略同步后检查相邻 lane 的值.
  - 先修 [syncwarp_sync.cu](syncwarp_sync.cu)

- [ ] [GenericBarrier - 选择 warp 内同步策略传递全局标志](generic_warp_barrier.cu)
  - `GenericBarrier` 全局标志的原子发布与读取保持不变. Sync 策略指定 CTA 内由哪些线程同步.
  - 选择 SyncwarpSync 得到 warp 级同步信号量类型, 与默认 CTA 同步的 cutlass::Barrier 类型不同.
  - 先修 [global_barrier.cu](global_barrier.cu), [syncwarp_sync_member.cu](syncwarp_sync_member.cu)

- [ ] [GenericBarrier::arrive_inc - 递增全局计数以发布数据](generic_barrier_arrive_inc.cu)
  - `GenericBarrier::arrive_inc` 指定计数位置和增量, 组内同步后由 leader 原子递增.
  - 一个 warp 把编号 1 的标志从 3 增到 5, 其他编号不变.
  - 先修 [generic_warp_barrier.cu](generic_warp_barrier.cu)

- [ ] [GenericBarrier::wait_eq - 等待全局计数等于指定编号](generic_barrier_wait_eq.cu)
  - `GenericBarrier::wait_eq` 等待指定计数等于目标值, 等待不改变计数.
  - 两个 CTA 各用一个 warp. 生产者写入并发布计数, 消费者等待后核对, 重复等待不会递减计数.
  - 先修 [generic_barrier_arrive_inc.cu](generic_barrier_arrive_inc.cu)

- [ ] [ClusterBarrier::try_wait - 探测共享屏障的相位是否已结束](cluster_barrier_try_wait.cu)
  - `ClusterBarrier::try_wait` 对给定相位发起一次带有限等待的探测并返回是否完成.
  - 检查同一个屏障在唯一一次到达之前和之后返回不同结果.
  - 先修 [cluster_barrier.cu](cluster_barrier.cu), [fence_barrier_init.cu](../../cute/arch/fence_barrier_init.cu)

- [ ] [cutlass::arch::synclog_emit_named_barrier_arrive - 记录命名屏障到达事件](synclog_named_barrier_arrive.cu)
  - `cutlass::arch::synclog_emit_named_barrier_arrive` 在同步日志中写入命名屏障的到达记录. 实际同步由单独的屏障指令执行.
  - 一个 warp 最终只写入一条日志. 核对事件类型, 源位置, 参与线程数和屏障编号.
  - CUDA 目标架构 `sm_90a`
  - NVCC 需要 `-rdc=true` 以链接设备变量.
  - 先修 [synclog_setup.cu](../runtime/synclog_setup.cu)

- [ ] [cutlass::arch::synclog_emit_named_barrier_arrive_and_wait - 记录命名屏障到达并等待事件](synclog_named_barrier_arrive_and_wait.cu)
  - `cutlass::arch::synclog_emit_named_barrier_arrive_and_wait` 在同步日志中写入命名屏障的到达并等待记录. 实际同步由单独的屏障指令执行.
  - 一个 warp 最终只写入一条日志. 核对事件类型, 源位置, 参与线程数和屏障编号.
  - CUDA 目标架构 `sm_90a`
  - NVCC 需要 `-rdc=true` 以链接设备变量.
  - 先修 [synclog_setup.cu](../runtime/synclog_setup.cu)

- [ ] [PipelineTransactionAsync - 验证生产者到达与事务字节计数](pipeline_transaction_async.cu)
  - `PipelineTransactionAsync` 通过事务屏障管理生产者写入, 等待事务字节清零后允许消费者访问共享内存.
  - 用两个槽交接三次, 模拟共享写入的事务完成, 验证尚欠字节时消费者仍需等待.
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_async.cu](pipeline_async.cu), [tma_thread_category.cu](tma_thread_category.cu), [consumer_try_wait.cu](consumer_try_wait.cu), [producer_commit.cu](producer_commit.cu), [complete_transaction.cu](../../cute/arch/complete_transaction.cu), [arrive_and_expect_tx.cu](../../cute/arch/arrive_and_expect_tx.cu), [pipeline_state_index.cu](pipeline_state_index.cu), [tma_transaction_bytes.cu](tma_transaction_bytes.cu)

- [ ] [FullBarrier - 识别流水线满槽屏障](full_barrier.cu)
  - `FullBarrier` 识别流水线满槽屏障
  - 普通异步流水线的满槽使用 ClusterBarrier. 支持事务的流水线用 ClusterTransactionBarrier 追踪完成字节数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_transaction_async.cu](pipeline_transaction_async.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu), [cluster_barrier.cu](cluster_barrier.cu)

- [ ] [EmptyBarrier - 识别流水线空槽屏障](empty_barrier.cu)
  - `EmptyBarrier` 识别流水线空槽屏障
  - 普通流水线与事务流水线的空槽都用 ClusterBarrier. 每个流水线槽位各持有一个.
  - CUDA 目标架构 `sm_90a`
  - 先修 [full_barrier.cu](full_barrier.cu)

- [ ] [NamedBarrier::arrive_and_wait - 在同一命名屏障到达并等待其他 warp](named_barrier_arrive_and_wait.cu)
  - `NamedBarrier::arrive_and_wait` 在同一命名屏障到达并等待其他 warp
  - 两个 warp 分别写入共享内存的不同区域. 经过同一个屏障后, 读取对方的写入值.
  - 两个 warp 必须在同一个命名屏障交换共享内存数据.
  - CUDA 目标架构 `sm_90a`
  - 先修 [named_barrier.cu](named_barrier.cu), [named_barrier_arrive.cu](named_barrier_arrive.cu)

- [ ] [NumWarpsPerWarpGroup - 读取 warpgroup 的 warp 数量](warps_per_warpgroup.cpp)
  - `NumWarpsPerWarpGroup` 读取 warpgroup 的 warp 数量
  - Hopper 一个 warpgroup 有 4 个 warp, 等于 128 个线程除以 32.
  - 先修 [warp_size.cpp](warp_size.cpp), [warpgroup_size.cpp](warpgroup_size.cpp)

- [ ] [initialize_barrier_array_pair_aligned - 批量初始化每个流水线槽的成对屏障](initialize_barrier_array_pair_aligned.cu)
  - `initialize_barrier_array_pair_aligned` 批量初始化每个流水线槽的成对屏障
  - 两个槽位的 full/empty 屏障各需一次到达; 单 warp 逐个完成事务后等待对应相位.
  - CUDA 目标架构 `sm_90a`
  - 先修 [cluster_barrier.cu](cluster_barrier.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu), [elect.cu](elect.cu), [fence_barrier_init.cu](../../cute/arch/fence_barrier_init.cu), [arrive_and_expect_tx.cu](../../cute/arch/arrive_and_expect_tx.cu)

- [ ] [PipelineAsync::Params::producer_arv_count - 配置 full 屏障的生产到达次数](pipeline_async_producer_arv_count.cu)
  - `PipelineAsync::Params::producer_arv_count` 配置 full 屏障的生产到达次数
  - 32 个生产线程分别写入一格. 收到全部 32 次到达后, 一个消费者读取全部数据并释放槽位; 两轮均复用同一槽.
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_async.cu](pipeline_async.cu), [producer_commit.cu](producer_commit.cu), [consumer_release.cu](consumer_release.cu), [producer_acquire.cu](producer_acquire.cu), [consumer_wait.cu](consumer_wait.cu), [tma_thread_category.cu](tma_thread_category.cu)

- [ ] [PipelineAsync::Params::consumer_arv_count - 配置 empty 屏障的消费到达次数](pipeline_async_consumer_arv_count.cu)
  - `PipelineAsync::Params::consumer_arv_count` 配置 empty 屏障的消费到达次数
  - 一个生产线程写入 32 个值, 32 个消费者各自读取并到达. 释放满 32 次后, 下一轮才可复用同一槽.
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_async.cu](pipeline_async.cu), [producer_commit.cu](producer_commit.cu), [consumer_release.cu](consumer_release.cu), [producer_acquire.cu](producer_acquire.cu), [consumer_wait.cu](consumer_wait.cu), [tma_thread_category.cu](tma_thread_category.cu)

- [ ] [elect_one_leader_sync - 取得 warp 中被选中的线程及其 lane 编号](elect_one_leader_sync.cu)
  - `elect_one_leader_sync` 取得 warp 中被选中的线程及其 lane 编号
  - 整个 warp 同步选出一个线程, 选中的 lane 编号与投票掩码一致, 每个参与线程都能读取这个编号.
  - CUDA 目标架构 `sm_90a`
  - 先修 [elect.cu](elect.cu)

- [ ] [ClusterBarrier::test_wait - 非阻塞查询屏障相位完成状态](cluster_barrier_test_wait.cu)
  - `ClusterBarrier::test_wait` 非阻塞查询屏障相位完成状态
  - 一次到达之前查询返回未完成, 完成该相位后查询返回已完成.
  - CUDA 目标架构 `sm_90a`
  - 先修 [cluster_barrier.cu](cluster_barrier.cu), [cluster_barrier_try_wait.cu](cluster_barrier_try_wait.cu), [fence_barrier_init.cu](../../cute/arch/fence_barrier_init.cu)
