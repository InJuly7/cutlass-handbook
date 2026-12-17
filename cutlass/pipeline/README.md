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

- [ ] [NamedBarrierManager · 协调一次到达计数](named_barrier_manager.cu)
  - `NamedBarrierManager` 为一组线程管理具名屏障和全局内存中的计数存储. 可递增某个标志并等待它等于期望值.
  - 一个 warp 共同递增标志 3 次, 每轮结束时计数增加 1.
  - 先修 [named_barrier.cu](named_barrier.cu)

- [ ] [NamedBarrierManager::wait_eq · 按运行期编号选择命名屏障](named_barrier_manager_wait_eq.cu)
  - `NamedBarrierManager::wait_eq` 按运行期编号选择命名屏障
  - 每次由一个 warp 用运行期编号选择两个屏障之一。分别等待计数 3 和 5，核对两组读值及等待后的计数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [named_barrier_manager.cu](named_barrier_manager.cu)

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

- [ ] [OrderedSequenceBarrier · 让两个 warp 按顺序交接同一个槽](ordered_sequence_barrier.cu)
  - `OrderedSequenceBarrier` 按 group id 在参与组之间传递当前阶段的执行权. wait 等本组, arrive 释放下一组并推进阶段.
  - 一个共享槽连续复用三轮. warp 0 发出数据后 warp 1 才读并回写, warp 0 在下一轮看到对应回执.
  - 需要两个 warp 分别模拟前后两个参与组, 才能验证交接与循环复用.
  - 先修 [cluster_barrier.cu](cluster_barrier.cu), [pipeline_state.cu](pipeline_state.cu)

- [ ] [wait_eq_reset · 消费到达计数并清零](global_barrier_wait_eq_reset.cu)
  - `wait_eq_reset` CUTLASS 通用 CTA 标志在达到期望计数时原子地消费该计数, 将标志复位为 0.
  - 两个 CTA 交接两轮. 第一轮计数为 1, 第二轮计数为 2. 等待结束后两个标志都回到初始值.
  - 两个 CTA 交接独立的到达计数, 每个 CTA 一个 warp.
  - 先修 [global_barrier.cu](global_barrier.cu)

- [ ] [NamedBarrier::arrive · 让生产 warp 到达后继续](named_barrier_arrive.cu)
  - `NamedBarrier::arrive` 发送到达信号. 同一编号的等待方仍需满足参与线程数.
  - 生产 warp 写入共享内存, 到达后继续. 消费 warp 等待相同编号后检查数据.
  - 生产 warp 和等待的消费 warp 各自参与同一个命名屏障.
  - 先修 [named_barrier.cu](named_barrier.cu)

- [ ] [canonical_warp_idx · 分支中读取块内的 warp 编号](canonical_warp_idx.cu)
  - `canonical_warp_idx` 按一维线程编号算 warp 编号, 无需 warp 内线程同时进入调用.
  - 两个 warp 的指定 lane 分别进入分支并验证得到 0 或 1.
  - 对照同一线程块的两个 warp, 验证分支中返回各自的编号.
  - 先修 [warp_idx.cu](warp_idx.cu)

- [ ] [ReservedNamedBarriers · 区分库保留编号与用户屏障编号](reserved_named_barriers.cpp)
  - `ReservedNamedBarriers` 枚举列出 CUTLASS 各子系统使用的命名屏障以及用户编号的起点.
  - 核对 TMEM 分配和尾处理选择不同保留编号, 两者都在用户起点之前.
  - 先修 [named_barrier.cu](named_barrier.cu)

- [ ] [GenericBarrier · 选择 warp 内同步策略传递全局标志](generic_warp_barrier.cu)
  - `GenericBarrier` 全局标志的原子发布与读取保持不变. Sync 策略指定 CTA 内由哪些线程同步.
  - 两个 CTA 各用一个 warp. 生产 warp 写入后发布标志, 消费 warp 等待并逐项核对.
  - 先修 [global_barrier.cu](global_barrier.cu)

- [ ] [GenericBarrier::wait_eq · 等待计数达到指定值并保留计数](global_barrier_wait_eq.cu)
  - `GenericBarrier::wait_eq` 等待计数达到指定值并保留计数
  - 一个 warp 将第二个计数从 3 加到 5。连续两次等待 5，核对全部线程读到 5，且第一个计数始终为 7。
  - CUDA 目标架构 `sm_90a`
  - 先修 [generic_warp_barrier.cu](generic_warp_barrier.cu)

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

- [ ] [cutlass::McastDirection · 选择参与同步的行和列](mcast_direction.cu)
  - `cutlass::McastDirection` 用行、列或二者的并集选择 TMA 多播的同步范围.
  - 对相同的 cluster 和 CTA 核对行、列及并集对应的到达位掩码, 确认交叉位置只占一位.
  - CUDA 目标架构 `sm_90a`
  - 先修 [make_shape.cpp](../../cute/layout/make_shape.cpp)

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

- [ ] [producer_expect_transaction · 验证生产者到达与事务字节计数](producer_expect_transaction.cu)
  - `producer_expect_transaction` 在 PipelineTransactionAsync 上先登记本阶段的预期字节，再通过 producer_commit 提交生产者到达。
  - 先提交到达，再显式完成字节计数，消费者在两个条件都满足后才能取走数据。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_transaction_async.cu](pipeline_transaction_async.cu)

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

- [ ] [PipelineTmaTransformAsync · 配置 Blackwell 流水线](pipeline_tma_transform_async.cu)
  - `PipelineTmaTransformAsync` 在 TMA 生产者和元素转换消费者之间管理共享内存槽，保留事务屏障及处理组形状。
  - 核对阶段数、事务屏障类型和两个 CTA 的处理组形状。
  - CUDA 目标架构 `sm_100a`
  - 先修 [pipeline_state.cu](pipeline_state.cu), [shape.cpp](../../cute/layout/shape.cpp), [pipeline_tma_async.cu](pipeline_tma_async.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu), [size.cpp](../../cute/layout/size.cpp), [full_barrier.cu](full_barrier.cu)

- [ ] [PipelineUmmaConsumerAsync · 配置 Blackwell 流水线](pipeline_umma_consumer_async.cu)
  - `PipelineUmmaConsumerAsync` 在普通异步生产者与 UMMA 消费者之间交接共享槽。消费者通过 UMMA 完成通知释放槽位。
  - 检查该流水线沿用 PipelineAsync 存储，且记录 UMMA 双 CTA 的形状。
  - CUDA 目标架构 `sm_100a`
  - 先修 [pipeline_state.cu](pipeline_state.cu), [shape.cpp](../../cute/layout/shape.cpp), [pipeline_async.cu](pipeline_async.cu), [size.cpp](../../cute/layout/size.cpp)

- [ ] [PipelineTmaUmmaAsync · 配置 Blackwell 流水线](pipeline_tma_umma_async.cu)
  - `PipelineTmaUmmaAsync` 把 TMA 的事务完成同步给 UMMA 消费者，并按 MMA 使用的 CTA 组释放空槽。
  - 检查双 CTA 配置的形状与事务屏障，验证循环阶段状态。
  - CUDA 目标架构 `sm_100a`
  - 先修 [pipeline_state.cu](pipeline_state.cu), [shape.cpp](../../cute/layout/shape.cpp), [pipeline_tma_async.cu](pipeline_tma_async.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu), [size.cpp](../../cute/layout/size.cpp), [full_barrier.cu](full_barrier.cu)

- [ ] [PipelineCLCFetchAsync · 配置 Blackwell 流水线](pipeline_clc_fetch_async.cu)
  - `PipelineCLCFetchAsync` 用事务屏障跟踪 Cluster Launch Control 异步响应，空槽屏障等待读取者释放。
  - 核对两类共享屏障和循环阶段状态，响应处理可按槽复用。
  - CUDA 目标架构 `sm_100a`
  - 先修 [pipeline_state.cu](pipeline_state.cu), [shape.cpp](../../cute/layout/shape.cpp), [cluster_barrier.cu](cluster_barrier.cu), [transaction_barrier.cu](../../cute/arch/transaction_barrier.cu), [empty_barrier.cu](empty_barrier.cu)

- [ ] [arrive_range_inc · 由多个线程分别更新一段到达计数](barrier_arrive_range_inc.cu)
  - `arrive_range_inc` 同步参与线程后，选中的每个线程增加一个不同的全局标记。
  - 单 warp 更新起始位置为 3 的四个标记，每个增加 2，范围之外保留原值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [global_barrier.cu](global_barrier.cu)

- [ ] [ProducerToken · 用令牌传递生产者试等结果](producer_token.cu)
  - `ProducerToken` 用令牌传递生产者试等结果
  - 构造 WaitAgain 和 WaitDone 两种令牌. 核对其状态和同类令牌的比较结果.
  - CUDA 目标架构 `sm_90a`
  - 先修 [barrier_status.cu](barrier_status.cu)

- [ ] [producer_try_acquire · 试等流水线空槽](producer_try_acquire.cu)
  - `producer_try_acquire` 试等流水线空槽
  - 确认初始槽可取. 写过一整圈后, 未消费的槽返回 WaitAgain, 释放后同一位置可重新取得.
  - CUDA 目标架构 `sm_90a`
  - 先修 [producer_commit.cu](producer_commit.cu), [producer_token.cu](producer_token.cu), [consumer_release.cu](consumer_release.cu)

- [ ] [ProducerBarrierType · 查询生产者屏障的底层字类型](producer_barrier_type.cu)
  - `ProducerBarrierType` 查询生产者屏障的底层字类型
  - 在 TMA 流水线中, 获取生产者屏障指针的接口返回 ProducerBarrierType*, 指向 64 位事务屏障存储.
  - CUDA 目标架构 `sm_90a`
  - 先修 [producer_get_barrier.cu](producer_get_barrier.cu)

- [ ] [ConsumerBarrierType · 查询消费者用于归还空槽的屏障字类型](consumer_barrier_type.cu)
  - `ConsumerBarrierType` 查询消费者用于归还空槽的屏障字类型
  - 从事务流水线读取消费者屏障的字类型并与空槽屏障声明的存储类型比较.
  - CUDA 目标架构 `sm_90a`
  - 先修 [empty_barrier.cu](empty_barrier.cu)

- [ ] [PipelineEmpty · 在共用代码中使用零槽流水线](pipeline_empty.cu)
  - `PipelineEmpty` 在共用代码中使用零槽流水线
  - 实例化零槽流水线, 一个 warp 调用成对的生产与消费接口, 并验证状态始终停在初值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [producer_commit.cu](producer_commit.cu), [consumer_release.cu](consumer_release.cu)

- [ ] [PipelineUmmaAsync · 给 UMMA 生产者绑定完成通知](pipeline_umma_async.cu)
  - `PipelineUmmaAsync` 给 UMMA 生产者绑定完成通知
  - 比较单 CTA 和双 CTA 配置的 Atom 形状. 两者都复用同槽数的异步流水线存储.
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_async.cu](pipeline_async.cu), [shape.cpp](../../cute/layout/shape.cpp), [size.cpp](../../cute/layout/size.cpp)

- [ ] [init_barriers · 显式初始化流水线的屏障](init_barriers.cu)
  - `init_barriers` 显式初始化流水线的屏障
  - 先构造对象并关闭自动初始化, 再建立屏障. 完成一次共享槽的生产、消费与归还.
  - CUDA 目标架构 `sm_90a`
  - 先修 [producer_commit.cu](producer_commit.cu), [consumer_release.cu](consumer_release.cu)

- [ ] [init_masks · 延迟构造 UMMA 双 CTA 完成掩码](init_umma_masks.cu)
  - `init_masks` 延迟构造 UMMA 双 CTA 完成掩码
  - 关闭构造时的掩码计算, 通过 2×2 集群的 CTA 坐标补齐掩码. 编译双 CTA 的生产者提交通知.
  - CUDA 目标架构 `sm_100a`
  - 验证方式为编译生成 PTX.
  - 先修 [pipeline_umma_async.cu](pipeline_umma_async.cu), [producer_commit.cu](producer_commit.cu)

- [ ] [PipelineTmaStore · 复用环形共享槽并等待 TMA 写回](pipeline_tma_store.cu)
  - `PipelineTmaStore` 复用环形共享槽并等待 TMA 写回
  - 连续写出五个 tile, 循环复用两个共享槽. 等待所有批次后核对五段全局内存.
  - CUDA 目标架构 `sm_90a`
  - 先修 [producer_commit.cu](producer_commit.cu), [producer_tail.cu](producer_tail.cu), [bulk_copy_s2g.cu](../../cute/tma/bulk_copy_s2g.cu)

- [ ] [SequenceDepth · 读取有序流水线的循环槽深度](ordered_sequence_depth.cu)
  - `SequenceDepth` 读取有序流水线的循环槽深度
  - 同样分三个组交接时, 两种深度分别生成 2 与 4 个待轮转槽.
  - CUDA 目标架构 `sm_90a`
  - 先修 [ordered_sequence_barrier.cu](ordered_sequence_barrier.cu)

- [ ] [SequenceLength · 读取接力顺序中的组数](ordered_sequence_length.cu)
  - `SequenceLength` 读取接力顺序中的组数
  - 保持槽深度为 2, 将接力组数从 2 改为 3. 组数变化由 SequenceLength 反映.
  - CUDA 目标架构 `sm_90a`
  - 先修 [ordered_sequence_depth.cu](ordered_sequence_depth.cu)

- [ ] [OrderedSequenceBarrierSharedStorage · 读取有序流水线的屏障存储形状](ordered_sequence_shared_storage.cu)
  - `OrderedSequenceBarrierSharedStorage` 读取有序流水线的屏障存储形状
  - 用 2 个循环槽和 3 个接力组构造存储. 检查两个数组维度以及对应的 OrderedSequenceBarrier 存储类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [ordered_sequence_length.cu](ordered_sequence_length.cu)

- [ ] [PipelineTmaAsync::Stages · 从 Hopper TMA 流水线取得槽数](pipeline_tma_async_stages.cu)
  - `PipelineTmaAsync::Stages` 从 Hopper TMA 流水线取得槽数
  - 一个 warp 根据公开的 3 个槽构造游标。前进 4 次后，核对槽号为 1 且相位翻转。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_tma_async.cu](pipeline_tma_async.cu), [pipeline_state.cu](pipeline_state.cu)

- [ ] [PipelineAsync::Stages · 从异步流水线取得槽数](pipeline_async_stages.cu)
  - `PipelineAsync::Stages` 从异步流水线取得槽数
  - 一个 warp 用公开的 2 个槽构造与流水线一致的游标。检查游标前进 3 次后的槽号和相位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [pipeline_async.cu](pipeline_async.cu), [pipeline_state.cu](pipeline_state.cu)

- [ ] [PipelineUmmaAsync::Stages · 从 UMMA 流水线取得槽数](pipeline_umma_async_stages.cu)
  - `PipelineUmmaAsync::Stages` 从 UMMA 流水线取得槽数
  - 用公开的 3 个槽构造与流水线一致的游标。使用编译期断言比较游标类型。
  - CUDA 目标架构 `sm_100a`
  - 先修 [pipeline_umma_async.cu](pipeline_umma_async.cu), [pipeline_state.cu](pipeline_state.cu)

- [ ] [PipelineTmaUmmaAsync::Stages · 从 TMA 到 UMMA 的流水线取得槽数](pipeline_tma_umma_async_stages.cu)
  - `PipelineTmaUmmaAsync::Stages` 从 TMA 到 UMMA 的流水线取得槽数
  - 用公开的 4 个槽构造与流水线一致的游标。使用编译期断言比较游标类型。
  - CUDA 目标架构 `sm_100a`
  - 先修 [pipeline_tma_umma_async.cu](pipeline_tma_umma_async.cu), [pipeline_state.cu](pipeline_state.cu)
