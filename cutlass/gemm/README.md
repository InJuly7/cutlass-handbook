# 设备接口参数

每次只改变调用中的一个环节. 实际设备算子的线程数量由库配置决定.

- [ ] [mx_float8_t · 绑定数据类型与缩放类型](mx_float8_t.cpp)
  - `mx_float8_t` 为主循环构建器同时提供 MXFP8 的数据元素类型与缩放因子类型。
  - 核对 DataType 为 float_e4m3_t，ScaleFactorType 为 float_ue8m0_t。
  - 先修 [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [float_ue8m0_t.cpp](../numeric/float_ue8m0_t.cpp)

- [ ] [device::Gemm · 绑定输入输出类型](device_gemm.cu)
  - `device::Gemm` 由元素类型和布局实例化可在主机端调用的矩阵乘对象
  - 本例用 float 累加, A 和 B 都按列主序解释.
  - 先修 [column_major.cpp](../layout/column_major.cpp)

- [ ] [Gemm::Arguments · 绑定形状和步长](gemm_arguments.cu)
  - `Gemm::Arguments` 将问题形状、矩阵引用和缩放因子打包为一次调用的参数
  - 形状按 M,N,K 排列, 两个列主序输入分别使用 M 和 K 作为主维步长.
  - 先修 [device_gemm.cu](device_gemm.cu), [gemm_coord.cpp](../layout/gemm_coord.cpp)

- [ ] [Status · 区分成功和失败](status.cpp)
  - `Status` CUTLASS 接口返回的状态码, 需要与 kSuccess 比较.
  - 参数无效时不能按成功处理.
  - 先修 无

- [ ] [can_implement · 检查给定参数](can_implement.cu)
  - `can_implement` 检查当前配置能否处理给定参数
  - 对当前标量布局做参数检查, 不启动设备操作. 通过检查不代表主机指针可供设备使用.
  - 先修 [gemm_arguments.cu](gemm_arguments.cu), [status.cpp](status.cpp)

- [ ] [get_workspace_size · 查询工作区字节数](get_workspace_size.cu)
  - `get_workspace_size` 查询额外存储字节数
  - 本例没有拆分 K, 不需要额外工作区.
  - 先修 [gemm_arguments.cu](gemm_arguments.cu)

- [ ] [device_memory::allocation · 按元素数量申请设备存储](allocation.cu)
  - `device_memory::allocation` 在对象生存期内持有设备存储, 析构时释放
  - 申请 4 个 int. get() 提供设备指针, count 为元素数.
  - 先修 [get_workspace_size.cu](get_workspace_size.cu)

- [ ] [initialize · 准备设备端参数](initialize.cu)
  - `initialize` 绑定本次参数和工作区
  - 一次初始化绑定三个设备指针, 不提交运行.
  - 先修 [can_implement.cu](can_implement.cu), [get_workspace_size.cu](get_workspace_size.cu), [allocation.cu](allocation.cu)

- [ ] [run · 提交已经初始化的操作](run.cu)
  - `run` 启动已初始化的操作
  - 同步后检查 8 个输出. beta 为 -1, 因此每个输出都减去原值 5.
  - 先修 [initialize.cu](initialize.cu)

- [ ] [GemmUniversalMode · 选择单次、批量或分组调用](universal_mode.cpp)
  - `GemmUniversalMode` 控制设备算子如何解释问题数量和批次跨度.
  - kGemm 用于单问题, kBatched 用批次跨度, kArray 用指针数组, kGrouped 允许每组问题各自的形状, kGemmSplitKParallel 让 K 切片分别产生部分和并再归约.
  - 先修 无

- [ ] [device::GemmUniversal · 配置通用调用模式](gemm_universal.cu)
  - `device::GemmUniversal` 通过模式参数选择通用设备矩阵乘的调用方式
  - kGemm 的第三个参数是拆分数. 设为 1 时不拆 K. 这里只查询工作区.
  - 先修 [run.cu](run.cu), [row_major.cpp](../layout/row_major.cpp), [universal_mode.cpp](universal_mode.cpp)

- [ ] [GemmUniversal::Arguments · 绑定通用 GEMM 的批次地址](gemm_universal_arguments.cu)
  - `GemmUniversal::Arguments` 将调用模式、问题形状、批次数和四个矩阵的地址与步长绑定到一次设备 GEMM.
  - 验证批次步长与矩阵行步长独立保存. A 的两批数据之间留有填充, B 的零批次步长让两批引用同一地址.
  - 先修 [gemm_universal.cu](gemm_universal.cu)

- [ ] [组合 · 验证矩阵跨度与行步长](universal_call.cu)
  - kGemm 的第三个参数设为 1, 表示不拆 K. batch_stride 跨矩阵, leading dimension 跨行
  - can_implement 后查询工作区, initialize 再运行. C 和 D 分开存放, 检查 C 保持不变
  - 先修 [gemm_universal.cu](gemm_universal.cu)

- [ ] [StageCountAutoCarveout · 预留共享存储容量](stage_count.cu)
  - `StageCountAutoCarveout` 为其他共享存储预留容量后推导级数
  - 模板实参的单位为字节. 4096 表示先扣除 4 KiB.
  - 先修 无

- [ ] [Sm80 · 目标架构标签](sm80.cpp)
  - `Sm80` 为模板选择最低计算能力, 不读取当前 GPU.
  - kMinComputeCapability 以主版本乘 10 加次版本表示.
  - 先修 无

- [ ] [Sm90 · 目标架构标签](sm90.cpp)
  - `Sm90` 为模板选择最低计算能力, 不读取当前 GPU.
  - kMinComputeCapability 以主版本乘 10 加次版本表示.
  - 先修 无

- [ ] [Sm100 · 为 Blackwell 数据中心模板提供 SM100 资源上限](sm100.cpp)
  - `Sm100` 为 Blackwell 数据中心模板提供 SM100 资源上限。
  - 验证标签计算能力为 100，并读取共享内存字节数与张量内存列数。
  - 先修 无

- [ ] [Sm103 · 用独立的 SM103 类型参与模板选择](sm103.cpp)
  - `Sm103` 用独立的 SM103 类型参与模板选择。
  - 验证 SM103 的计算能力为 103，类型与 SM100 不同，共享内存和张量内存配额相同。
  - 先修 [sm100.cpp](sm100.cpp)

- [ ] [Sm120 · 为 Blackwell SM120 模板提供适用的共享内存上限](sm120.cpp)
  - `Sm120` 为 Blackwell SM120 模板提供适用的共享内存上限。
  - 验证标签计算能力为 120，且 101376 字节的共享内存配额小于 SM100。
  - 直接读取 sm120_smem_capacity_bytes 时，与架构标签给出的共享内存配额相等。
  - 先修 [sm100.cpp](sm100.cpp)

- [ ] [OpClassTensorOp · 选择张量核心操作类别](tensor_op.cu)
  - `OpClassTensorOp` 指定使用 Tensor Core 操作类别, 具体指令由其他模板参数决定.
  - 这是不持有数值的类型标签.
  - 先修 无

- [ ] [OpClassBlockScaledTensorOp · 选择带块尺度的 Tensor Core 操作类别](block_scaled_tensor_op.cpp)
  - `OpClassBlockScaledTensorOp` 选择带块尺度的 Tensor Core 操作类别
  - 用编译期分派识别块缩放标签。两个标签都没有运行期字段，块缩放标签单独进入需要输入尺度的分支。
  - 先修 [tensor_op.cu](tensor_op.cu)

- [ ] [OpClassSparseTensorOp · 选择结构化稀疏 Tensor Core 操作类别](op_class_sparse_tensor_op.cpp)
  - `OpClassSparseTensorOp` 用类型标签向构建器指定结构化稀疏主循环，模板配置决定具体架构和指令。
  - 以编译期重载核对稀疏操作标签与普通 TensorOp 标签可分别进行类型分派。
  - 先修 [tensor_op.cu](tensor_op.cu)

- [ ] [OpClassBlockScaledSparseTensorOp · 选择带块尺度的稀疏 Tensor Core 操作类别](op_class_block_scaled_sparse_tensor_op.cpp)
  - `OpClassBlockScaledSparseTensorOp` 用类型标签选择同时使用结构化稀疏元数据和输入块尺度的主循环类别。
  - 用编译期重载区分稀疏带尺度、稀疏和带尺度三个操作类别。
  - 先修 [op_class_sparse_tensor_op.cpp](op_class_sparse_tensor_op.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [EpilogueTileAuto · 自动选择尾处理的分块形状](epilogue_tile.cu)
  - `EpilogueTileAuto` 把尾处理的分块形状交给构建器在编译期选择.
  - 该标签没有运行时字段. 具体选择还取决于架构和输入类型.
  - 先修 无

- [ ] [EpilogueScheduleAuto · 自动选择尾处理的调度方式](epilogue_schedule.cu)
  - `EpilogueScheduleAuto` 把尾处理的调度方式交给构建器在编译期选择.
  - 该标签没有运行时字段. 具体选择还取决于架构和输入类型.
  - 先修 无

- [ ] [KernelScheduleAuto · 自动选择主循环的调度方式](kernel_schedule.cu)
  - `KernelScheduleAuto` 把主循环的调度方式交给构建器在编译期选择.
  - 该标签没有运行时字段. 具体选择还取决于架构和输入类型.
  - 先修 无

- [ ] [CollectiveBuilder · 选择主循环和尾处理类型](collective_builder.cu)
  - `CollectiveBuilder` 根据类型、架构和分块配置选择主循环或尾处理类型
  - 先取得尾处理的共享存储大小，再供主循环推导缓冲级数。A、B 对齐参数以元素数计，核对 16 字节等于 8 个 FP16 元素。
  - 先修 [stage_count.cu](stage_count.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [half_t.cpp](../numeric/half_t.cpp), [make_shape.cpp](../../cute/layout/make_shape.cpp), [sm90.cpp](sm90.cpp), [tensor_op.cu](tensor_op.cu), [epilogue_tile.cu](epilogue_tile.cu), [epilogue_schedule.cu](epilogue_schedule.cu), [kernel_schedule.cu](kernel_schedule.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [kernel::GemmUniversal · 组合主循环和尾处理](kernel_universal.cu)
  - `kernel::GemmUniversal` 将问题形状与两个协作组件绑定为内核类型
  - 四个维度依次为 M,N,K 和批次. 内核保留主循环与尾处理类型.
  - 先修 [collective_builder.cu](collective_builder.cu)

- [ ] [GemmUniversalAdapter · 包装内核类型](universal_adapter.cu)
  - `GemmUniversalAdapter` 将内核类型包装为设备调用接口
  - 适配器保留被包装的内核类型, 提供调用参数类型.
  - 先修 [kernel_universal.cu](kernel_universal.cu), [gemm_universal.cu](gemm_universal.cu)

- [ ] [GemmUniversal::ProblemShape · 从内核取得问题形状类型](kernel_problem_shape.cu)
  - `GemmUniversal::ProblemShape` 从内核取得问题形状类型
  - 用内核的公开形状类型构造 (M,N,K,L)，验证运行时批次与 tile 尺寸相互独立。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu), [get.cpp](../../cute/layout/get.cpp)

- [ ] [GemmUniversal::CollectiveMainloop · 从内核取得主循环类型](kernel_collective_mainloop.cu)
  - `GemmUniversal::CollectiveMainloop` 从内核取得主循环类型
  - 用内核导出的类型取回构建器生成的主循环，并验证它携带完整的参数类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu)

- [ ] [GemmUniversal::CollectiveEpilogue · 从内核取得尾处理类型](kernel_collective_epilogue.cu)
  - `GemmUniversal::CollectiveEpilogue` 从内核取得尾处理类型
  - 用内核导出的类型取回构建器生成的尾处理，并验证它保留尾处理的共享内存类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu)

- [ ] [GemmUniversalAdapter::GemmKernel · 从设备适配器取得绑定的内核](adapter_gemm_kernel.cu)
  - `GemmUniversalAdapter::GemmKernel` 从设备适配器取得绑定的内核
  - 从适配器恢复 kernel 类型，并以恢复后的类型读取问题形状。
  - CUDA 目标架构 `sm_90a`
  - 先修 [universal_adapter.cu](universal_adapter.cu), [kernel_problem_shape.cu](kernel_problem_shape.cu)

- [ ] [GemmUniversalAdapter::CollectiveMainloop · 从设备适配器取得主循环](adapter_collective_mainloop.cu)
  - `GemmUniversalAdapter::CollectiveMainloop` 从设备适配器取得主循环
  - 确认设备层公开的主循环与 kernel 携带的主循环属于同一个类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [universal_adapter.cu](universal_adapter.cu), [kernel_collective_mainloop.cu](kernel_collective_mainloop.cu)

- [ ] [GemmUniversalAdapter::CollectiveEpilogue · 从设备适配器取得尾处理](adapter_collective_epilogue.cu)
  - `GemmUniversalAdapter::CollectiveEpilogue` 从设备适配器取得尾处理
  - 确认设备层公开的尾处理与 kernel 携带的尾处理属于同一个类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [universal_adapter.cu](universal_adapter.cu), [kernel_collective_epilogue.cu](kernel_collective_epilogue.cu)

- [ ] [GemmUniversal::StrideA · 取得 A 的内核步长类型](kernel_stride_a.cu)
  - `GemmUniversal::StrideA` 取得 A 的内核步长类型
  - 以 M、K、批次 为坐标顺序构造紧密步长，分别检查三个轴的元素偏移。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu), [make_cute_packed_stride.cpp](../layout/make_cute_packed_stride.cpp), [make_shape.cpp](../../cute/layout/make_shape.cpp), [get.cpp](../../cute/layout/get.cpp)

- [ ] [GemmUniversal::StrideB · 取得 B 的内核步长类型](kernel_stride_b.cu)
  - `GemmUniversal::StrideB` 取得 B 的内核步长类型
  - 以 N、K、批次 为坐标顺序构造紧密步长，分别检查三个轴的元素偏移。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu), [make_cute_packed_stride.cpp](../layout/make_cute_packed_stride.cpp), [make_shape.cpp](../../cute/layout/make_shape.cpp), [get.cpp](../../cute/layout/get.cpp)

- [ ] [GemmUniversal::StrideC · 取得 C 的内核步长类型](kernel_stride_c.cu)
  - `GemmUniversal::StrideC` 取得 C 的内核步长类型
  - 以 M、N、批次 为坐标顺序构造紧密步长，分别检查三个轴的元素偏移。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu), [make_cute_packed_stride.cpp](../layout/make_cute_packed_stride.cpp), [make_shape.cpp](../../cute/layout/make_shape.cpp), [get.cpp](../../cute/layout/get.cpp)

- [ ] [GemmUniversal::StrideD · 取得 D 的内核步长类型](kernel_stride_d.cu)
  - `GemmUniversal::StrideD` 取得 D 的内核步长类型
  - 以 M、N、批次 为坐标顺序构造紧密步长，分别检查三个轴的元素偏移。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu), [make_cute_packed_stride.cpp](../layout/make_cute_packed_stride.cpp), [make_shape.cpp](../../cute/layout/make_shape.cpp), [get.cpp](../../cute/layout/get.cpp)

- [ ] [HostTensor · 同时持有主机和设备存储](host_tensor.cu)
  - `HostTensor` 同时持有主机和设备存储.
  - 构造 1×1 的缓冲区, 容量为一个元素.
  - 先修 [row_major.cpp](../layout/row_major.cpp)

- [ ] [host_data · 取得主机副本的起始指针](host_data.cu)
  - `host_data` 取得主机副本的起始指针.
  - 通过指针改写主机值, 再次访问仍读到 9.
  - 先修 [host_tensor.cu](host_tensor.cu)

- [ ] [device_data · 取得设备副本的起始指针](device_data.cu)
  - `device_data` 取得设备副本的起始指针.
  - 设备地址与主机副本不同. 不在主机上解引用设备指针.
  - 先修 [host_data.cu](host_data.cu)

- [ ] [sync_device · 把主机副本复制到设备](sync_device.cu)
  - `sync_device` 把主机副本复制到设备.
  - 通过 CUDA 回读设备值, 确认同步后设备中保存了 9.
  - 先修 [device_data.cu](device_data.cu)

- [ ] [sync_host · 从设备恢复主机副本](sync_host.cu)
  - `sync_host` 将设备内容复制到主机缓冲区.
  - 同步到设备后将主机副本改成 0, 再从设备同步回来得到 9.
  - 先修 [sync_device.cu](sync_device.cu)

- [ ] [组合 · 绑定步长并提交适配器](adapter_call.cu)
  - A 和 B 的归约轴长度为 64. 旧 C 值为 3, 所有结果应为 2×64+3.
  - 先修 [universal_adapter.cu](universal_adapter.cu), [make_cute_packed_stride.cpp](../layout/make_cute_packed_stride.cpp), [host_tensor.cu](host_tensor.cu), [sync_host.cu](sync_host.cu)

- [ ] [GemmUniversalAdapter::initialize · 登记工作区和设备参数](adapter_initialize.cu)
  - `GemmUniversalAdapter::initialize` 在提交 kernel 之前绑定参数、准备工作区和 kernel 属性.
  - 对输出写入哨兵值, 验证初始化成功且同步后输出仍保持该值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [adapter_call.cu](adapter_call.cu)

- [ ] [GemmUniversalAdapter::run · 启动已登记的设备操作](adapter_run.cu)
  - `GemmUniversalAdapter::run` 使用适配器保存的参数启动 kernel. 参数有效时可重复提交.
  - 保持形状、步长和设备指针固定, 只更新 A 缓冲区内容. 第二次 run 读到新的 A 并覆盖整个输出.
  - CUDA 目标架构 `sm_90a`
  - 先修 [adapter_initialize.cu](adapter_initialize.cu)

- [ ] [GemmShape · 静态块的三个轴](gemm_shape.cu)
  - `GemmShape` 把 M,N,K 三个常量编码成分块类型
  - 类型中的常量给出 128×64×32 的块形状.
  - 先修 [gemm_coord.cpp](../layout/gemm_coord.cpp)

- [ ] [LinearCombination · 每次处理的元素数](linear_combination.cu)
  - `LinearCombination` 描述按缩放系数组合累加值与旧输出的尾处理操作
  - 模板中的 8 指定一次处理 8 个半精度输出.
  - 先修 [half_t.cpp](../numeric/half_t.cpp)

- [ ] [ScaleType · 控制尾处理是否读取 C](scale_type.cu)
  - `ScaleType` 为线程级线性组合选择缩放方式，决定是否需要 C 及其系数。
  - 用相同的累加值和缩放因子核对常规缩放、C 不乘 beta、只使用 alpha 和直接输出累加值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](linear_combination.cu)

- [ ] [GroupScheduleMode · 分组调度发生在哪里](group_schedule.cu)
  - `GroupScheduleMode` 选择在设备端调度, 或先在主机预计算每个块处理的问题.
  - kDeviceOnly 和 kHostPrecompute 是不同的选择.
  - 先修 无

- [ ] [GemmBatchedIdentityThreadblockSwizzle · 从矩阵尺寸得到块网格](batched_swizzle.cu)
  - `GemmBatchedIdentityThreadblockSwizzle` 沿行列方向向上取整, 用第三个坐标表示批次.
  - 用 4×4 的块处理 9×5 矩阵, 两个批次需要 3×2×2 个块.
  - 先修 [gemm_coord.cpp](../layout/gemm_coord.cpp)

- [ ] [ComplexTransform · 输入是否需要共轭](complex_transform.cpp)
  - `ComplexTransform` 用 kNone 表示无需共轭, kConjugate 表示取共轭.
  - 实数输入的示例选用 kNone.
  - 先修 无

- [ ] [DefaultGemmGrouped · 选择分组内核](default_gemm_grouped.cu)
  - `DefaultGemmGrouped` 从模板配置得到分组计算的内核类型
  - 通过 GemmKernel 取得设备调度的分组内核类型.
  - 先修 [gemm_shape.cu](gemm_shape.cu), [linear_combination.cu](linear_combination.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [group_schedule.cu](group_schedule.cu), [batched_swizzle.cu](batched_swizzle.cu), [complex_transform.cpp](complex_transform.cpp), [sm80.cpp](sm80.cpp), [tensor_op.cu](tensor_op.cu)

- [ ] [device::GemmGrouped · 为分组内核提供主机接口](device_grouped.cu)
  - `device::GemmGrouped` 包装分组内核, 允许各组使用独立的矩阵形状和指针
  - 检查主机接口提供了打包多组参数的类型.
  - 先修 [default_gemm_grouped.cu](default_gemm_grouped.cu), [gemm_universal.cu](gemm_universal.cu)

- [ ] [sufficient · 估计启动块数](sufficient.cu)
  - `sufficient` 根据问题集合估计所需线程块数
  - 为两组不同形状查询非零的线程块数. 具体数值还取决于设备.
  - 先修 [device_grouped.cu](device_grouped.cu)

- [ ] [组合 · 准备两组形状和指针数组](grouped_call.cu)
  - 两组矩阵各自使用独立步长. 输出分别为 32 和 128.
  - 先修 [sufficient.cu](sufficient.cu)

- [ ] [StageCountAuto · 选择编译期调度策略](stage_auto.cu)
  - `StageCountAuto` 根据主循环的配置自动推导缓冲级数.
  - 策略作为类型参数传入构建器. 本例只检查该类型可实例化.
  - 先修 无

- [ ] [PersistentTileSchedulerSm90Params · SM90 持久调度保存的网格状态](sm90_scheduler_params.cu)
  - `PersistentTileSchedulerSm90Params` 读取 SM90 持久调度的网格状态
  - 默认构造的参数中没有待处理 CTA，也没有准备好的 cluster 网格。实际网格由主机初始化后写入。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [PersistentTileSchedulerSm90StreamKParams · 检查 Stream-K 未初始化时的参数状态](sm90_streamk_scheduler_params.cu)
  - `PersistentTileSchedulerSm90StreamKParams` 检查 Stream-K 未初始化时的参数状态
  - 构造后的工作单元数、Stream-K tile 数为零。用类型断言确认它复用 SM90 普通调度的参数类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm90_scheduler_params.cu](sm90_scheduler_params.cu)

- [ ] [KernelTmaWarpSpecializedCooperative · 选择编译期调度策略](kernel_cooperative.cu)
  - `KernelTmaWarpSpecializedCooperative` 选择由不同 warpgroup 搬运与计算的协作主循环.
  - 策略作为类型参数传入构建器. 本例只检查该类型可实例化.
  - 先修 无

- [ ] [TmaWarpSpecialized · 选择编译期调度策略](epi_tma.cu)
  - `TmaWarpSpecialized` 为尾处理选择按 warp 分工的 TMA 调度.
  - 策略作为类型参数传入构建器. 本例只检查该类型可实例化.
  - 先修 无

- [ ] [TmaWarpSpecializedCooperative · 选择编译期调度策略](epi_tma_cooperative.cu)
  - `TmaWarpSpecializedCooperative` 为尾处理选择协作式的 TMA 调度.
  - 策略作为类型参数传入构建器. 本例只检查该类型可实例化.
  - 先修 无

- [ ] [PersistentScheduler · 选择 SM90 块调度器](persistent_scheduler.cu)
  - `PersistentScheduler` 为 SM90 选择持续处理多个输出块的调度器.
  - 默认 swizzle 上限为 1.
  - 先修 [sm90.cpp](sm90.cpp), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [StreamKScheduler · 选择 SM90 块调度器](streamk_scheduler.cu)
  - `StreamKScheduler` 允许沿 K 拆分工作, 具体分解由调度参数决定.
  - 默认 swizzle 上限为 1. 默认 splits 为 1, 仍可通过调度参数选择分解模式.
  - 先修 [sm90.cpp](sm90.cpp), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [RasterOrderOptions · 选择 GEMM tile 遍历方向](raster_order_options.cu)
  - `RasterOrderOptions` 通过持久调度器的公开类型选择沿 M、沿 N 或按形状自动选择。
  - 用 3 × 8 和 8 × 3 两个 tile 网格核对自动判断，并验证显式方向覆盖判断。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm90_scheduler_params.cu](sm90_scheduler_params.cu)

- [ ] [DecompositionMode · 选择 Stream-K 调度的分解方式](decomposition_mode.cu)
  - `DecompositionMode` 调度参数可选择由启发式决定、按输出 tile 分派、固定 Split-K 或按工作量分派 Stream-K。
  - 核对默认选择以及三个显式模式能分别传入调度参数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_scheduler.cu](streamk_scheduler.cu)

- [ ] [TileScheduler::Arguments · 设置 K 拆分与遍历方向](streamk_arguments.cu)
  - `TileScheduler::Arguments` 传递拆分数、重排上限、块遍历方向和分解模式. 用明确的枚举选择沿 N 遍历与 Split-K.
  - 把两个拆分和沿 N 遍历写到独立的调度参数中. 这里只检查参数, 不运行 GEMM.
  - 先修 [streamk_scheduler.cu](streamk_scheduler.cu), [raster_order_options.cu](raster_order_options.cu), [decomposition_mode.cu](decomposition_mode.cu)

- [ ] [GemmBatched · 分开设置主维步长和批次跨度](gemm_batched.cu)
  - `GemmBatched` 用一个操作处理多个同形矩阵. 主维步长用于矩阵内部, 批次跨度用于跳到下一矩阵.
  - 计算两批 2×2 乘加. A 每批留两个空位, 第一批结果为 4, 第二批为 8.
  - 先修 [run.cu](run.cu), [device_allocation.cu](../runtime/device_allocation.cu), [tensor_ref.cpp](../layout/tensor_ref.cpp)

- [ ] [GemmSplitKParallel · 为 K 分片保留部分结果空间](gemm_splitk_parallel.cu)
  - `GemmSplitKParallel` 将同一输出的归约轴分给多个块, 先写入部分结果, 再归约. 调用方需按参数分配工作区.
  - 查询 2 和 4 个分片的工作区, 核对它随分片数增加. 这里只验证参数与空间.
  - 先修 [get_workspace_size.cu](get_workspace_size.cu), [column_major.cpp](../layout/column_major.cpp)

- [ ] [OpMultiplyAdd · 指定普通乘加运算类别](op_multiply_add.cu)
  - `OpMultiplyAdd` 作为编译期标签传给模板, 选择普通乘加形式.
  - 操作类别可以从设备 GEMM 的公开 Operator 类型取得.
  - 先修 [device_gemm.cu](device_gemm.cu)

- [ ] [OpMultiplyAddFastAccum · 为 FP8 GEMM 选择快速累加运算标签](op_multiply_add_fast_accum.cpp)
  - `OpMultiplyAddFastAccum` 将快速累加类型传给经典 GEMM 配置，具体运算由架构和模板特化决定。
  - 编译期切换模板布尔参数，分别得到普通乘加和快速累加标签。
  - 先修 [op_multiply_add.cu](op_multiply_add.cu)

- [ ] [GemmArray · 用指针表选择每批数据的地址](gemm_array.cu)
  - `GemmArray` 每批矩阵的基地址由指针数组给出. 矩阵内部布局在所有批次间共享.
  - 输入指针表反置两个批次的地址. 主机检查参数保存了指针表次序, 无需构造固定批次跨度.
  - 先修 [gemm_batched.cu](gemm_batched.cu)

- [ ] [Sm75 · 标记 Turing 架构](sm75.cpp)
  - `Sm75` 作为模板架构标签, 标识计算能力 7.5.
  - 检查架构标签中的数字编码.
  - 先修 无

- [ ] [OpMultiplyAddSaturate · 为整数乘加选择饱和操作](op_saturate.cu)
  - `OpMultiplyAddSaturate` 作为编译期标签传给支持饱和运算的整数指令模板.
  - 与普通乘加标签使用不同的类型. 这里只检查模板选择.
  - 先修 [op_multiply_add.cu](op_multiply_add.cu)

- [ ] [SparseGemm · 读取结构化稀疏操作的压缩率](sparse_gemm.cu)
  - `SparseGemm` 设备接口为压缩 A 输入配套读取元数据, 再与稠密 B 相乘.
  - 对 2:4 结构化稀疏, 稀疏因子是 2. 逻辑 K 为 64 时 A 的压缩 K 为 32.
  - 先修 [sm80.cpp](sm80.cpp), [tensor_op.cu](tensor_op.cu), [device_gemm.cu](device_gemm.cu), [half_t.cpp](../numeric/half_t.cpp), [gemm_shape.cu](gemm_shape.cu)

- [ ] [PtrArrayTmaWarpSpecializedPingpong · 选择尾处理调度标签](ptr_array_tma_warp_specialized_pingpong.cu)
  - `PtrArrayTmaWarpSpecializedPingpong` 供尾处理构建器选择指针数组对应的 TMA 尾处理.
  - 标签不保存运行时状态. 该策略声明 2 个尾处理 warpgroup.
  - 先修 无

- [ ] [PtrArrayTmaWarpSpecialized · 为指针数组选择单个尾处理 warp group](ptr_array_tma_warp_specialized.cu)
  - `PtrArrayTmaWarpSpecialized` 选择面向指针数组的 TMA 尾处理调度，该标签包含一个尾处理 warp group。
  - 编译期核对 Pointer Array 默认标签的 warp group 数为 1，Pingpong 标签为 2。
  - CUDA 目标架构 `sm_90a`
  - 先修 [ptr_array_tma_warp_specialized_pingpong.cu](ptr_array_tma_warp_specialized_pingpong.cu)

- [ ] [PtrArrayTmaWarpSpecializedCooperative · 选择尾处理调度标签](ptr_array_tma_warp_specialized_cooperative.cu)
  - `PtrArrayTmaWarpSpecializedCooperative` 供尾处理构建器选择指针数组对应的 TMA 尾处理.
  - 标签不保存运行时状态. 该策略声明 2 个尾处理 warpgroup.
  - 先修 无

- [ ] [NoSmemWarpSpecialized · 选择尾处理调度标签](no_smem_warp_specialized.cu)
  - `NoSmemWarpSpecialized` 供尾处理构建器选择不经共享内存缓存的尾处理.
  - 标签不保存运行时状态.
  - 先修 无

- [ ] [GroupProblemShape · 传递每个专家各自的 GEMM 形状](group_problem_shape.cu)
  - `GroupProblemShape` 保存问题数、设备形状数组以及可选的主机镜像.
  - 设备读到两个不同的 MNK. 主机镜像存在时可访问不同的专家形状, 省略镜像时可用状态接口判断.
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [get.cpp](../../cute/layout/get.cpp)

- [ ] [MoEProblemShape · 按专家 token 数给出 GEMM 形状](moe_problem_shape.cu)
  - `MoEProblemShape` 保存矩阵的最大形状和各专家的 token 数。每个专家以自己的 token 数替换 N。
  - 核对两个专家的 N 值，清除主机 token 表后核对返回的最大形状。
  - CUDA 目标架构 `sm_90a`
  - 先修 [group_problem_shape.cu](group_problem_shape.cu)

- [ ] [PersistentTileSchedulerSm90GroupParams · 保存分组 GEMM 的网格与预处理状态](sm90_group_scheduler_params.cu)
  - `PersistentTileSchedulerSm90GroupParams` 保存分组 GEMM 的网格与预处理状态
  - 同一份设备 problem shape 分别配有或缺少主机副本，初始化后的预处理标记随之改变。
  - CUDA 目标架构 `sm_90a`
  - 先修 [group_problem_shape.cu](group_problem_shape.cu), [kernel_info.cu](../runtime/kernel_info.cu), [raster_order_options.cu](raster_order_options.cu), [shape.cpp](../../cute/layout/shape.cpp), [initialize.cu](initialize.cu)

- [ ] [KernelTmaWarpSpecializedPingpong · 选择交替推进输出 tile 的主循环](kernel_pingpong.cu)
  - `KernelTmaWarpSpecializedPingpong` 作为 Hopper CollectiveBuilder 的主循环调度标签, 让 kernel 采用 ping-pong 计算角色.
  - 指定标签后核对构建器实际采用的 Schedule. 运行覆盖四个输出 tile 的 GEMM 并逐项核对.
  - 先修 [adapter_call.cu](adapter_call.cu), [allocation.cu](allocation.cu), [epi_tma.cu](epi_tma.cu)

- [ ] [KernelPtrArrayTmaWarpSpecializedCooperative · 为异形问题选择指针数组主循环](kernel_ptr_array_cooperative.cu)
  - `KernelPtrArrayTmaWarpSpecializedCooperative` 指示 Hopper 主循环从指针数组和逐组 stride 取得 A/B, 使用协作的 warpgroup 调度.
  - 构建由指针布局标签驱动的 mainloop. 静态核对所选策略及 A/B 步长的指针表示.
  - 先修 [collective_builder.cu](collective_builder.cu), [kernel_cooperative.cu](kernel_cooperative.cu), [stage_auto.cu](stage_auto.cu)

- [ ] [WorkTileInfo · 表示持久调度器的当前输出 tile](work_tile_info.cu)
  - `WorkTileInfo` SM90 静态持久调度的工作项保存 M、N、批次坐标及有效位。
  - 检查明确分派的 tile 和无效工作项，再验证 Blackwell 动态持久调度器复用同一类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [persistent_scheduler.cu](persistent_scheduler.cu)

- [ ] [get_tiled_cta_shape_mnl · 从问题形状得到逻辑 CTA 网格](tiled_cta_shape.cu)
  - `get_tiled_cta_shape_mnl` 按 tile 对 M 和 N 向上取整，再补齐到 cluster 形状的倍数。L 保留批次数。
  - 核对 257 × 129 问题使用 128 × 64 tile 和 2 × 1 cluster 时得到 4 × 3 × 2。
  - CUDA 目标架构 `sm_90a`
  - 先修 [persistent_scheduler.cu](persistent_scheduler.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [Scheduler::get_grid_shape · 由 SM 数确定实际启动网格](scheduler_grid_shape.cu)
  - `Scheduler::get_grid_shape` 持久调度器根据 tile 数、遍历方向、cluster 形状及硬件容量配置启动网格。
  - 将模拟硬件上限设为 4 个 SM，核对 6 个逻辑 tile 由 4 个 CTA 负责时沿 N 的启动网格。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tiled_cta_shape.cu](tiled_cta_shape.cu), [raster_order_options.cu](raster_order_options.cu), [kernel_info.cu](../runtime/kernel_info.cu), [underlying.cu](../epilogue/underlying.cu)

- [ ] [InternalStrideD · 取得分组 GEMM 单组的 D 步长类型](internal_stride_d.cu)
  - `InternalStrideD` 取得分组 GEMM 单组的 D 步长类型
  - D 外部步长参数的类型带指针。验证 Kernel 去掉一层指针后得到一条独立的三轴步长记录。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [epilogue_tile.cu](epilogue_tile.cu), [group_problem_shape.cu](group_problem_shape.cu), [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [tensor_op.cu](tensor_op.cu), [ptr_array_tma_warp_specialized_cooperative.cu](ptr_array_tma_warp_specialized_cooperative.cu), [shape.cpp](../../cute/layout/shape.cpp), [sm90.cpp](sm90.cpp), [stage_count.cu](stage_count.cu), [half_t.cpp](../numeric/half_t.cpp), [kernel_universal.cu](kernel_universal.cu), [rank.cpp](../../cute/layout/rank.cpp)

- [ ] [InternalStrideC · 取得分组 GEMM 单组的 C 步长类型](internal_stride_c.cu)
  - `InternalStrideC` 取得分组 GEMM 单组的 C 步长类型
  - C 外部步长参数的类型带指针。验证 Kernel 去掉一层指针后得到一条独立的三轴步长记录。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [epilogue_tile.cu](epilogue_tile.cu), [group_problem_shape.cu](group_problem_shape.cu), [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [tensor_op.cu](tensor_op.cu), [ptr_array_tma_warp_specialized_cooperative.cu](ptr_array_tma_warp_specialized_cooperative.cu), [shape.cpp](../../cute/layout/shape.cpp), [sm90.cpp](sm90.cpp), [stage_count.cu](stage_count.cu), [half_t.cpp](../numeric/half_t.cpp), [kernel_universal.cu](kernel_universal.cu), [rank.cpp](../../cute/layout/rank.cpp)

- [ ] [InternalStrideB · 取得分组 GEMM 单组的 B 步长类型](internal_stride_b.cu)
  - `InternalStrideB` 取得分组 GEMM 单组的 B 步长类型
  - B 外部步长参数的类型带指针。验证 Kernel 去掉一层指针后得到一条独立的三轴步长记录。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [epilogue_tile.cu](epilogue_tile.cu), [group_problem_shape.cu](group_problem_shape.cu), [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [tensor_op.cu](tensor_op.cu), [ptr_array_tma_warp_specialized_cooperative.cu](ptr_array_tma_warp_specialized_cooperative.cu), [shape.cpp](../../cute/layout/shape.cpp), [sm90.cpp](sm90.cpp), [stage_count.cu](stage_count.cu), [half_t.cpp](../numeric/half_t.cpp), [kernel_universal.cu](kernel_universal.cu), [rank.cpp](../../cute/layout/rank.cpp)

- [ ] [InternalStrideA · 取得分组 GEMM 单组的 A 步长类型](internal_stride_a.cu)
  - `InternalStrideA` 取得分组 GEMM 单组的 A 步长类型
  - A 外部步长参数的类型带指针。验证 Kernel 去掉一层指针后得到一条独立的三轴步长记录。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [epilogue_tile.cu](epilogue_tile.cu), [group_problem_shape.cu](group_problem_shape.cu), [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [tensor_op.cu](tensor_op.cu), [ptr_array_tma_warp_specialized_cooperative.cu](ptr_array_tma_warp_specialized_cooperative.cu), [shape.cpp](../../cute/layout/shape.cpp), [sm90.cpp](sm90.cpp), [stage_count.cu](stage_count.cu), [half_t.cpp](../numeric/half_t.cpp), [kernel_universal.cu](kernel_universal.cu), [rank.cpp](../../cute/layout/rank.cpp)

- [ ] [组合 · 在 GEMM 尾处理同时应用行缩放、列缩放与列偏置](row_col_scaled_gemm.cu)
  - 尾处理用列向量按 M 缩放、行向量按 N 缩放, 复用同一列偏置.
  - 从 INT8 的整数累加值出发, 用独立参考值核对每个输出. 两个缩放向量互不相同.
  - 先修 [adapter_call.cu](adapter_call.cu), [epi_tma_cooperative.cu](epi_tma_cooperative.cu), [kernel_cooperative.cu](kernel_cooperative.cu), [row_broadcast.cu](../epilogue/row_broadcast.cu), [sm90_evt.cu](../epilogue/sm90_evt.cu), [plus.cpp](../epilogue/plus.cpp), [multiplies.cpp](../epilogue/multiplies.cpp)

- [ ] [组合 · 用指针数组一次运行两个不同形状的 GEMM](adapter_grouped_call.cu)
  - 模拟两个专家收到不同 token 数. 为每组传独立的 MNK、A/B/C/D 指针和 stride.
  - 同一次算子启动后逐组核对输出, 确认结果写入对应的缓冲区.
  - 先修 [adapter_call.cu](adapter_call.cu), [group_problem_shape.cu](group_problem_shape.cu), [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [ptr_array_tma_warp_specialized_cooperative.cu](ptr_array_tma_warp_specialized_cooperative.cu), [fusion_linear_combination.cu](../epilogue/fusion_linear_combination.cu), [kernel_info.cu](../runtime/kernel_info.cu), [internal_stride_a.cu](internal_stride_a.cu), [internal_stride_b.cu](internal_stride_b.cu), [internal_stride_c.cu](internal_stride_c.cu), [internal_stride_d.cu](internal_stride_d.cu), [make_kernel_hardware_info.cu](../runtime/make_kernel_hardware_info.cu)

- [ ] [StageCount · 固定主循环的流水线深度](stage_count_fixed.cu)
  - `StageCount` 由调用者指定 Hopper mainloop 的 stage 数, 由构建器生成对应的共享存储.
  - 分别构建 2 与 3 级的同一 mainloop. 验证策略读到指定级数, 并核对 3 级需要更多共享存储.
  - 先修 [collective_builder.cu](collective_builder.cu), [kernel_cooperative.cu](kernel_cooperative.cu)

- [ ] [KernelTmaWarpSpecializedCooperativeFP8FastAccum · 为 FP8 GEMM 选择 fast accumulation 调度](kernel_cooperative_fp8_fast_accum.cu)
  - `KernelTmaWarpSpecializedCooperativeFP8FastAccum` 选择 Hopper FP8 的协作 TMA 主循环. 该标签允许内核采用 fast accumulation 路径.
  - 核对主循环的实际调度类型. 用精确可表示的 E4M3 输入运行两个 K tile, 验证 FP16 写回值.
  - 先修 [kernel_pingpong.cu](kernel_pingpong.cu), [kernel_cooperative.cu](kernel_cooperative.cu), [epi_tma_cooperative.cu](epi_tma_cooperative.cu), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp)

- [ ] [KernelTmaWarpSpecializedPingpongFP8FastAccum · 选择 FP8 ping-pong 主循环](kernel_pingpong_fp8_fast_accum.cu)
  - `KernelTmaWarpSpecializedPingpongFP8FastAccum` 为 Hopper FP8 乘加选择 ping-pong 计算调度及 fast accumulation 路径.
  - 核对构建器实际采用该调度. 两个 K tile、四个输出 tile 的 E4M3 GEMM 按行列逐项核对.
  - 先修 [kernel_cooperative_fp8_fast_accum.cu](kernel_cooperative_fp8_fast_accum.cu), [kernel_pingpong.cu](kernel_pingpong.cu)

- [ ] [KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum · 构建 FP8 指针数组的协作主循环](kernel_ptr_array_fp8_fast_accum.cu)
  - `KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum` 为逐组 A/B 指针与 stride 的 E4M3 主循环选择协作及 fast accumulation 路径.
  - 构建器同时保留 FP8 fast accumulation 调度和 A/B 的指针式步长. 静态检查 128 位输入对齐所对应的元素数量.
  - 先修 [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [kernel_cooperative_fp8_fast_accum.cu](kernel_cooperative_fp8_fast_accum.cu), [sizeof_bits.cpp](../numeric/sizeof_bits.cpp)

- [ ] [组合 · 将 INT4 权重按 K 分组解量化后做 GEMM](mixed_int4_group_scale.cu)
  - A 用 BF16, B 用紧凑的有符号 INT4. 一个输出列沿 K 使用两个不同缩放值.
  - 用 CuTe tuple 将权重与缩放类型配对, 交换并转置乘法的描述. H20 实跑结果与逐元素参考一致.
  - 先修 [int4.cpp](../numeric/int4.cpp), [bf16.cpp](../numeric/bf16.cpp), [tuple.cpp](../epilogue/tuple.cpp), [make_tensor.cpp](../../cute/tensor/make_tensor.cpp), [adapter_call.cu](adapter_call.cu), [kernel_cooperative.cu](kernel_cooperative.cu), [epi_tma_cooperative.cu](epi_tma_cooperative.cu)

- [ ] [CollectiveMma::ElementScale · 读取被转换操作数使用的尺度元素类型](collective_mma_mixed_input_element_scale.cu)
  - `CollectiveMma::ElementScale` 读取被转换操作数使用的尺度元素类型
  - INT4 权重与 BF16 输入搭配时，权重类型元组指定 BF16 尺度，主循环公开相同的 BF16 尺度元素类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [int4.cpp](../numeric/int4.cpp), [bf16.cpp](../numeric/bf16.cpp), [tuple.cpp](../epilogue/tuple.cpp), [kernel_cooperative.cu](kernel_cooperative.cu), [collective_builder.cu](collective_builder.cu), [stage_count_fixed.cu](stage_count_fixed.cu), [sm90.cpp](sm90.cpp), [tensor_op.cu](tensor_op.cu), [shape.cpp](../../cute/layout/shape.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp)

- [ ] [CollectiveMma::ElementZero · 读取被转换操作数使用的零点元素类型](collective_mma_mixed_input_element_zero.cu)
  - `CollectiveMma::ElementZero` 读取被转换操作数使用的零点元素类型
  - 权重元组只有数据和尺度时，零点类型为 void。加入第三个 BF16 元素类型后，零点类型为 BF16。
  - CUDA 目标架构 `sm_90a`
  - 先修 [int4.cpp](../numeric/int4.cpp), [bf16.cpp](../numeric/bf16.cpp), [tuple.cpp](../epilogue/tuple.cpp), [kernel_cooperative.cu](kernel_cooperative.cu), [collective_builder.cu](collective_builder.cu), [stage_count_fixed.cu](stage_count_fixed.cu), [sm90.cpp](sm90.cpp), [tensor_op.cu](tensor_op.cu), [shape.cpp](../../cute/layout/shape.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp)

- [ ] [CollectiveMma::StrideScale · 读取并配置混合输入尺度的步幅类型](collective_mma_mixed_input_stride_scale.cu)
  - `CollectiveMma::StrideScale` 读取并配置混合输入尺度的步幅类型
  - 128 个外轴位置、两个 K 分组和两个批次以 1、128、256 为步幅，三个轴分别推进一个尺度、128 个尺度与 256 个尺度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [int4.cpp](../numeric/int4.cpp), [bf16.cpp](../numeric/bf16.cpp), [tuple.cpp](../epilogue/tuple.cpp), [kernel_cooperative.cu](kernel_cooperative.cu), [collective_builder.cu](collective_builder.cu), [stage_count_fixed.cu](stage_count_fixed.cu), [sm90.cpp](sm90.cpp), [tensor_op.cu](tensor_op.cu), [shape.cpp](../../cute/layout/shape.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [make_layout.cpp](../../cute/layout/make_layout.cpp), [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [cutlassGetStatusString · 把 CUTLASS 状态转换成诊断文本](status_string.cpp)
  - `cutlassGetStatusString` 用于在主机输出运算状态对应的错误信息.
  - 检查成功、无效问题和无效状态分别产生可区分的诊断.
  - 先修 [status.cpp](status.cpp)

- [ ] [KernelTmaWarpSpecialized1SmSm100 · 为 1 SM 构造 SM100 主循环](sm100_dense_1sm.cu)
  - `KernelTmaWarpSpecialized1SmSm100` 为 稠密 GEMM 选择 DENSE 输入的 TMA warp 专用主循环.
  - 传入 1 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 1 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [half_t.cpp](../numeric/half_t.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelTmaWarpSpecialized2SmSm100 · 为 2 SM 构造 SM100 主循环](sm100_dense_2sm.cu)
  - `KernelTmaWarpSpecialized2SmSm100` 为 稠密 GEMM 选择 DENSE 输入的 TMA warp 专用主循环.
  - 传入 2 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 2 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [half_t.cpp](../numeric/half_t.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecialized1SmSm100 · 为 1 SM 构造 SM100 主循环](sm100_ptr_array_dense_1sm.cu)
  - `KernelPtrArrayTmaWarpSpecialized1SmSm100` 为 指针数组 GEMM 选择 DENSE 输入的 TMA warp 专用主循环.
  - 传入 1 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 1 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [half_t.cpp](../numeric/half_t.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecialized2SmSm100 · 为 2 SM 构造 SM100 主循环](sm100_ptr_array_dense_2sm.cu)
  - `KernelPtrArrayTmaWarpSpecialized2SmSm100` 为 指针数组 GEMM 选择 DENSE 输入的 TMA warp 专用主循环.
  - 传入 2 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 2 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [half_t.cpp](../numeric/half_t.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelTmaWarpSpecialized1SmNvf4Sm100 · 为 1 SM 构造 SM100 主循环](sm100_nvf4_1sm.cu)
  - `KernelTmaWarpSpecialized1SmNvf4Sm100` 为单个 NVFP4 GEMM 选择 TMA warp 专用主循环.
  - 传入 1 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 1 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelTmaWarpSpecialized2SmNvf4Sm100 · 为 2 SM 构造 SM100 主循环](sm100_nvf4_2sm.cu)
  - `KernelTmaWarpSpecialized2SmNvf4Sm100` 为单个 NVFP4 GEMM 选择 TMA warp 专用主循环.
  - 传入 2 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 2 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100 · 为 1 SM 构造 SM100 主循环](sm100_ptr_array_nvf4_1sm.cu)
  - `KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100` 为 指针数组 GEMM 选择 NVF4 输入的 TMA warp 专用主循环.
  - 传入 1 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 1 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecialized2SmNvf4Sm100 · 为 2 SM 构造 SM100 主循环](sm100_ptr_array_nvf4_2sm.cu)
  - `KernelPtrArrayTmaWarpSpecialized2SmNvf4Sm100` 为 指针数组 GEMM 选择 NVF4 输入的 TMA warp 专用主循环.
  - 传入 2 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 2 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecialized1SmMxf8f6f4Sm100 · 为 1 SM 构造 SM100 主循环](sm100_ptr_array_mxf8f6f4_1sm.cu)
  - `KernelPtrArrayTmaWarpSpecialized1SmMxf8f6f4Sm100` 为 指针数组 GEMM 选择 MXF8F6F4 输入的 TMA warp 专用主循环.
  - 传入 1 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 1 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [mx_float8_t.cpp](mx_float8_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecialized2SmMxf8f6f4Sm100 · 为 2 SM 构造 SM100 主循环](sm100_ptr_array_mxf8f6f4_2sm.cu)
  - `KernelPtrArrayTmaWarpSpecialized2SmMxf8f6f4Sm100` 为 指针数组 GEMM 选择 MXF8F6F4 输入的 TMA warp 专用主循环.
  - 传入 2 SM tile 与 cluster 形状, 编译时检查 CollectiveBuilder 生成的 MMA atom 覆盖 2 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [mx_float8_t.cpp](mx_float8_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [Sm100BlockwiseScaleConfig · 推导分块缩放布局](sm100_blockwise_scale_config.cpp)
  - `Sm100BlockwiseScaleConfig` 为 A 的 M/K 和 B 的 N/K 坐标分别设置缩放粒度.
  - 同一缩放分块内坐标映射到同一地址. 跨 M、N、K 分块或切换批次后核对缩放地址变化.
  - 先修 [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [KernelTmaWarpSpecialized1SmMxf8f6f4Sm100 · 构造 1 SM MX 主循环](sm100_mxf8f6f4_1sm.cu)
  - `KernelTmaWarpSpecialized1SmMxf8f6f4Sm100` 在单次 GEMM 中显式选择使用 MXF8F6F4 MMA 的 TMA 主循环.
  - 用 MXFP8 实例化 CollectiveBuilder, 验证生成的 MMA atom 覆盖 1 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [mx_float8_t.cpp](mx_float8_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelTmaWarpSpecialized2SmMxf8f6f4Sm100 · 构造 2 SM MX 主循环](sm100_mxf8f6f4_2sm.cu)
  - `KernelTmaWarpSpecialized2SmMxf8f6f4Sm100` 在单次 GEMM 中显式选择使用 MXF8F6F4 MMA 的 TMA 主循环.
  - 用 MXFP8 实例化 CollectiveBuilder, 验证生成的 MMA atom 覆盖 2 个 CTA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [mx_float8_t.cpp](mx_float8_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100 · 构造 1 SM 指针数组缩放主循环](sm100_ptr_array_blockwise_1sm.cu)
  - `KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100` 在分组 GEMM 中为每组传入输入矩阵与分块缩放布局.
  - 验证生成的 atom 覆盖 1 个 CTA, 并保留 A/B 缩放布局.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [sm100_blockwise_scale_config.cpp](sm100_blockwise_scale_config.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [tuple.cpp](../epilogue/tuple.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecializedBlockwise2SmSm100 · 构造 2 SM 指针数组缩放主循环](sm100_ptr_array_blockwise_2sm.cu)
  - `KernelPtrArrayTmaWarpSpecializedBlockwise2SmSm100` 在分组 GEMM 中为每组传入输入矩阵与分块缩放布局.
  - 验证生成的 atom 覆盖 2 个 CTA, 并保留 A/B 缩放布局.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [sm100_blockwise_scale_config.cpp](sm100_blockwise_scale_config.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [tuple.cpp](../epilogue/tuple.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelTmaWarpSpecialized2SmMixedInputSm100 · 构造 2 SM 混合位宽主循环](sm100_mixed_input_2sm.cu)
  - `KernelTmaWarpSpecialized2SmMixedInputSm100` 按输入类型指定混合位宽 TMA 主循环, 在乘加前转换窄位宽输入.
  - 用 INT4 和 BF16 实例化 2 SM 主循环, 验证窄输入转换为 BF16 并交给 MMA.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [bf16.cpp](../numeric/bf16.cpp), [int4.cpp](../numeric/int4.cpp), [tuple.cpp](../epilogue/tuple.cpp), [sm100.cpp](sm100.cpp)

- [ ] [TmaWarpSpecialized2SmMxf8f6f4 · 选择 2 SM MX 尾处理](sm100_epilogue_mxf8f6f4_2sm.cu)
  - `TmaWarpSpecialized2SmMxf8f6f4` 给尾处理构建器指定 MXF8F6F4 的 2 SM TMA 写回计划.
  - 验证两个 CTA 各自承担 M=128 的尾处理 tile, 并为 D 写回分配至少一个 stage.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [epilogue_tile.cu](epilogue_tile.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [bf16.cpp](../numeric/bf16.cpp), [sm100.cpp](sm100.cpp), [op_class_block_scaled_sparse_tensor_op.cpp](op_class_block_scaled_sparse_tensor_op.cpp)

- [ ] [KernelMixedTmaCpAsyncWarpSpecialized1SmSm100 · 为 1 SM 构造稠密混合加载](sm100_mixed_tma_cpasync_1sm.cu)
  - `KernelMixedTmaCpAsyncWarpSpecialized1SmSm100` 通过 TMA 加载 A 操作数，通过 cp.async 加载 B 操作数的 Blackwell 主循环调度.
  - 核对 MMA atom 使用 1 个 CTA，且每 CTA 的 B 操作数异步加载工作交给 128 个线程.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelMixedTmaCpAsyncWarpSpecialized2SmSm100 · 为 2 SM 构造稠密混合加载](sm100_mixed_tma_cpasync_2sm.cu)
  - `KernelMixedTmaCpAsyncWarpSpecialized2SmSm100` 通过 TMA 加载 A 操作数，通过 cp.async 加载 B 操作数的 Blackwell 主循环调度.
  - 核对 MMA atom 使用 2 个 CTA，且每 CTA 的 B 操作数异步加载工作交给 64 个线程.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelMixedTmaCpAsyncWarpSpecialized1SmBlockScaledSm100 · 为 1 SM 构造块缩放混合加载](sm100_mixed_tma_cpasync_block_scaled_1sm.cu)
  - `KernelMixedTmaCpAsyncWarpSpecialized1SmBlockScaledSm100` 通过 TMA 加载 A 操作数，通过 cp.async 加载 B 操作数的 Blackwell 主循环调度.
  - 核对 MMA atom 使用 1 个 CTA，且每 CTA 的 B 操作数异步加载工作交给 128 个线程.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelMixedTmaCpAsyncWarpSpecialized2SmBlockScaledSm100 · 为 2 SM 构造块缩放混合加载](sm100_mixed_tma_cpasync_block_scaled_2sm.cu)
  - `KernelMixedTmaCpAsyncWarpSpecialized2SmBlockScaledSm100` 通过 TMA 加载 A 操作数，通过 cp.async 加载 B 操作数的 Blackwell 主循环调度.
  - 核对 MMA atom 使用 2 个 CTA，且每 CTA 的 B 操作数异步加载工作交给 64 个线程.
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [ProducerRoleType · 选择生产者的依赖启动时机](producer_role.cpp)
  - `ProducerRoleType` 区分不发出 PDL 信号、处理完工作后发出和前置阶段就发出三种生产者配置.
  - 核对未声明角色的 kernel 使用默认 Pdl，而显式 EarlyPdl 和 None 的类型配置分别保留.
  - 先修 [launch_dependent_grids.cu](../runtime/launch_dependent_grids.cu)

- [ ] [ConsumerRoleType · 选择消费者的依赖等待策略](consumer_role.cpp)
  - `ConsumerRoleType` 区分默认 PDL 等待、无需消费前驱输出和按输入 A 或 B 报告有效性的策略.
  - 核对默认角色与显式 None、ReportValidA、ReportValidB 保留不同配置.
  - 先修 [wait_on_dependent_grids.cu](../runtime/wait_on_dependent_grids.cu)

- [ ] [MainloopSm100TmaUmmaWarpSpecialized · 配置密集 TMA 主循环的分派类型](mainloop_sm100_dense_dispatch.cu)
  - `MainloopSm100TmaUmmaWarpSpecialized` 用模板参数确定主循环流水级数、集群形状与架构标签。
  - 以编译期断言核对两级主循环、单 CTA 集群和 SM100 标签。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm100.cpp](sm100.cpp), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [MainloopSm107TmaUmmaWarpSpecialized · 指定 Rubin 主循环的依赖角色](mainloop_sm107_dense_dispatch.cu)
  - `MainloopSm107TmaUmmaWarpSpecialized` 在密集 TMA 主循环策略中指定生产者、消费者以及是否复用 B。
  - 核对 EarlyPdl、Pdl 两个角色和关掉 B 复用的静态配置。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mainloop_sm100_dense_dispatch.cu](mainloop_sm100_dense_dispatch.cu), [sm107_arch_tag.cpp](../arch/sm107_arch_tag.cpp), [producer_role.cpp](producer_role.cpp), [consumer_role.cpp](consumer_role.cpp)

- [ ] [collective::make_dependency_tracking · 为 Rubin 主循环重写依赖角色](mainloop_make_dependency_tracking.cu)
  - `collective::make_dependency_tracking` 保持同一密集主循环的其余模板参数，把分派策略替换成带生产者和消费者角色的类型。
  - 仅实例化类型重写，断言流水级数、集群形状及 EarlyPdl、Pdl 角色与预期策略一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mainloop_sm107_dense_dispatch.cu](mainloop_sm107_dense_dispatch.cu), [collective_builder.cu](collective_builder.cu)

- [ ] [SharedMemoryClearOption · 选择主循环的共享内存清零策略](shared_memory_clear_option.cpp)
  - `SharedMemoryClearOption` 区分保留原状态、越界加载填零以及显式清零末级共享缓冲区。
  - 只有 kZfill 要求将各次越界加载的目标槽填为零。
  - 先修 无

- [ ] [KernelSparseTmaWarpSpecialized2SmSm100 · 构造 SM100 稀疏主循环](sm100_sparse_2sm.cu)
  - `KernelSparseTmaWarpSpecialized2SmSm100` 为 FP16 稀疏输入与稠密 B 矩阵 选择专用 TMA 稀疏主循环。
  - 核对主循环的元数据元素类型及 MMA atom 的 CTA 数。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [half_t.cpp](../numeric/half_t.cpp), [size.cpp](../../cute/layout/size.cpp), [sm100.cpp](sm100.cpp), [op_class_sparse_tensor_op.cpp](op_class_sparse_tensor_op.cpp)

- [ ] [KernelSparseTmaWarpSpecialized2SmNvf4Sm100 · 构造 SM100 稀疏主循环](sm100_sparse_nvf4_2sm.cu)
  - `KernelSparseTmaWarpSpecialized2SmNvf4Sm100` 为 NVFP4 分块缩放 选择专用 TMA 稀疏主循环。
  - 核对主循环的元数据元素类型及 MMA atom 的 CTA 数。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [size.cpp](../../cute/layout/size.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm100.cpp](sm100.cpp), [op_class_block_scaled_sparse_tensor_op.cpp](op_class_block_scaled_sparse_tensor_op.cpp)

- [ ] [KernelSparseTmaWarpSpecialized2SmMxf8f6f4Sm100 · 构造 SM100 稀疏主循环](sm100_sparse_mxf8f6f4_2sm.cu)
  - `KernelSparseTmaWarpSpecialized2SmMxf8f6f4Sm100` 为 MXFP8 与 MXFP4 混合输入 选择专用 TMA 稀疏主循环。
  - 核对主循环的元数据元素类型及 MMA atom 的 CTA 数。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [size.cpp](../../cute/layout/size.cpp), [mx_float4_t.cpp](../numeric/mx_float4_t.cpp), [mx_float8_t.cpp](mx_float8_t.cpp), [sm100.cpp](sm100.cpp), [op_class_block_scaled_sparse_tensor_op.cpp](op_class_block_scaled_sparse_tensor_op.cpp)

- [ ] [KernelSparseTmaWarpSpecializedMxf8f6f4Acc2x4Sm120 · 构造 SM120 稀疏主循环](sm120_sparse_mxf8f6f4_acc2x4.cu)
  - `KernelSparseTmaWarpSpecializedMxf8f6f4Acc2x4Sm120` 为 MXFP8 输入及 2×4 累加器布局 选择专用 TMA 稀疏主循环。
  - 实例化单 CTA 主循环，核对稀疏元数据元素的位宽。
  - CUDA 目标架构 `sm_120a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [mx_float8_t.cpp](mx_float8_t.cpp), [sm120.cpp](sm120.cpp), [op_class_block_scaled_sparse_tensor_op.cpp](op_class_block_scaled_sparse_tensor_op.cpp)

- [ ] [KernelSparseTmaWarpSpecializedNvf4Sm120 · 构造 SM120 稀疏主循环](sm120_sparse_nvf4.cu)
  - `KernelSparseTmaWarpSpecializedNvf4Sm120` 为 NVFP4 分块缩放 选择专用 TMA 稀疏主循环。
  - 实例化单 CTA 主循环，核对稀疏元数据元素的位宽。
  - CUDA 目标架构 `sm_120a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm120.cpp](sm120.cpp), [op_class_block_scaled_sparse_tensor_op.cpp](op_class_block_scaled_sparse_tensor_op.cpp)

- [ ] [Sm120BlockwiseScaleConfig · 构造 SM120 分组缩放坐标](sm120_blockwise_scale_config.cpp)
  - `Sm120BlockwiseScaleConfig` 为 A 和 B 分别设置沿 M 或 N 的缩放粒度，两者共用 K 分组宽度。
  - 使用 M 粒度 1、N 粒度 128、K 粒度 128，核对缩放地址在三个方向的复用及切换。
  - 先修 [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [Sm90BlockwiseScaleConfig · 配置 Hopper 块尺度布局](sm90_blockwise_scale_config.cpp)
  - `Sm90BlockwiseScaleConfig` 分别设定 A 的 M 粒度、B 的 N 粒度和两者共有的 K 粒度
  - M/N 粒度分别为 32/64，K 粒度为 128。在同一分组内地址相同，跨分组后改变。
  - 先修 [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [sm90_trivial_blockwise_scale_config · 用 SM90 乘加形状生成块尺度配置](sm90_trivial_blockwise_scale_config.cpp)
  - `sm90_trivial_blockwise_scale_config` 从静态 tile 的 M、N、K 三轴推导尺度分组大小
  - 用 64×128×64 的 tile 推导配置。A 的 M 粒度为 64，B 的 N 粒度为 128，两者的 K 粒度为 64。
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [sm90_blockwise_scale_config.cpp](sm90_blockwise_scale_config.cpp)

- [ ] [sm100_trivial_blockwise_scale_config · 用 SM100 乘加形状生成块尺度配置](sm100_trivial_blockwise_scale_config.cpp)
  - `sm100_trivial_blockwise_scale_config` 从静态 tile 的 M、N、K 三轴推导尺度分组大小
  - 用 64×128×64 的 tile 推导配置。A 的 M 粒度为 64，B 的 N 粒度为 128，两者的 K 粒度为 64。
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [sm100_blockwise_scale_config.cpp](sm100_blockwise_scale_config.cpp)

- [ ] [sm120_trivial_blockwise_scale_config · 用 SM120 乘加形状生成块尺度配置](sm120_trivial_blockwise_scale_config.cpp)
  - `sm120_trivial_blockwise_scale_config` 从静态 tile 的 M、N、K 三轴推导尺度分组大小
  - 用 64×128×64 的 tile 推导配置。A 的 M 粒度为 64，B 的 N 粒度为 128，两者的 K 粒度为 64。
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [sm120_blockwise_scale_config.cpp](sm120_blockwise_scale_config.cpp)

- [ ] [Sm1xxBlockwiseScaleConfig::deduce_layoutSFA · 推导A尺度的布局类型](blockwise_deduce_layout_sfa.cpp)
  - `Sm1xxBlockwiseScaleConfig::deduce_layoutSFA` 从块尺度配置推出模板可用的布局类型，保留静态分组大小
  - 静态分组大小分别是 32 和 128。分组内部的两个坐标步长都为 0。
  - 先修 [sm100_blockwise_scale_config.cpp](sm100_blockwise_scale_config.cpp), [size.cpp](../../cute/layout/size.cpp), [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [Sm1xxBlockwiseScaleConfig::deduce_layoutSFB · 推导B尺度的布局类型](blockwise_deduce_layout_sfb.cpp)
  - `Sm1xxBlockwiseScaleConfig::deduce_layoutSFB` 从块尺度配置推出模板可用的布局类型，保留静态分组大小
  - 静态分组大小分别是 64 和 128。分组内部的两个坐标步长都为 0。
  - 先修 [sm100_blockwise_scale_config.cpp](sm100_blockwise_scale_config.cpp), [size.cpp](../../cute/layout/size.cpp), [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [Sm100MixedInputBlockwiseScaleConfig · 配置混合输入的单路缩放](sm100_mixed_input_blockwise_scale_config.cpp)
  - `Sm100MixedInputBlockwiseScaleConfig` 对需要缩放的一路输入设定 M 或 N 方向的粒度及 K 粒度
  - 输入的外轴按 32 元素分组，K 按 64 元素分组。布局的第三轴表示批次。
  - 先修 [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [Sm100MixedInputBlockwiseScaleConfig::smem_atom_layout_scale · 建立 CTA 内的共享内存尺度布局](sm100_mixed_input_smem_atom_layout_scale.cpp)
  - `Sm100MixedInputBlockwiseScaleConfig::smem_atom_layout_scale` 建立 CTA 内的共享内存尺度布局
  - 核对外轴 16 和 K 轴 32 的尺度分组。组内元素共用一个尺度；切片保留组内轴后两个步长均为零。
  - 先修 [sm100_mixed_input_blockwise_scale_config.cpp](sm100_mixed_input_blockwise_scale_config.cpp), [slice.cpp](../../cute/layout/slice.cpp), [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [Sm100MixedInputBlockwiseScaleConfig::deduce_layout_scale · 推导混合输入的尺度布局类型](mixed_input_deduce_layout_scale.cpp)
  - `Sm100MixedInputBlockwiseScaleConfig::deduce_layout_scale` 返回单路缩放配置的布局类型，其中两个静态子轴控制分组大小
  - 外轴分组为 32，K 轴分组为 64，两个分组内部的步长为 0。
  - 先修 [sm100_mixed_input_blockwise_scale_config.cpp](sm100_mixed_input_blockwise_scale_config.cpp), [size.cpp](../../cute/layout/size.cpp), [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [Sm100MixedInputBlockwiseScaleConfig::tile_atom_to_shape_scale · 生成混合输入的尺度布局](mixed_input_tile_atom_to_shape_scale.cpp)
  - `Sm100MixedInputBlockwiseScaleConfig::tile_atom_to_shape_scale` 按给定输入的外轴、K 轴和批次大小实例化单路缩放布局
  - 外轴 65 和 K 轴 129 要分别向上取整为三组。第二个批次从第 9 个尺度起存放。
  - 先修 [sm100_mixed_input_blockwise_scale_config.cpp](sm100_mixed_input_blockwise_scale_config.cpp)

- [ ] [KernelWarpSpecialized1SmSm100 · 构造矩阵乘主循环](sm100_cpasync_1sm.cu)
  - `KernelWarpSpecialized1SmSm100` 为单 SM 的稠密主循环选择 cp.async 加载。
  - 构建窄 N 的 FP8 tile，检查 MMA atom 的 CTA 数以及 A 操作数复制计划的参与线程。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [size.cpp](../../cute/layout/size.cpp), [tiled_copy_type.cpp](../../cute/atom/tiled_copy_type.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelTmaWarpSpecialized1SmBlockScaledSm100 · 构造矩阵乘主循环](sm100_block_scaled_1sm.cu)
  - `KernelTmaWarpSpecialized1SmBlockScaledSm100` 为单 SM 的分块缩放输入指定 TMA 主循环。
  - 用 NVFP4 元素选择对应缩放布局和 MMA 类型，核对 atom 配合一个 CTA。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [size.cpp](../../cute/layout/size.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [KernelTmaWarpSpecialized1SmMixedInputSm100 · 构造矩阵乘主循环](sm100_mixed_input_1sm.cu)
  - `KernelTmaWarpSpecialized1SmMixedInputSm100` 在一个 SM 内装入混合精度输入并转换窄操作数后参与乘加。
  - 核对 INT4 A 输入和 BF16 的 A 乘加类型，以及 MMA atom 的 CTA 数。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [int4.cpp](../numeric/int4.cpp), [bf16.cpp](../numeric/bf16.cpp), [tuple.cpp](../epilogue/tuple.cpp), [size.cpp](../../cute/layout/size.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelTmaWarpSpecialized2SmFastFP32SmemSm100 · 构造矩阵乘主循环](sm100_fast_fp32_smem_2sm.cu)
  - `KernelTmaWarpSpecialized2SmFastFP32SmemSm100` 指定 A 从共享内存读入的双 SM FastFP32 主循环，使用 BF16 Tensor Core 模拟 FP32 乘加。
  - 构建浮点输入的 256×128×16 tile，核对单次 MMA 使用两 CTA。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [size.cpp](../../cute/layout/size.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelTmaWarpSpecializedBlockwise1SmSm100 · 构造矩阵乘主循环](sm100_blockwise_1sm.cu)
  - `KernelTmaWarpSpecializedBlockwise1SmSm100` 给 FP8 GEMM 配置独立的分块缩放布局。使用单 SM TMA 主循环。
  - 检查构建的主循环保留传入的 A、B 缩放布局。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [sm100_blockwise_scale_config.cpp](sm100_blockwise_scale_config.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [tuple.cpp](../epilogue/tuple.cpp), [sm100.cpp](sm100.cpp)

- [ ] [KernelTmaWarpSpecializedBlockwisePingpongSm120 · 构造矩阵乘主循环](sm120_blockwise_pingpong.cu)
  - `KernelTmaWarpSpecializedBlockwisePingpongSm120` 给 FP8 GEMM 配置独立的分块缩放布局。使用 SM120 Ping-Pong 调度。
  - 检查构建的主循环保留传入的 A、B 缩放布局。
  - CUDA 目标架构 `sm_120a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [sm120_blockwise_scale_config.cpp](sm120_blockwise_scale_config.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [tuple.cpp](../epilogue/tuple.cpp), [sm120.cpp](sm120.cpp)

- [ ] [KernelTmaWarpSpecializedNvf4Sm120 · 构造矩阵乘主循环](sm120_nvf4.cu)
  - `KernelTmaWarpSpecializedNvf4Sm120` 在 SM120 对稠密 NVFP4 权重使用 TMA 协作主循环。
  - 核对构建结果的缩放因子类型与 NVFP4 声明匹配，并为加载分配流水线阶段。
  - CUDA 目标架构 `sm_120a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [nv_float4_t.cpp](../numeric/nv_float4_t.cpp), [sm120.cpp](sm120.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [TmaWarpSpecialized1SmMxf8f6f4 · 配置 SM100 TMA 尾处理](sm100_epilogue_mxf8f6f4_1sm.cu)
  - `TmaWarpSpecialized1SmMxf8f6f4` 为对应的分块缩放路径选择 TMA 尾处理调度。
  - 给定 M=128 的 tile，核对每 CTA 处理 M=128 并为输出写回分配流水线阶段。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [epilogue_tile.cu](epilogue_tile.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [bf16.cpp](../numeric/bf16.cpp), [sm100.cpp](sm100.cpp), [block_scaled_tensor_op.cpp](block_scaled_tensor_op.cpp)

- [ ] [TmaWarpSpecialized2SmNvf4 · 配置 SM100 TMA 尾处理](sm100_epilogue_nvf4_2sm.cu)
  - `TmaWarpSpecialized2SmNvf4` 为对应的分块缩放路径选择 TMA 尾处理调度。
  - 给定 M=256 的 tile，核对每 CTA 处理 M=128 并为输出写回分配流水线阶段。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_builder.cu](collective_builder.cu), [epilogue_tile.cu](epilogue_tile.cu), [size.cpp](../../cute/layout/size.cpp), [row_major.cpp](../layout/row_major.cpp), [bf16.cpp](../numeric/bf16.cpp), [sm100.cpp](sm100.cpp), [op_class_block_scaled_sparse_tensor_op.cpp](op_class_block_scaled_sparse_tensor_op.cpp)

- [ ] [UnderlyingProblemShape · 声明分组 GEMM 中一个问题的形状类型](underlying_problem_shape.cpp)
  - `UnderlyingProblemShape` 从分组形状取出单个问题的类型，用于声明主机镜像和设备形状缓冲区。
  - 用同一个底层类型存储两个不同的 MNK，核对主机镜像读出各组对应的值。
  - 先修 [group_problem_shape.cu](group_problem_shape.cu)

- [ ] [GroupedScheduler::WorkTileInfo · 读取分组调度器的工作项](group_work_tile_info.cu)
  - `GroupedScheduler::WorkTileInfo` SM90 分组工作项保存 tile 的 M、N 坐标，L 则标识问题组。有效状态由整数位记录。
  - 验证一个分配给第 2 组的工作项和一个调度结束标记。
  - CUDA 目标架构 `sm_90a`
  - 先修 [work_tile_info.cu](work_tile_info.cu), [group_problem_shape.cu](group_problem_shape.cu)

- [ ] [GroupParams::get_tiled_cta_shape_mnl · 把分组 CTA 计数转换为逻辑网格](grouped_tiled_cta_shape.cu)
  - `GroupParams::get_tiled_cta_shape_mnl` 接收分组调度已算好的 M、N 方向 CTA 计数，返回单批次逻辑网格。
  - 单 CTA cluster 时将预计算的 5 × 1 个工作单元表示成 5 × 1 × 1。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tiled_cta_shape.cu](tiled_cta_shape.cu), [group_problem_shape.cu](group_problem_shape.cu), [gemm_coord.cpp](../layout/gemm_coord.cpp), [sm90_group_scheduler_params.cu](sm90_group_scheduler_params.cu)

- [ ] [BlackwellScheduler::get_grid_shape · 计算 Blackwell 动态调度的启动网格](sm100_scheduler_grid_shape.cu)
  - `BlackwellScheduler::get_grid_shape` 动态持久调度器用逻辑 CTA 网格构造启动尺寸，并在沿 N 遍历时按 cluster 维度转置。
  - 使用 2 × 3 个逻辑 tile 检查沿 N 时网格转成 3 × 2。该断言在主机运行。
  - CUDA 目标架构 `sm_90a`
  - 先修 [scheduler_grid_shape.cu](scheduler_grid_shape.cu)

- [ ] [Adapter::get_grid_shape · 从 GEMM 适配器读取启动网格](adapter_grid_shape.cu)
  - `Adapter::get_grid_shape` 用设备适配器从用户参数或已经转换的内核参数读取实际启动尺寸。
  - 用相同的 GEMM 参数核对两条入口都返回 6 个 CTA。只计算网格，不发射 kernel。
  - CUDA 目标架构 `sm_90a`
  - 先修 [universal_adapter.cu](universal_adapter.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [underlying.cu](../epilogue/underlying.cu), [make_cute_packed_stride.cpp](../layout/make_cute_packed_stride.cpp)

- [ ] [get_work_k_tile_count · 读取当前工作项负责的 K tile 数](work_k_tile_count.cu)
  - `get_work_k_tile_count` 普通持久调度按问题 K 和 tile K 计算完整范围。Stream-K 从工作项取得分段长度。
  - K 长度 160、tile 长度 64 时完整范围是 3 个 tile，另一个 Stream-K 工作项只负责 2 个。
  - CUDA 目标架构 `sm_90a`
  - 先修 [work_tile_info.cu](work_tile_info.cu), [decomposition_mode.cu](decomposition_mode.cu)

- [ ] [get_work_k_tile_start · 定位工作项的首个 K tile](work_k_tile_start.cu)
  - `get_work_k_tile_start` 普通持久调度从 K tile 0 开始。Stream-K 从工作项的 K_idx 取得分段起点。
  - 用 Stream-K 的 K_idx 为 3 验证分段起点，同时核对常规路径起点为 0。
  - CUDA 目标架构 `sm_90a`
  - 先修 [work_k_tile_count.cu](work_k_tile_count.cu)

- [ ] [get_work_idx_m_and_n · 把线性工作编号拆成 M、N tile 坐标](work_idx_m_and_n.cu)
  - `get_work_idx_m_and_n` 持久调度器按 cluster 位置、遍历方向与 swizzle 参数还原坐标。
  - 沿 N 遍历 2 × 3 个 tile，单 warp 中前 6 个线程验证线性编号与返回坐标。
  - CUDA 目标架构 `sm_90a`
  - 先修 [scheduler_grid_shape.cu](scheduler_grid_shape.cu)

- [ ] [Scheduler::initialize_workspace · 清零 Split-K 的屏障工作区](scheduler_initialize_workspace.cu)
  - `Scheduler::initialize_workspace` 为 Stream-K 调度器初始化工作区。需归约时将缓冲区尾部的到达计数清零。
  - 初始化前把整个缓冲区填为非零，核对开头归约存储保留而末尾屏障字节清零。
  - CUDA 目标架构 `sm_90a`
  - 先修 [decomposition_mode.cu](decomposition_mode.cu), [get_workspace_size.cu](get_workspace_size.cu), [kernel_info.cu](../runtime/kernel_info.cu), [status.cpp](status.cpp)

- [ ] [CudaHostAdapter · 转发主机侧的 CUDA 操作](cuda_host_adapter.cu)
  - `CudaHostAdapter` 库可以通过抽象适配器接入调用方的启动、TMA 映射和显存填充后端。
  - 实现一个仅支持单字节填充的适配器，通过基类入口调用并检查 4 个设备字节。
  - CUDA 目标架构 `sm_90a`
  - 先修 [status.cpp](status.cpp)

- [ ] [requires_separate_reduction · 查询是否有单独的规约工作项](requires_separate_reduction.cu)
  - `requires_separate_reduction` 查询是否有单独的规约工作项
  - 对比独立规约工作数为 0 与 3 的两份参数. 只有后者需要额外的规约工作.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu)

- [ ] [compute_epilogue · 判断工作项何时写最终输出](scheduler_compute_epilogue.cu)
  - `compute_epilogue` 判断工作项何时写最终输出
  - 分别核对中间分片、最后分片与独立规约工作. 独立规约开启后, 最后 K 分片将尾处理交给规约工作.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [requires_separate_reduction.cu](requires_separate_reduction.cu)

- [ ] [get_current_work_for_linear_idx · 由线性工作编号查询当前 tile](scheduler_work_for_index.cu)
  - `get_current_work_for_linear_idx` 由线性工作编号查询当前 tile
  - 对 2×3 个输出 tile 逐一校验沿 N 遍历的坐标和完整的 4 段 K. 编号等于 6 时没有有效工作.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu)

- [ ] [get_current_work · 读取当前 CTA 分配的工作](scheduler_current_work.cu)
  - `get_current_work` 读取当前 CTA 分配的工作
  - 只启动两个 CTA. 读取初次分配的不同输出 tile, 每个 CTA 都负责完整的四段 K.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [scheduler_work_for_index.cu](scheduler_work_for_index.cu)

- [ ] [initial_work_tile_info · 启动时取得第一个 tile](scheduler_initial_work.cu)
  - `initial_work_tile_info` 启动时取得第一个 tile
  - 两个 CTA 分别从沿 N 遍历的前两个工作项开始, 检查返回坐标及 K 迭代数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [scheduler_current_work.cu](scheduler_current_work.cu)

- [ ] [advance_to_next_work · 沿持久 CTA 网格跨步推进](scheduler_advance.cu)
  - `advance_to_next_work` 沿持久 CTA 网格跨步推进
  - 两 CTA 的网格每次推进两个逻辑 tile. 将每个 CTA 连续得到的三项与线性编号核对.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [scheduler_current_work.cu](scheduler_current_work.cu)

- [ ] [组合 · 跟踪持久化 GEMM 的 tile 分派](persistent_tiles.cu)
  - 通过 GEMM 选定调度器. 在 AlongN 下用 2 个 CTA 覆盖 6 个输出 tile, 核对每轮坐标与终止标记.
  - 先修 [kernel_pingpong.cu](kernel_pingpong.cu), [persistent_scheduler.cu](persistent_scheduler.cu), [underlying.cu](../epilogue/underlying.cu), [kernel_info.cu](../runtime/kernel_info.cu), [raster_order_options.cu](raster_order_options.cu), [work_tile_info.cu](work_tile_info.cu), [scheduler_advance.cu](scheduler_advance.cu)

- [ ] [continue_current_work · 判断当前工作是否还有剩余 K 段](scheduler_continue_work.cu)
  - `continue_current_work` 判断当前工作是否还有剩余 K 段
  - 对比一个数据并行工作与跨两个输出 tile 的 Stream-K 工作. 前者第一次返回 false, 后者先切换到另一个输出 tile, 再耗尽剩余 K 段.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [scheduler_current_work.cu](scheduler_current_work.cu)

- [ ] [fetch_next_work · 由当前工作取得下一工作项](scheduler_fetch_next_work.cu)
  - `fetch_next_work` 由当前工作取得下一工作项
  - 数据并行模式下, 取得下一个 CTA 网格步长对应的坐标并检查返回的推进标志.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [scheduler_initial_work.cu](scheduler_initial_work.cu), [scheduler_advance.cu](scheduler_advance.cu), [scheduler_continue_work.cu](scheduler_continue_work.cu)

- [ ] [fixup · 合并 Split-K 产生的寄存器累加片段](scheduler_fixup.cu)
  - `fixup` 合并 Split-K 产生的寄存器累加片段
  - 两个 K 分片依序使用同一输出 tile 的工作区. 第一片写出部分结果, 最后一片读取并加到本地, 逐元素核对总和.
  - Stream-K fixup 使用 128 线程命名屏障和四 warp 的条带式规约.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [scheduler_initialize_workspace.cu](scheduler_initialize_workspace.cu), [scheduler_compute_epilogue.cu](scheduler_compute_epilogue.cu), [make_tensor.cpp](../../cute/tensor/make_tensor.cpp), [block_striped_reduce.cu](../arch/block_striped_reduce.cu)

- [ ] [CLCResponse · 读取动态调度响应的字节数](scheduler_clc_response.cu)
  - `CLCResponse` 读取动态调度响应的字节数
  - 对比 SM100 动态持久调度器的 16 字节响应与 Hopper Stream-K 的占位类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [sm100_scheduler_grid_shape.cu](sm100_scheduler_grid_shape.cu)

- [ ] [IsDynamicPersistent · 区分静态与动态持久调度器](scheduler_is_dynamic.cu)
  - `IsDynamicPersistent` 区分静态与动态持久调度器
  - 用类型的编译期标志区分 Hopper Stream-K 网格跨步和 SM100 CLC 动态分派.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [sm100_scheduler_grid_shape.cu](sm100_scheduler_grid_shape.cu)

- [ ] [StaticPersistentScheduler · 显式请求静态持久调度](static_persistent_scheduler.cu)
  - `StaticPersistentScheduler` 用调度标签请求静态持久调度，实际调度类型由目标架构选择。
  - 核对 SM100 显式静态与默认持久标签的动态标志，以及 SM90 和 SM100 静态类型的差异。
  - CUDA 目标架构 `sm_90a`
  - 先修 [persistent_scheduler.cu](persistent_scheduler.cu), [scheduler_is_dynamic.cu](scheduler_is_dynamic.cu), [sm100.cpp](sm100.cpp)

- [ ] [ThrottlePipeline · 读取调度背压对应的流水线类型](scheduler_throttle_pipeline.cu)
  - `ThrottlePipeline` 读取调度背压对应的流水线类型
  - 对比 Hopper Stream-K 的零槽占位类型与 SM100 动态调度的两槽异步背压流水线.
  - CUDA 目标架构 `sm_90a`
  - 先修 [streamk_arguments.cu](streamk_arguments.cu), [work_k_tile_count.cu](work_k_tile_count.cu), [scheduler_grid_shape.cu](scheduler_grid_shape.cu), [sm100_scheduler_grid_shape.cu](sm100_scheduler_grid_shape.cu), [pipeline_empty.cu](../pipeline/pipeline_empty.cu), [pipeline_async.cu](../pipeline/pipeline_async.cu)

- [ ] [KernelCpAsyncWarpSpecialized · 为 cp.async 传输分配生产 warp](cpasync_warp_specialized.cu)
  - `KernelCpAsyncWarpSpecialized` 为 cp.async 传输分配生产 warp
  - 将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [KernelCpAsyncWarpSpecializedPingpong · 交替使用两个计算 warp group](cpasync_pingpong.cu)
  - `KernelCpAsyncWarpSpecializedPingpong` 交替使用两个计算 warp group
  - 将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [KernelCpAsyncWarpSpecializedCooperative · 让计算 warp group 协作处理一个 tile](cpasync_cooperative.cu)
  - `KernelCpAsyncWarpSpecializedCooperative` 让计算 warp group 协作处理一个 tile
  - 将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [KernelTmaWarpSpecialized · 为 TMA 传输和 GMMA 分配不同角色](kernel_tma_warp_specialized.cu)
  - `KernelTmaWarpSpecialized` 为 TMA 传输和 GMMA 分配不同角色
  - 将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [KernelTmaWarpSpecializedFP8FastAccum · 选择快速 FP8 累加](kernel_fp8_fast_accum.cu)
  - `KernelTmaWarpSpecializedFP8FastAccum` 选择快速 FP8 累加
  - 将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [shape.cpp](../../cute/layout/shape.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecializedPingpong · 对指针数组执行交替计算](kernel_ptr_array_pingpong.cu)
  - `KernelPtrArrayTmaWarpSpecializedPingpong` 对指针数组执行交替计算
  - 将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。 A、B 布局使用指针数组形式。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum · 对指针数组选择快速 FP8 累加](kernel_ptr_array_pingpong_fast_accum.cu)
  - `KernelPtrArrayTmaWarpSpecializedPingpongFP8FastAccum` 对指针数组选择快速 FP8 累加
  - 将调度标签传给 SM90 CollectiveBuilder，验证所构造的主循环采用该调度。 A、B 布局使用指针数组形式。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_auto.cu](stage_auto.cu), [shape.cpp](../../cute/layout/shape.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp)

- [ ] [MainloopSm80CpAsyncUnpredicated · SM80 的无谓词异步主循环](sm80_unpredicated_dispatch.cu)
  - `MainloopSm80CpAsyncUnpredicated` SM80 的无谓词异步主循环
  - 用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [sm80.cpp](sm80.cpp)

- [ ] [MainloopSm90TmaGmmaWarpSpecialized · SM90 TMA 与 GMMA 主循环](sm90_ss_dispatch.cu)
  - `MainloopSm90TmaGmmaWarpSpecialized` SM90 TMA 与 GMMA 主循环
  - 用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。
  - MainloopSm90TmaGmmaWarpSpecialized::Stages 是 TMA 加载与 GMMA 消费之间的共享存储槽数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [kernel_cooperative.cu](kernel_cooperative.cu), [sm90.cpp](sm90.cpp)

- [ ] [MainloopSm90TmaGmmaRmemAWarpSpecialized · SM90 从寄存器读取 A 的主循环](sm90_rs_dispatch.cu)
  - `MainloopSm90TmaGmmaRmemAWarpSpecialized` SM90 从寄存器读取 A 的主循环
  - 用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [kernel_tma_warp_specialized.cu](kernel_tma_warp_specialized.cu), [sm90.cpp](sm90.cpp)

- [ ] [MainloopSm90TmaGmmaRmemAWarpSpecializedMixedInput · SM90 通过寄存器路径处理混合输入](sm90_rs_mixed_dispatch.cu)
  - `MainloopSm90TmaGmmaRmemAWarpSpecializedMixedInput` SM90 通过寄存器路径处理混合输入
  - 用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。
  - MainloopSm90TmaGmmaRmemAWarpSpecializedMixedInput::Stages 给出混合输入主循环的共享内存缓冲级数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [kernel_tma_warp_specialized.cu](kernel_tma_warp_specialized.cu), [sm90.cpp](sm90.cpp)

- [ ] [MainloopSm90TmaGmmaWarpSpecializedFP8 · SM90 单独描述 FP8 主循环](sm90_fp8_dispatch.cu)
  - `MainloopSm90TmaGmmaWarpSpecializedFP8` SM90 单独描述 FP8 主循环
  - 用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。
  - MainloopSm90TmaGmmaWarpSpecializedFP8::Stages 继承普通 SM90 TMA 主循环策略的静态级数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [kernel_tma_warp_specialized.cu](kernel_tma_warp_specialized.cu), [sm90.cpp](sm90.cpp)

- [ ] [MainloopSm90ArrayTmaGmmaWarpSpecialized · SM90 指针数组主循环](sm90_ptr_array_dispatch.cu)
  - `MainloopSm90ArrayTmaGmmaWarpSpecialized` SM90 指针数组主循环
  - 用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。 指针数组策略的异步 MMA 级数固定为 1。
  - MainloopSm90ArrayTmaGmmaWarpSpecialized::Stages 公开每个 CTA 的 A/B 输入流水线级数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [sm90.cpp](sm90.cpp)

- [ ] [GemmUniversal::MaxThreadsPerBlock · 读取分组 GEMM 的 CTA 线程上限](kernel_universal_max_threads.cu)
  - `GemmUniversal::MaxThreadsPerBlock` 读取分组 GEMM 的 CTA 线程上限
  - 实例化 SM90 FP8 指针数组分组 GEMM，核对内核公开的 CTA 线程上限为 384。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu), [sm90_ptr_array_dispatch.cu](sm90_ptr_array_dispatch.cu), [sm90_ptr_array_tma_dispatch.cu](../epilogue/sm90_ptr_array_tma_dispatch.cu), [group_problem_shape.cu](group_problem_shape.cu), [kernel_ptr_array_fp8_fast_accum.cu](kernel_ptr_array_fp8_fast_accum.cu), [ptr_array_tma_warp_specialized_cooperative.cu](ptr_array_tma_warp_specialized_cooperative.cu), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp)

- [ ] [GemmUniversal::MinBlocksPerMultiprocessor · 读取分组 GEMM 的 launch bounds 最小驻留参数](kernel_universal_min_blocks.cu)
  - `GemmUniversal::MinBlocksPerMultiprocessor` 读取分组 GEMM 的 launch bounds 最小驻留参数
  - 核对 SM90 FP8 指针数组分组 GEMM 传给 CUDA launch bounds 的每 SM 最少线程块数为 1。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_universal.cu](kernel_universal.cu), [sm90_ptr_array_dispatch.cu](sm90_ptr_array_dispatch.cu), [sm90_ptr_array_tma_dispatch.cu](../epilogue/sm90_ptr_array_tma_dispatch.cu), [group_problem_shape.cu](group_problem_shape.cu), [kernel_ptr_array_fp8_fast_accum.cu](kernel_ptr_array_fp8_fast_accum.cu), [ptr_array_tma_warp_specialized_cooperative.cu](ptr_array_tma_warp_specialized_cooperative.cu), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp)

- [ ] [MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput · SM90 指针数组的混合输入主循环](sm90_ptr_array_mixed_dispatch.cu)
  - `MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput` SM90 指针数组的混合输入主循环
  - 用静态断言核对架构、共享内存流水级数、cluster 形状、以及调度标签。
  - MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput::Stages 公开分组混合输入的流水线级数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [kernel_ptr_array_pingpong.cu](kernel_ptr_array_pingpong.cu), [sm90.cpp](sm90.cpp)

- [ ] [KernelScheduleSm100Blockwise · 区分按块缩放的 SM100 调度族](sm100_blockwise_family.cu)
  - `KernelScheduleSm100Blockwise` 区分按块缩放的 SM100 调度族
  - 使用编译断言验证具体调度在构建器中所属的调度族。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm100_blockwise_1sm.cu](sm100_blockwise_1sm.cu)

- [ ] [KernelScheduleSm120Blockwise · 区分按块缩放的 SM120 调度族](sm120_blockwise_family.cu)
  - `KernelScheduleSm120Blockwise` 区分按块缩放的 SM120 调度族
  - 使用编译断言验证具体调度在构建器中所属的调度族。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm120_blockwise_pingpong.cu](sm120_blockwise_pingpong.cu)

- [ ] [KernelScheduleSm100MixedInputGemm · 识别 SM100 混合输入调度族](sm100_mixed_input_family.cu)
  - `KernelScheduleSm100MixedInputGemm` 识别 SM100 混合输入调度族
  - 使用编译断言验证具体调度在构建器中所属的调度族。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm100_mixed_input_1sm.cu](sm100_mixed_input_1sm.cu)

- [ ] [KernelScheduleSm100PtrArrayFastFP32Gemm · 识别 SM100 指针数组的快速 FP32 调度族](sm100_ptr_array_fast_fp32_family.cu)
  - `KernelScheduleSm100PtrArrayFastFP32Gemm` 识别 SM100 指针数组的快速 FP32 调度族
  - 使用编译断言验证具体调度在构建器中所属的调度族。
  - CUDA 目标架构 `sm_100a`
  - 先修 无

- [ ] [KernelTmaWarpSpecializedMixedInputSmemSm100 · 区分 SM100 共享内存混合输入调度族](sm100_mixed_input_smem_family.cu)
  - `KernelTmaWarpSpecializedMixedInputSmemSm100` 区分 SM100 共享内存混合输入调度族
  - 使用编译断言验证具体调度在构建器中所属的调度族。
  - CUDA 目标架构 `sm_100a`
  - 先修 无

- [ ] [KernelSchedule2Sm · 识别由两个 SM 协作的调度](schedule_two_sm_family.cu)
  - `KernelSchedule2Sm` 识别由两个 SM 协作的调度
  - 使用编译断言验证具体调度在构建器中所属的调度族。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm100_dense_2sm.cu](sm100_dense_2sm.cu)

- [ ] [KernelTmaWarpSpecializedCooperativeFP8Blockwise · 选择 Hopper 协作式 FP8 按块缩放](hopper_blockwise_cooperative.cu)
  - `KernelTmaWarpSpecializedCooperativeFP8Blockwise` 选择 Hopper 协作式 FP8 按块缩放
  - 验证 FP8 按块缩放标签继承同一工作分工的通用调度，同时保留独立类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_cooperative.cu](kernel_cooperative.cu)

- [ ] [KernelPtrArrayTmaWarpSpecializedCooperativeFP8Blockwise · 选择指针数组协作式 FP8 按块缩放](hopper_ptr_array_blockwise_cooperative.cu)
  - `KernelPtrArrayTmaWarpSpecializedCooperativeFP8Blockwise` 选择指针数组协作式 FP8 按块缩放
  - 验证 FP8 按块缩放标签继承同一工作分工的通用调度，同时保留独立类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu)

- [ ] [KernelPtrArrayTmaWarpSpecializedPingpongFP8Blockwise · 选择指针数组交替式 FP8 按块缩放](hopper_ptr_array_blockwise_pingpong.cu)
  - `KernelPtrArrayTmaWarpSpecializedPingpongFP8Blockwise` 选择指针数组交替式 FP8 按块缩放
  - 验证 FP8 按块缩放标签继承同一工作分工的通用调度，同时保留独立类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_ptr_array_pingpong.cu](kernel_ptr_array_pingpong.cu)

- [ ] [KernelTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103 · 选择 SM103 FP4 的向量长度 16 调度](sm103_fp4_vs16_1sm.cu)
  - `KernelTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103` 选择 SM103 FP4 的向量长度 16 调度
  - 用静态断言确认 1 SM 调度标签的默认预取策略为使用 TMA 预取。
  - CUDA 目标架构 `sm_103a`
  - 先修 无

- [ ] [KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103 · 选择 SM103 FP4 的向量长度 16 调度](sm103_fp4_vs16_2sm.cu)
  - `KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103` 选择 SM103 FP4 的向量长度 16 调度
  - 用静态断言确认 2 SM 调度标签的默认预取策略为使用 TMA 预取。
  - CUDA 目标架构 `sm_103a`
  - 先修 无

- [ ] [KernelPtrArrayTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103 · 选择 SM103 FP4 的向量长度 16 调度](sm103_ptr_array_fp4_vs16_1sm.cu)
  - `KernelPtrArrayTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103` 选择 SM103 FP4 的向量长度 16 调度
  - 用静态断言确认 1 SM 调度标签的默认预取策略为关闭。
  - CUDA 目标架构 `sm_103a`
  - 先修 无

- [ ] [KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103 · 选择 SM103 FP4 的向量长度 16 调度](sm103_ptr_array_fp4_vs16_2sm.cu)
  - `KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103` 选择 SM103 FP4 的向量长度 16 调度
  - 用静态断言确认 2 SM 调度标签的默认预取策略为关闭。
  - CUDA 目标架构 `sm_103a`
  - 先修 无

- [ ] [is_input_fp8 · 识别两个 Hopper FP8 输入类型](hopper_input_fp8.cu)
  - `is_input_fp8` 识别两个 Hopper FP8 输入类型
  - 依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。
  - CUDA 目标架构 `sm_90a`
  - 先修 [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [fp8_e5m2.cpp](../numeric/fp8_e5m2.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [is_use_rmem_A · 判断 GMMA 的 A 是否走寄存器](hopper_use_rmem_a.cu)
  - `is_use_rmem_A` 判断 GMMA 的 A 是否走寄存器
  - 依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。
  - CUDA 目标架构 `sm_90a`
  - 先修 [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [gmma_ss_tag_to_major_A · 将 A 布局转换为 GMMA 主维](hopper_ss_major_a.cu)
  - `gmma_ss_tag_to_major_A` 将 A 布局转换为 GMMA 主维
  - 依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。
  - CUDA 目标架构 `sm_90a`
  - 先修 [major.cpp](../../cute/gmma/major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [gmma_ss_tag_to_major_B · 将 B 布局转换为 GMMA 主维](hopper_ss_major_b.cu)
  - `gmma_ss_tag_to_major_B` 将 B 布局转换为 GMMA 主维
  - 依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。
  - CUDA 目标架构 `sm_90a`
  - 先修 [major.cpp](../../cute/gmma/major.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [gmma_rs_tag_to_major_A · 将 RS 路径的 A 布局转换为 GMMA 主维](hopper_rs_major_a.cu)
  - `gmma_rs_tag_to_major_A` 将 RS 路径的 A 布局转换为 GMMA 主维
  - 依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。
  - CUDA 目标架构 `sm_90a`
  - 先修 [major.cpp](../../cute/gmma/major.cpp)

- [ ] [gmma_rs_tag_to_major_B · 将 RS 路径的 B 布局转换为 GMMA 主维](hopper_rs_major_b.cu)
  - `gmma_rs_tag_to_major_B` 将 RS 路径的 B 布局转换为 GMMA 主维
  - 依据两组输入断言实际返回值。属于 CUTLASS 构建器的 detail 辅助接口。
  - CUDA 目标架构 `sm_90a`
  - 先修 [major.cpp](../../cute/gmma/major.cpp)

- [ ] [sm100_cluster_shape_to_tma_atom_B · 为 B 的 cluster 广播选择 TMA 指令](sm100_tma_atom_b.cu)
  - `sm100_cluster_shape_to_tma_atom_B` 为 B 的 cluster 广播选择 TMA 指令
  - 在 2 SM MMA 中比较 cluster 的 M 维为 2 与 4 时，B 分别选用直接加载与 multicast。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm100_tma_2sm_load.cu](../../cute/tma/sm100_tma_2sm_load.cu), [sm100_tma_2sm_load_multicast.cu](../../cute/tma/sm100_tma_2sm_load_multicast.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [StageCountAutoCarveoutEpi · 按 epilogue 的共享内存计算预留字节](stage_auto_carveout_epi.cu)
  - `StageCountAutoCarveoutEpi` 按 epilogue 的共享内存计算预留字节
  - 分别将张量缓冲区按 128 字节、流水线缓冲区按 16 字节向上取整，再相加。
  - CUDA 目标架构 `sm_90a`
  - 先修 [stage_auto.cu](stage_auto.cu)

- [ ] [SparseTmaWarpSpecializedCooperativeSm120 · SM120 稀疏 GEMM 的协作式尾处理](sparse_tma_warp_specialized_cooperative_sm_120.cu)
  - `SparseTmaWarpSpecializedCooperativeSm120` SM120 稀疏 GEMM 的协作式尾处理
  - 用两个编译断言验证它是基础调度的一个独立变体。
  - CUDA 目标架构 `sm_120a`
  - 先修 [epi_tma_cooperative.cu](epi_tma_cooperative.cu)

- [ ] [MainloopSm100TmaUmmaWarpSpecializedBlockScaled · 配置 SM100 按块缩放主循环的缓冲级数](sm100_block_scaled_dispatch.cu)
  - `MainloopSm100TmaUmmaWarpSpecializedBlockScaled` 配置 SM100 按块缩放主循环的缓冲级数
  - 对比累加器流水线为一级和两级的策略。一级会标记累加重叠，两级不会。
  - MainloopSm100TmaUmmaWarpSpecializedBlockScaled::Stages 是 A/B 与尺度加载的流水线级数，保持为 3 时仍可独立调整累加器流水线。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [MainloopSm100TmaUmmaWarpSpecializedMixedInput · 分别配置输入加载和转换的流水线](sm100_mixed_input_dispatch.cu)
  - `MainloopSm100TmaUmmaWarpSpecializedMixedInput` 分别配置输入加载和转换的流水线
  - 设置加载到转换为 3 级、转换到 MMA 为 2 级。历史接口 Stages 与加载到转换的级数一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [PersistentTileSchedulerSm100Params · 按 cluster 形状生成 SM100 调度参数](sm100_scheduler_params.cu)
  - `PersistentTileSchedulerSm100Params` 按 cluster 形状生成 SM100 调度参数
  - 从合法的 CTA 网格构造参数，核对 M 轴被分成三个 cluster，将 swizzle 设为 1 时除数置零。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_info.cu](../runtime/kernel_info.cu), [raster_order_options.cu](raster_order_options.cu), [initialize.cu](initialize.cu)

- [ ] [OpClassSimt · 为经典 GEMM 选择 SIMT 路径](op_class_simt.cu)
  - `OpClassSimt` 为经典 GEMM 选择 SIMT 路径
  - 向同一个设备 GEMM 模板传入 SIMT 及 TensorOp 标签，分别核对输出的运算类别和默认指令分块。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_op.cu](tensor_op.cu), [sm80.cpp](sm80.cpp), [tensor.cpp](../../cute/tensor/tensor.cpp), [device_gemm.cu](device_gemm.cu), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [Operand · 按 A、B、C、D 标记 GEMM 的角色](operand.cpp)
  - `Operand` 按 A、B、C、D 标记 GEMM 的角色
  - 在编译期分别选择左乘数、右乘数、输入累加矩阵和输出矩阵的形状。
  - 先修 无

- [ ] [HostTensor::resize · 在已有容量内调整逻辑范围](host_tensor_resize.cu)
  - `HostTensor::resize` 在已有容量内调整逻辑范围
  - 缩小尺寸时复用原缓冲。扩大到容量外时，按给定带填充的行距调整所需容量。
  - 先修 [host_tensor.cu](host_tensor.cu), [host_data.cu](host_data.cu), [device_data.cu](device_data.cu)

- [ ] [HostTensor::reset · 重新建立张量形状和存储](host_tensor_reset.cu)
  - `HostTensor::reset` 重新建立张量形状和存储
  - 以显式行距建立存储，再重置为紧密布局并释放之前的逻辑容量。无参形式清空张量。
  - 先修 [host_tensor.cu](host_tensor.cu), [device_data.cu](device_data.cu)

- [ ] [MinWorkspaceAlignment · 对齐工作区内各段起点](min_workspace_alignment.cu)
  - `MinWorkspaceAlignment` 对齐工作区内各段起点
  - 从已对齐的基地址逐段累加字节数并向上取整，验证每段起点、间隔和最终所需容量。
  - 先修 [round_nearest.cpp](../layout/round_nearest.cpp)

- [ ] [Gemm::EpilogueOutputOp · 从设备接口取得输出算子](device_gemm_output_op.cu)
  - `Gemm::EpilogueOutputOp` 从设备接口取得输出算子
  - 设备包装器公开其尾处理类型。这组 FP32 SIMT 参数使用每次计算一个元素的线性组合。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_gemm.cu](device_gemm.cu), [linear_combination.cu](linear_combination.cu)

- [ ] [GemmUniversal::EpilogueOutputOp · 从设备接口取得输出算子](device_gemm_universal_output_op.cu)
  - `GemmUniversal::EpilogueOutputOp` 从设备接口取得输出算子
  - 设备包装器公开其尾处理类型。这组 FP32 SIMT 参数使用每次计算一个元素的线性组合。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_universal.cu](gemm_universal.cu), [linear_combination.cu](linear_combination.cu)

- [ ] [GemmGrouped::EpilogueOutputOp · 从设备接口取得输出算子](device_grouped_output_op.cu)
  - `GemmGrouped::EpilogueOutputOp` 从设备接口取得输出算子
  - 分组包装器经 BaseGrouped 转发内核的输出算子。比较取得的类型与配置分组内核时传入的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_grouped.cu](device_grouped.cu), [linear_combination.cu](linear_combination.cu)

- [ ] [GemmUniversalAdapter::EpilogueOutputOp · 从设备接口取得输出算子](adapter_epilogue_output_op.cu)
  - `GemmUniversalAdapter::EpilogueOutputOp` 从设备接口取得输出算子
  - CuTe 3.x 适配器公开 collective 提供的操作类型。SM90 TMA 尾处理通过融合回调选定该类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [adapter_collective_epilogue.cu](adapter_collective_epilogue.cu)

- [ ] [LinearCombination::ElementOutput · 确认输出片段的存储类型](linear_combination_element_output.cu)
  - `LinearCombination::ElementOutput` 确认输出片段的存储类型
  - 用 FP32 累加值计算缩放结果，检查返回片段的元素已转换为 FP16。
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](linear_combination.cu)

- [ ] [LinearCombination::ElementCompute · 读取缩放与加法使用的精度](linear_combination_element_compute.cu)
  - `LinearCombination::ElementCompute` 读取缩放与加法使用的精度
  - 先用 FP32 保留 1 + 1/4096，再与 FP16 的旧输出 −1 相加。最终写入 FP16 的结果保留了 1/4096。
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](linear_combination.cu)

- [ ] [LinearCombination::ElementScalar · 用输出算子的标量类型绑定分组系数](linear_combination_element_scalar.cu)
  - `LinearCombination::ElementScalar` 用输出算子的标量类型绑定分组系数
  - 一个 warp 为两组读取不同地址的 alpha，每组核对 16 个结果。
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](linear_combination.cu)

- [ ] [组合 · 对照两种 Blackwell 尾处理的输出类型](sm100_epilogue_output_routes.cu)
  - FP16 TMA GEMM 的设备适配器公开融合线性组合。BF16x9 FastFP32 无共享内存配置公开经典线程线性组合，向量计数为 1。两者写入的输出元素均为 float。
  - CUDA 目标架构 `sm_100a`
  - 先修 [adapter_epilogue_output_op.cu](adapter_epilogue_output_op.cu), [linear_combination_element_output.cu](linear_combination_element_output.cu), [scaled_acc_element_output.cu](../epilogue/scaled_acc_element_output.cu), [fast_f32no_smem_warp_specialized_2sm.cu](../epilogue/fast_f32no_smem_warp_specialized_2sm.cu), [sm100_fast_fp32_smem_2sm.cu](sm100_fast_fp32_smem_2sm.cu), [sizeof_bits.cpp](../numeric/sizeof_bits.cpp)

- [ ] [Sm1xxBlockScaledConfig · 配置 NVFP4 的尺度布局](sm1xx_block_scaled_config.cu)
  - `Sm1xxBlockScaledConfig` 配置 NVFP4 的尺度布局
  - 用 16 个输入共享一个尺度，与 32 元素版本比较。两种配置都按每 128 个 M 或 N 位置、每四个 K 尺度组成基本存储块。
  - CUDA 目标架构 `sm_90a`
  - 先修 [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [Sm1xxBlockScaledConfig::SFVecSize · 读取布局配置的尺度粒度](sm1xx_block_scaled_config_sf_vec_size.cu)
  - `Sm1xxBlockScaledConfig::SFVecSize` 取得布局配置中一个尺度因子覆盖的 K 轴元素数。
  - 对相同的 K=192 计算每行的逻辑尺度数。16 元素一组需要 12 个尺度，32 元素一组需要 6 个尺度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm1xx_block_scaled_config.cu](sm1xx_block_scaled_config.cu)

- [ ] [Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA · 生成 A 的尺度坐标布局](sm1xx_block_scaled_tile_sfa.cu)
  - `Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA` 生成 A 的尺度坐标布局
  - 用不对称的 M/N 和两个批次核对偏移。A 的外轴取 M，K 每 16 个值共享一个尺度，批次间距为 3072 个尺度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm1xx_block_scaled_config.cu](sm1xx_block_scaled_config.cu), [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [Sm1xxBlockScaledConfig::tile_atom_to_shape_SFB · 生成 B 的尺度坐标布局](sm1xx_block_scaled_tile_sfb.cu)
  - `Sm1xxBlockScaledConfig::tile_atom_to_shape_SFB` 生成 B 的尺度坐标布局
  - 用不对称的 M/N 和两个批次核对偏移。B 的外轴取 N，K 每 16 个值共享一个尺度，批次间距为 4608 个尺度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm1xx_block_scaled_config.cu](sm1xx_block_scaled_config.cu), [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [CollectiveMma::Sm1xxBlkScaledConfig · 从 NVFP4 主循环取得尺度配置](collective_mma_sm1xx_block_scaled_config.cu)
  - `CollectiveMma::Sm1xxBlkScaledConfig` 从 NVFP4 主循环取得尺度配置
  - 检查主循环公开的布局配置绑定到 NVFP4 的 16 元素缩放宽度。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm100_nvf4_1sm.cu](sm100_nvf4_1sm.cu), [sm1xx_block_scaled_config.cu](sm1xx_block_scaled_config.cu)

- [ ] [CollectiveMma::ElementSF · 读取主循环采用的尺度类型](collective_mma_element_sf.cu)
  - `CollectiveMma::ElementSF` 读取主循环采用的尺度类型
  - 检查由 NVFP4 实例化的主循环将 UE4M3 作为 A、B 共同采用的尺度元素。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm100_nvf4_1sm.cu](sm100_nvf4_1sm.cu), [float_ue4m3_t.cpp](../numeric/float_ue4m3_t.cpp)

- [ ] [Arguments::ptr_SFA · 绑定 A 的尺度存储地址](block_scaled_arguments_ptr_sfa.cu)
  - `Arguments::ptr_SFA` 绑定 A 的尺度存储地址
  - 普通主循环绑定 A 的一个尺度数组，分组主循环绑定两个独立数组的地址表。检查地址层级和两个尺度值。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm100_nvf4_1sm.cu](sm100_nvf4_1sm.cu), [collective_mma_element_sf.cu](collective_mma_element_sf.cu), [sm100_ptr_array_nvf4_1sm.cu](sm100_ptr_array_nvf4_1sm.cu)

- [ ] [Arguments::layout_SFA · 向主循环传递 A 的完整尺度布局](block_scaled_arguments_layout_sfa.cu)
  - `Arguments::layout_SFA` 向主循环传递 A 的完整尺度布局
  - 将两个批次的 A 尺度坐标绑定到主循环参数，核对每组 16 个输入共享尺度，跨批次移动 3072 个尺度。
  - 分组主循环接收 A 的布局数组。对照两个形状不同的组，检查独立的尺度批次步距。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_mma_sm1xx_block_scaled_config.cu](collective_mma_sm1xx_block_scaled_config.cu), [sm1xx_block_scaled_tile_sfa.cu](sm1xx_block_scaled_tile_sfa.cu), [sm100_ptr_array_nvf4_1sm.cu](sm100_ptr_array_nvf4_1sm.cu)

- [ ] [Arguments::ptr_SFB · 绑定 B 的尺度存储地址](block_scaled_arguments_ptr_sfb.cu)
  - `Arguments::ptr_SFB` 绑定 B 的尺度存储地址
  - 普通主循环绑定 B 的一个尺度数组，分组主循环绑定两个独立数组的地址表。检查地址层级和两个尺度值。
  - CUDA 目标架构 `sm_100a`
  - 先修 [sm100_nvf4_1sm.cu](sm100_nvf4_1sm.cu), [collective_mma_element_sf.cu](collective_mma_element_sf.cu), [sm100_ptr_array_nvf4_1sm.cu](sm100_ptr_array_nvf4_1sm.cu)

- [ ] [Arguments::layout_SFB · 向主循环传递 B 的完整尺度布局](block_scaled_arguments_layout_sfb.cu)
  - `Arguments::layout_SFB` 向主循环传递 B 的完整尺度布局
  - 将两个批次的 B 尺度坐标绑定到主循环参数，核对每组 16 个输入共享尺度，跨批次移动 4608 个尺度。
  - 分组主循环接收 B 的布局数组。对照两个形状不同的组，检查独立的尺度批次步距。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_mma_sm1xx_block_scaled_config.cu](collective_mma_sm1xx_block_scaled_config.cu), [sm1xx_block_scaled_tile_sfb.cu](sm1xx_block_scaled_tile_sfb.cu), [sm100_ptr_array_nvf4_1sm.cu](sm100_ptr_array_nvf4_1sm.cu)

- [ ] [CollectiveMma::LayoutSFA · 读取 A 的尺度布局参数类型](collective_mma_layout_sfa.cu)
  - `CollectiveMma::LayoutSFA` 读取 SM100 主循环用于 A 的尺度的公开布局参数类型
  - 普通 GEMM 的 A 的尺度布局参数是布局对象。指针数组分组 GEMM 的对应参数是布局指针。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_mma_sm1xx_block_scaled_config.cu](collective_mma_sm1xx_block_scaled_config.cu), [block_scaled_arguments_layout_sfa.cu](block_scaled_arguments_layout_sfa.cu), [sm100_ptr_array_nvf4_1sm.cu](sm100_ptr_array_nvf4_1sm.cu)

- [ ] [CollectiveMma::LayoutSFB · 读取 B 的尺度布局参数类型](collective_mma_layout_sfb.cu)
  - `CollectiveMma::LayoutSFB` 读取 SM100 主循环用于 B 的尺度的公开布局参数类型
  - 普通 GEMM 的 B 的尺度布局参数是布局对象。指针数组分组 GEMM 的对应参数是布局指针。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_mma_sm1xx_block_scaled_config.cu](collective_mma_sm1xx_block_scaled_config.cu), [block_scaled_arguments_layout_sfb.cu](block_scaled_arguments_layout_sfb.cu), [sm100_ptr_array_nvf4_1sm.cu](sm100_ptr_array_nvf4_1sm.cu)

- [ ] [CollectiveMma::InternalLayoutSFA · 读取 A 的内核尺度布局类型](collective_mma_internal_layout_sfa.cu)
  - `CollectiveMma::InternalLayoutSFA` 读取 SM100 主循环用于 A 的尺度的布局对象类型
  - 指针数组分组 GEMM 接收 A 的尺度布局数组地址。内部类型去掉一层指针，表示单个 group 使用的布局。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_mma_sm1xx_block_scaled_config.cu](collective_mma_sm1xx_block_scaled_config.cu), [block_scaled_arguments_layout_sfa.cu](block_scaled_arguments_layout_sfa.cu), [sm100_ptr_array_nvf4_1sm.cu](sm100_ptr_array_nvf4_1sm.cu)

- [ ] [CollectiveMma::InternalLayoutSFB · 读取 B 的内核尺度布局类型](collective_mma_internal_layout_sfb.cu)
  - `CollectiveMma::InternalLayoutSFB` 读取 SM100 主循环用于 B 的尺度的布局对象类型
  - 指针数组分组 GEMM 接收 B 的尺度布局数组地址。内部类型去掉一层指针，表示单个 group 使用的布局。
  - CUDA 目标架构 `sm_100a`
  - 先修 [collective_mma_sm1xx_block_scaled_config.cu](collective_mma_sm1xx_block_scaled_config.cu), [block_scaled_arguments_layout_sfb.cu](block_scaled_arguments_layout_sfb.cu), [sm100_ptr_array_nvf4_1sm.cu](sm100_ptr_array_nvf4_1sm.cu)

- [ ] [GemmBlockwise · 构造 Ada FP8 块缩放 GEMM](device_gemm_blockwise.cu)
  - `GemmBlockwise` 在设备级 GEMM 类型中同时配置矩阵和块尺度参数
  - 实例化 SM89 FP8 输入和 BF16 输出的 128 元素块缩放配置，构造公开的参数对象。
  - CUDA 目标架构 `sm_89`
  - 先修 [sm89_arch_tag.cpp](../arch/sm89_arch_tag.cpp), [gemm_shape.cu](gemm_shape.cu), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [bf16.cpp](../numeric/bf16.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [tensor_op.cu](tensor_op.cu), [gemm_arguments.cu](gemm_arguments.cu)

- [ ] [GemmBlockwise::LayoutScale · 读取 Ada GEMM 的尺度布局](device_gemm_blockwise_layout_scale.cu)
  - `GemmBlockwise::LayoutScale` 取得设备级块缩放 GEMM 公开的尺度布局类型
  - 此例的尺度数据按行存储。布局宽度为 2 时，第二行的第一个尺度位于偏移 2。
  - CUDA 目标架构 `sm_89`
  - 先修 [sm89_arch_tag.cpp](../arch/sm89_arch_tag.cpp), [gemm_shape.cu](gemm_shape.cu), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [bf16.cpp](../numeric/bf16.cpp), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [device_gemm_blockwise.cu](device_gemm_blockwise.cu), [tensor_op.cu](tensor_op.cu)

- [ ] [Has_SwapAB_v · 检查 GEMM 是否交换 A 和 B](has_swap_ab.cpp)
  - `Has_SwapAB_v` 在内核分派中读取主循环类型的编译期 SwapAB 标志
  - 缺少标志和标志为 false 时都保留 M/N 顺序。标志为 true 时交换两个问题轴。
  - 先修 [make_shape.cpp](../../cute/layout/make_shape.cpp), [size.cpp](../../cute/layout/size.cpp)

- [ ] [HasAuxiliaryLoad_v · 检测主循环策略是否需要辅助加载](has_auxiliary_load.cu)
  - `HasAuxiliaryLoad_v` 读取分派策略的编译期特征，用于决定是否分配辅助加载角色
  - Hopper 指针数组 FP8 块缩放策略要求辅助加载。没有匹配特化的策略返回 false。
  - CUDA 目标架构 `sm_90a`
  - 先修 [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [sm90_blockwise_scale_config.cpp](sm90_blockwise_scale_config.cpp), [blockwise_deduce_layout_sfa.cpp](blockwise_deduce_layout_sfa.cpp), [blockwise_deduce_layout_sfb.cpp](blockwise_deduce_layout_sfb.cpp), [collective_builder.cu](collective_builder.cu), [stage_count.cu](stage_count.cu), [tensor_op.cu](tensor_op.cu), [row_major.cpp](../layout/row_major.cpp), [column_major.cpp](../layout/column_major.cpp), [shape.cpp](../../cute/layout/shape.cpp), [tuple.cpp](../epilogue/tuple.cpp), [hopper_ptr_array_blockwise_cooperative.cu](hopper_ptr_array_blockwise_cooperative.cu)

- [ ] [Sm103BlockScaledConfig · 读取 SM103 Ultra 的尺度存储块](sm103_block_scaled_config.cu)
  - `Sm103BlockScaledConfig` 读取 SM103 Ultra 的尺度存储块
  - 每组仍共享 16 个 K 元素。SM103 将 128 个 M/N 位置拆为 8×4×4，核对第 8 和第 32 个位置的尺度偏移。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm1xx_block_scaled_config.cu](sm1xx_block_scaled_config.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [Sm103BlockScaledConfig::tile_atom_to_shape_SFA · 为 SM103 Ultra 生成 A 的尺度布局](sm103_block_scaled_tile_sfa.cu)
  - `Sm103BlockScaledConfig::tile_atom_to_shape_SFA` 为 SM103 Ultra 生成 A 的尺度布局
  - 用不同的 M、N 和两个批次核对 A 的尺度布局。每 16 个 K 输入共享同一个尺度，批次间距为 3072 个尺度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm103_block_scaled_config.cu](sm103_block_scaled_config.cu), [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [Sm103BlockScaledConfig::tile_atom_to_shape_SFB · 为 SM103 Ultra 生成 B 的尺度布局](sm103_block_scaled_tile_sfb.cu)
  - `Sm103BlockScaledConfig::tile_atom_to_shape_SFB` 为 SM103 Ultra 生成 B 的尺度布局
  - 用不同的 M、N 和两个批次核对 B 的尺度布局。每 16 个 K 输入共享同一个尺度，批次间距为 4608 个尺度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm103_block_scaled_config.cu](sm103_block_scaled_config.cu), [make_shape.cpp](../../cute/layout/make_shape.cpp)

- [ ] [Gemm::GemmKernel · 读取经典 GEMM 实际选择的内核](device_gemm_kernel.cu)
  - `Gemm::GemmKernel` 读取经典 GEMM 实际选择的内核
  - 设备层的 FP32 SIMT 配置产生 float 累加的内核。检查内核的累加类型与设备配置一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_gemm.cu](device_gemm.cu)

- [ ] [GemmBlockwise::GemmKernel · 读取设备包装器选定的内核](device_gemm_blockwise_kernel.cu)
  - `GemmBlockwise::GemmKernel` 公开设备包装器选择的内核类型.
  - 从 Ada 块缩放设备包装器取得内核，读取内核在启动前需要的共享存储字节数。
  - CUDA 目标架构 `sm_89`
  - 先修 [device_gemm_blockwise.cu](device_gemm_blockwise.cu), [device_gemm_kernel.cu](device_gemm_kernel.cu)

- [ ] [GemmUniversal::GemmKernel · 从经典通用 GEMM 取得内核](device_gemm_universal_kernel.cu)
  - `GemmUniversal::GemmKernel` 从经典通用 GEMM 取得内核
  - 用设备层公开的 kernel 类型检查其内部参数可构造，设备 Arguments 与内核 Arguments 为同一类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_universal.cu](gemm_universal.cu), [gemm_universal_arguments.cu](gemm_universal_arguments.cu)

- [ ] [GemmGrouped::GemmKernel · 读取分组设备接口包装的内核](device_grouped_gemm_kernel.cu)
  - `GemmGrouped::GemmKernel` 读取分组设备接口包装的内核
  - 分组设备接口原样转发内核实参。检查由 DefaultGemmGrouped 生成的内核与设备公开的类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_grouped.cu](device_grouped.cu)

- [ ] [IsCutlass3GemmKernel · 判断 GEMM 内核是否公开 ProblemShape](is_cutlass_3_gemm_kernel.cu)
  - `IsCutlass3GemmKernel` 用内核是否存在 ProblemShape 类型来选择 CUTLASS 3.x 适配路径.
  - 从 Hopper 通用设备适配器和经典 SIMT 设备包装器分别取得内核，核对 trait 的真值.
  - CUDA 目标架构 `sm_90a`
  - 先修 [adapter_gemm_kernel.cu](adapter_gemm_kernel.cu), [device_gemm_kernel.cu](device_gemm_kernel.cu)

- [ ] [GemmUniversal::TileScheduler · 读取分组 GEMM 选择的调度器](kernel_tile_scheduler.cu)
  - `GemmUniversal::TileScheduler` 公开由 GEMM 内核选择的 tile 调度器类型.
  - 在 Hopper 指针数组分组 GEMM 中核对调度器的 Arguments 与内核参数里的 scheduler 类型一致.
  - CUDA 目标架构 `sm_90a`
  - 先修 [adapter_gemm_kernel.cu](adapter_gemm_kernel.cu), [group_problem_shape.cu](group_problem_shape.cu), [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [ptr_array_tma_warp_specialized_cooperative.cu](ptr_array_tma_warp_specialized_cooperative.cu), [streamk_arguments.cu](streamk_arguments.cu), [gemm_universal_arguments.cu](gemm_universal_arguments.cu)

- [ ] [EllGemm · 执行 Blocked-ELL 稀疏矩阵乘法](ell_gemm.cu)
  - `EllGemm` 用稀疏 A 的压缩数值与块索引访问稠密 B.
  - 将 A 的每个块行只指向 K 的第二块, 断言 FP16 输出使用 B 后半段的值.
  - CUDA 目标架构 `sm_80`
  - 先修 [device_gemm_kernel.cu](device_gemm_kernel.cu), [host_tensor.cu](host_tensor.cu), [linear_combination.cu](linear_combination.cu), [gemm_shape.cu](gemm_shape.cu), [tensor_op.cu](tensor_op.cu), [sm80.cpp](sm80.cpp), [status.cpp](status.cpp), [device_data.cu](device_data.cu), [host_data.cu](host_data.cu), [sync_device.cu](sync_device.cu), [sync_host.cu](sync_host.cu)

- [ ] [EllGemm::GemmKernel · 读取 Blocked-ELL 内核类型](ell_gemm_kernel.cu)
  - `EllGemm::GemmKernel` 公开设备包装器选定的 Blocked-ELL 内核.
  - 分别读取行主序和列主序输出配置的内核类型, 核对两个内核类型不同且保留同一尾处理算子.
  - CUDA 目标架构 `sm_80`
  - 先修 [ell_gemm.cu](ell_gemm.cu), [linear_combination_element_output.cu](linear_combination_element_output.cu)

- [ ] [DefaultGemmGroupedPerGroupScale · 配置 Ada 按组缩放的分组 GEMM](default_gemm_grouped_per_group_scale.cu)
  - `DefaultGemmGroupedPerGroupScale` 按输入布局、累加精度、分块形状和调度模式选择分组内核配置.
  - 固定 E4M3 输入及 BF16 输出, 核对省略调度参数等于设备端调度. 核对主机预计算对应另一个配置.
  - CUDA 目标架构 `sm_89`
  - 先修 [default_gemm_grouped.cu](default_gemm_grouped.cu), [group_schedule.cu](group_schedule.cu), [sm89_arch_tag.cpp](../arch/sm89_arch_tag.cpp), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [bf16.cpp](../numeric/bf16.cpp)

- [ ] [DefaultGemmGroupedPerGroupScale::GemmKernel · 取得 Ada 按组缩放内核类型](default_gemm_grouped_per_group_scale_kernel.cu)
  - `DefaultGemmGroupedPerGroupScale::GemmKernel` 取得可交给分组 GEMM 设备包装器的内核类型.
  - 从设备实时调度和主机预计算两种配置取出内核, 核对类型不同且设备包装器保留各自的内核.
  - CUDA 目标架构 `sm_89`
  - 先修 [default_gemm_grouped_per_group_scale.cu](default_gemm_grouped_per_group_scale.cu), [device_grouped_gemm_kernel.cu](device_grouped_gemm_kernel.cu)

- [ ] [CollectiveMma::TileShape · 读回构建器传入的 M、N、K 分块形状](collective_mma_tile_shape.cu)
  - `CollectiveMma::TileShape` 读回构建器传入的 M、N、K 分块形状
  - 用 M、N 大小不同的 Hopper 主循环验证 TileShape 保留构建时的 (128,64,64)。
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_collective_mainloop.cu](kernel_collective_mainloop.cu), [stage_count_fixed.cu](stage_count_fixed.cu), [size.cpp](../../cute/layout/size.cpp)

- [ ] [CollectiveMma::StrideA · 核对主循环 A 的步长类型](collective_mma_stride_a.cu)
  - `CollectiveMma::StrideA` 取得主循环读入 A 时使用的步长类型.
  - 用 Hopper FP16 主循环核对 A 的步长类型保留构建器的布局配置.
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [kernel_stride_a.cu](kernel_stride_a.cu), [tag_stride_a.cpp](../layout/tag_stride_a.cpp)

- [ ] [CollectiveMma::StrideB · 核对主循环 B 的步长类型](collective_mma_stride_b.cu)
  - `CollectiveMma::StrideB` 取得主循环读入 B 时使用的步长类型.
  - 用 Hopper FP16 主循环核对 B 的步长类型保留构建器的布局配置.
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [kernel_stride_b.cu](kernel_stride_b.cu), [tag_stride_b.cpp](../layout/tag_stride_b.cpp)

- [ ] [CollectiveMma::TiledMma · 取得主循环选定的乘加计划](collective_mma_tiled_mma.cu)
  - `CollectiveMma::TiledMma` 读取 GEMM 主循环公开的 CuTe 乘加计划类型.
  - Hopper 的标准 TMA 调度使用一个 warp group, 协作调度使用两个 warp group. 两种主循环使用同样的 CTA 分块形状, 乘加计划的线程数不同.
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_builder.cu](collective_builder.cu), [stage_count_fixed.cu](stage_count_fixed.cu), [kernel_tma_warp_specialized.cu](kernel_tma_warp_specialized.cu), [tiled_mma.cpp](../../cute/atom/tiled_mma.cpp), [tile_size.cpp](../../cute/atom/tile_size.cpp)

- [ ] [CollectiveMma::load_tail · 主循环结束前等待读槽释放](collective_mma_load_tail.cu)
  - `CollectiveMma::load_tail` 主循环生产者结束前，选出的 lane 等待所有已使用的输入槽由消费者归还。
  - 一个 warp 循环使用两个槽三次。归还后调用主循环收尾，核对写状态计数并确认设备成功退出。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_mma_tiled_mma.cu](collective_mma_tiled_mma.cu), [stage_count_fixed.cu](stage_count_fixed.cu), [kernel_tma_warp_specialized.cu](kernel_tma_warp_specialized.cu), [tma_pipeline.cu](../pipeline/tma_pipeline.cu)

- [ ] [cutlass::detail::ConversionMode · 区分窄操作数的转换方式](mixed_input_conversion_mode.cu)
  - `cutlass::detail::ConversionMode` 混合输入主循环用于选择直接转换、乘尺度、乘尺度后加零点的枚举。
  - 以窄值 3、尺度 2、零点 −1 为例，编译期分派分别得到 3、6、5。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [CollectiveMma::KernelConversionMode · 读取主循环的转换模式](collective_mma_kernel_conversion_mode.cu)
  - `CollectiveMma::KernelConversionMode` 读取混合输入主循环从窄操作数配置推导出的转换枚举值。
  - Hopper 分组主循环用 INT4 和 (INT4, BF16) 分别选择直接转换和乘尺度。
  - Blackwell 2 SM 主循环用 (INT4)、(INT4, BF16) 和 (INT4, BF16, BF16) 依次选择直接转换、乘尺度、乘尺度后加零点。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mixed_input_conversion_mode.cu](mixed_input_conversion_mode.cu), [collective_builder.cu](collective_builder.cu), [kernel_ptr_array_cooperative.cu](kernel_ptr_array_cooperative.cu), [sm100_mixed_input_2sm.cu](sm100_mixed_input_2sm.cu), [tensor_op.cu](tensor_op.cu), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [deduce_mixed_width_dtype_t · 提取操作数、尺度和零点类型](deduce_mixed_width_dtype.cu)
  - `deduce_mixed_width_dtype_t` 按索引 0、1、2 分别读取混合输入配置中的操作数、尺度和零点类型。
  - 单个操作数类型只占第 0 项，第 1、2 项为 void。
  - 含尺度的二元组第 2 项为 void，含零点的三元组第 2 项保留零点类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [int4.cpp](../numeric/int4.cpp), [bf16.cpp](../numeric/bf16.cpp), [half_t.cpp](../numeric/half_t.cpp), [tuple.cpp](../epilogue/tuple.cpp)

- [ ] [sm10x_block_scale_runtime_input_t · 选择运行期块缩放格式类型](sm10x_block_scale_runtime_input.cu)
  - `sm10x_block_scale_runtime_input_t` 按输入元素类型和运行期格式标志公开硬件数据格式参数类型。
  - 运行期格式开启时，E4M3 选择 MXF8F6F4Format，E2M1 选择 MXF4Format。
  - 关闭运行期格式时，两种元素类型均得到 void*。
  - CUDA 目标架构 `sm_90a`
  - 先修 [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp)

- [ ] [is_sm100_mma_f8f6f4 · 识别 SM100 的 F8/F6/F4 MMA](is_sm100_mma_f8f6f4.cu)
  - `is_sm100_mma_f8f6f4` 根据 MMA 归约轴长度和两个输入元素类型判断是否走 F8/F6/F4 路径。
  - 实际 K=32 MMA 和支持的两个输入类型通过检查。替换一个输入类型为 FP16，或单独将归约轴改为 16，均返回 false。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm100_mma_f8f6f4_ss.cu](../../cute/arch/sm100_mma_f8f6f4_ss.cu), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp), [make_tiled_mma.cpp](../../cute/atom/make_tiled_mma.cpp), [half_t.cpp](../numeric/half_t.cpp), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [is_sm120_f8f6f4 · 识别 SM120 的 F8/F6/F4 MMA](is_sm120_f8f6f4.cu)
  - `is_sm120_f8f6f4` 根据 MMA 归约轴长度和两个输入元素类型判断是否走 F8/F6/F4 路径。
  - 实际 K=32 MMA 和支持的两个输入类型通过检查。替换一个输入类型为 FP16，或单独将归约轴改为 16，均返回 false。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm120_16x8x32_tn.cu](../../cute/arch/sm120_16x8x32_tn.cu), [float_e2m1_t.cpp](../numeric/float_e2m1_t.cpp), [make_tiled_mma.cpp](../../cute/atom/make_tiled_mma.cpp), [half_t.cpp](../numeric/half_t.cpp), [shape.cpp](../../cute/layout/shape.cpp)

- [ ] [组合 · 为单 CTA 和双 CTA 的 SM100 MMA 划分集群](sm100_atom_cluster_layout.cu)
  - 在同一个 4×2×1 CTA 集群内，单 CTA atom 的 V 轴长为 1，双 CTA atom 的 V 轴长为 2。
  - 用 AtomThrID 划分集群后，双 CTA 的两个 V 坐标对应原 M 轴相邻的两个 CTA。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tiled_mma_atom_thr_id.cpp](../../cute/atom/tiled_mma_atom_thr_id.cpp), [sm100_mma_f16bf16_ss.cu](../../cute/arch/sm100_mma_f16bf16_ss.cu), [sm100_mma_f16bf16_2x1sm_ss.cu](../../cute/arch/sm100_mma_f16bf16_2x1sm_ss.cu), [tiled_divide.cpp](../../cute/tensor/tiled_divide.cpp), [make_tile.cpp](../../cute/tensor/make_tile.cpp), [make_layout.cpp](../../cute/layout/make_layout.cpp), [make_shape.cpp](../../cute/layout/make_shape.cpp), [size.cpp](../../cute/layout/size.cpp), [half_t.cpp](../numeric/half_t.cpp)

- [ ] [LinearCombinationClamp · 把线性尾处理结果限制在输出类型范围](linear_combination_clamp.cu)
  - `LinearCombinationClamp` 计算 alpha × accumulator + beta × source 后饱和到输出元素的数值上下界。
  - 在单 warp 上使用 INT4 输出核对八元素向量的正负越界饱和，以及非零 beta 时正常输出保持正确。
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](linear_combination.cu), [int4.cpp](../numeric/int4.cpp)

- [ ] [DynamicPersistentScheduler · 显式选择动态持久调度](dynamic_persistent_scheduler.cu)
  - `DynamicPersistentScheduler` 用动态持久调度标签选择按设备工作队列动态领取 tile 的调度类型。
  - 对 SM100 的同一 tile 和 cluster，核对显式动态标签与默认 PersistentScheduler 选择相同类型，并与静态标签区分。
  - CUDA 目标架构 `sm_90a`
  - 先修 [static_persistent_scheduler.cu](static_persistent_scheduler.cu)

- [ ] [ArrayProblemShape · 保存指针数组 GEMM 的共同形状](array_problem_shape.cu)
  - `ArrayProblemShape` 所有批次共享一组 MNKL，groups 固定为 1，L 是批次数。
  - 对三批相同形状的 GEMM 同时核对主机和单 warp 的设备读取。
  - CUDA 目标架构 `sm_90a`
  - 先修 [group_problem_shape.cu](group_problem_shape.cu)

- [ ] [CollectiveMma::SmemLayoutA · 读取主循环的A共享内存布局](collective_mma_smem_layout_a.cu)
  - `CollectiveMma::SmemLayoutA` 公开 A 输入的共享内存布局，包括 CTA tile 的逻辑坐标、swizzle 及流水线级。
  - Hopper 的 SS、RS 及 SM120 块缩放主循环布局为三阶，SM100 单 CTA、双 CTA 的 UMMA 主循环布局为四阶。核对每个 stage 的完整地址映射及互不重叠的存储范围，双 CTA 的 A 和 B 局部 tile 各覆盖全局 tile 的一半。
  - CUDA 目标架构 `sm_120a`
  - 先修 [collective_mma_tiled_mma.cu](collective_mma_tiled_mma.cu), [sm100_dense_1sm.cu](sm100_dense_1sm.cu), [sm120_nvf4.cu](sm120_nvf4.cu), [kernel_cooperative.cu](kernel_cooperative.cu), [rank.cpp](../../cute/layout/rank.cpp), [cosize.cpp](../../cute/layout/cosize.cpp), [size.cpp](../../cute/layout/size.cpp), [sm100_dense_2sm.cu](sm100_dense_2sm.cu), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp)

- [ ] [CollectiveMma::SmemLayoutB · 读取主循环的B共享内存布局](collective_mma_smem_layout_b.cu)
  - `CollectiveMma::SmemLayoutB` 公开 B 输入的共享内存布局，包括 CTA tile 的逻辑坐标、swizzle 及流水线级。
  - Hopper 的 SS、RS 及 SM120 块缩放主循环布局为三阶，SM100 单 CTA、双 CTA 的 UMMA 主循环布局为四阶。核对每个 stage 的完整地址映射及互不重叠的存储范围，双 CTA 的 A 和 B 局部 tile 各覆盖全局 tile 的一半。
  - CUDA 目标架构 `sm_120a`
  - 先修 [collective_mma_tiled_mma.cu](collective_mma_tiled_mma.cu), [sm100_dense_1sm.cu](sm100_dense_1sm.cu), [sm120_nvf4.cu](sm120_nvf4.cu), [kernel_cooperative.cu](kernel_cooperative.cu), [rank.cpp](../../cute/layout/rank.cpp), [cosize.cpp](../../cute/layout/cosize.cpp), [size.cpp](../../cute/layout/size.cpp), [sm100_dense_2sm.cu](sm100_dense_2sm.cu), [float_e4m3.cpp](../../cute/arch/float_e4m3.cpp)

- [ ] [MainloopSm90CpAsyncGmmaWarpSpecialized · SM90 cp.async 主循环策略公开常量 Stages](sm90_cpasync_dispatch.cu)
  - `MainloopSm90CpAsyncGmmaWarpSpecialized` SM90 cp.async 主循环策略公开常量 Stages
  - 以两个不同的主循环槽数实例化同一个策略，核对 Stages 和调度标签。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [cpasync_cooperative.cu](cpasync_cooperative.cu), [cpasync_pingpong.cu](cpasync_pingpong.cu), [sm90.cpp](sm90.cpp)

- [ ] [MainloopSm120TmaWarpSpecializedBlockScaled · SM120 块缩放 TMA 主循环的分派策略](sm120_block_scaled_dispatch.cu)
  - `MainloopSm120TmaWarpSpecializedBlockScaled` SM120 块缩放 TMA 主循环的分派策略
  - 核对 Stages 随 A/B 共享存储级数变化，且调度器流水线级数可独立设置。
  - CUDA 目标架构 `sm_120a`
  - 先修 [shape.cpp](../../cute/layout/shape.cpp), [sm120_nvf4.cu](sm120_nvf4.cu)
