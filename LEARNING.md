# 学习进度 0/168

✅ 已学 · ⬜ 未学 · 点接口名看断言, 点主题说明看定义和先修.

<details><summary>cute/layout · 形状、步长与偏移 · 0/18</summary>

[主题说明](cute/layout/README.md)

- ⬜ [Int · 编译期整数](cute/layout/int.cpp)
- ⬜ [min · 限制预览范围](cute/layout/min.cpp)
- ⬜ [max · 比较两段空间需求](cute/layout/max.cpp)
- ⬜ [make_shape · 按轴排列长度](cute/layout/make_shape.cpp)
- ⬜ [Shape · 显式写出形状类型](cute/layout/shape.cpp)
- ⬜ [rank · 最外层有几个轴](cute/layout/rank.cpp)
- ⬜ [get · 按下标取一项](cute/layout/get.cpp)
- ⬜ [make_stride · 沿每个轴走一步有多远](cute/layout/make_stride.cpp)
- ⬜ [Stride · 显式写出步长类型](cute/layout/stride_type.cpp)
- ⬜ [make_layout · 坐标如何变成偏移](cute/layout/make_layout.cpp)
- ⬜ [size · 有多少个逻辑位置](cute/layout/size.cpp)
- ⬜ [cosize · 偏移覆盖多少格](cute/layout/cosize.cpp)
- ⬜ [stride · 读取某一轴的步长](cute/layout/stride.cpp)
- ⬜ [GenRowMajor · 行主序](cute/layout/gen_row_major.cpp)
- ⬜ [GenColMajor · 列主序](cute/layout/gen_col_major.cpp)
- ⬜ [composition · 组合两个布局](cute/layout/composition.cpp)
- ⬜ [Swizzle · 按位重排偏移](cute/layout/swizzle.cpp)
- ⬜ [logical_divide · 拆分布局的轴](cute/layout/logical_divide.cpp)

</details>

<details><summary>cutlass/numeric · 元素与数组 · 0/4</summary>

[主题说明](cutlass/numeric/README.md)

- ⬜ [half_t · 半精度数值](cutlass/numeric/half_t.cpp)
- ⬜ [Array · 固定长度数组](cutlass/numeric/array.cpp)
- ⬜ [AlignedArray · 对齐由类型保证](cutlass/numeric/aligned_array.cpp)
- ⬜ [NumericArrayConverter · 批量转换元素类型](cutlass/numeric/numeric_array_converter.cu)

</details>

<details><summary>cute/tensor · 张量、坐标与切片 · 0/21</summary>

[主题说明](cute/tensor/README.md)

- ⬜ [make_tensor · 视图、自有存储和别名](cute/tensor/make_tensor.cpp)
- ⬜ [Tensor · 由构造结果推导张量类型](cute/tensor/tensor.cpp)
- ⬜ [value_type · 从张量类型取得元素类型](cute/tensor/value_type.cpp)
- ⬜ [make_coord · 用一组下标定位元素](cute/tensor/make_coord.cpp)
- ⬜ [_ · 切片时保留一轴](cute/tensor/underscore.cpp)
- ⬜ [data · 取得切片的存储起点](cute/tensor/data.cpp)
- ⬜ [make_identity_tensor · 用坐标追踪元素](cute/tensor/make_identity_tensor.cpp)
- ⬜ [tiled_divide · 块内位置与块编号](cute/tensor/tiled_divide.cpp)
- ⬜ [local_partition · 按线程编号选取元素](cute/tensor/local_partition.cpp)
- ⬜ [make_tile · 组合各轴分块描述](cute/tensor/make_tile.cpp)
- ⬜ [cute::Tile · 显式写出分块类型](cute/tensor/tile.cpp)
- ⬜ [local_tile · 按块坐标选取元素](cute/tensor/local_tile.cpp)
- ⬜ [group_modes · 把相邻轴合成一个可索引的轴](cute/tensor/group_modes.cpp)
- ⬜ [print_tensor · 按逻辑坐标查看数值](cute/tensor/print_tensor.cpp)
- ⬜ [select · 提取指定的轴](cute/tensor/select.cpp)
- ⬜ [Step · 分块时忽略一个轴](cute/tensor/step.cpp)
- ⬜ [uint128_t · 128 位访问单位](cute/tensor/uint128.cpp)
- ⬜ [recast · 改变访问单位](cute/tensor/recast.cpp)
- ⬜ [make_gmem_ptr · 全局内存指针标签](cute/tensor/make_gmem_ptr.cpp)
- ⬜ [make_smem_ptr · 共享内存指针标签](cute/tensor/make_smem_ptr.cpp)
- ⬜ [make_rmem_ptr · 普通指针的默认空间](cute/tensor/make_rmem_ptr.cpp)

</details>

<details><summary>cute/algorithm · 赋值、复制与乘加 · 0/9</summary>

[主题说明](cute/algorithm/README.md)

- ⬜ [fill · 写入同一个值](cute/algorithm/fill.cpp)
- ⬜ [clear · 将所有位置清零](cute/algorithm/clear.cpp)
- ⬜ [make_fragment_like · 创建独立片段](cute/algorithm/make_fragment_like.cpp)
- ⬜ [copy · 分配片段与复制数据](cute/algorithm/copy.cpp)
- ⬜ [copy_if · 逐元素控制写入](cute/algorithm/copy_if.cpp)
- ⬜ [组合 · 用原坐标过滤分片](cute/algorithm/copy_partition.cpp)
- ⬜ [make_tensor_like · 为带空位的视图创建紧凑副本](cute/algorithm/make_tensor_like.cpp)
- ⬜ [axpby · 缩放相加与条件写回](cute/algorithm/axpby.cpp)
- ⬜ [gemm · 沿共同轴累加](cute/algorithm/gemm.cpp)

</details>

<details><summary>cute/atom · 复制与乘加原子 · 0/38</summary>

[主题说明](cute/atom/README.md)

- ⬜ [UniversalCopy · 指定一次赋值的访问类型](cute/atom/universal_copy.cpp)
- ⬜ [Copy_Traits · 查看一次复制的线程数和位布局](cute/atom/copy_traits.cpp)
- ⬜ [Copy_Atom · 一次操作对应多少个值](cute/atom/copy_atom.cpp)
- ⬜ [make_tiled_copy · 把线程布局和值布局组合为复制计划](cute/atom/make_tiled_copy.cpp)
- ⬜ [get_slice · 选取编号对应的线程对象](cute/atom/get_slice.cpp)
- ⬜ [get_thread_slice · 按编号取得复制对象](cute/atom/get_thread_slice.cpp)
- ⬜ [partition_S · 线程从哪里读](cute/atom/partition_s.cpp)
- ⬜ [partition_D · 线程向哪里写](cute/atom/partition_d.cpp)
- ⬜ [组合 · 按线程配对源、片段和目标](cute/atom/tiled_copy.cpp)
- ⬜ [组合 · 按原坐标生成列谓词](cute/atom/partition_coords.cpp)
- ⬜ [组合 · 每组四个值共用一个谓词](cute/atom/vector_copy.cpp)
- ⬜ [SM80_16x8x16_F16F16F16F16_TN · 识别单个 warp 的乘加指令](cute/atom/sm80_mma.cpp)
- ⬜ [ARegisters · 每个线程的 A 寄存器](cute/atom/a_registers.cpp)
- ⬜ [BRegisters · 每个线程的 B 寄存器](cute/atom/b_registers.cpp)
- ⬜ [CRegisters · 每个线程的 C 寄存器](cute/atom/c_registers.cpp)
- ⬜ [DRegisters · 每个线程的 D 寄存器](cute/atom/d_registers.cpp)
- ⬜ [组合 · 核对一个 warp 的寄存器总容量](cute/atom/registers.cpp)
- ⬜ [MMA_Traits · 从操作类型读取矩阵形状](cute/atom/mma_traits.cpp)
- ⬜ [MMA_Atom · 读取乘加原子需要的线程数](cute/atom/mma_atom.cpp)
- ⬜ [make_tiled_mma · 从单个原子构造乘加计划](cute/atom/make_tiled_mma.cpp)
- ⬜ [TiledMMA · 从返回值推导乘加计划类型](cute/atom/tiled_mma.cpp)
- ⬜ [tile_size · 读取三个轴的覆盖范围](cute/atom/tile_size.cpp)
- ⬜ [print · 查看乘加布局](cute/atom/print.cpp)
- ⬜ [partition_A · 定位线程的左输入](cute/atom/partition_a.cpp)
- ⬜ [partition_B · 定位线程的右输入](cute/atom/partition_b.cpp)
- ⬜ [partition_C · 线程持有的输出视图](cute/atom/partition_c.cpp)
- ⬜ [partition_fragment_C · 私有输出片段](cute/atom/partition_fragment_c.cpp)
- ⬜ [组合 · 核对输出覆盖和片段大小](cute/atom/mma_coverage.cpp)
- ⬜ [partition_fragment_A · 左输入的私有片段](cute/atom/partition_fragment_a.cpp)
- ⬜ [partition_fragment_B · 右输入的私有片段](cute/atom/partition_fragment_b.cpp)
- ⬜ [SM75_U32x4_LDSM_N · 共享内存加载的目标宽度](cute/atom/ldsm.cpp)
- ⬜ [make_tiled_copy_A · 由乘加分工推导左输入加载计划](cute/atom/make_tiled_copy_a.cpp)
- ⬜ [make_tiled_copy_B · 从 B 反推加载分工](cute/atom/make_tiled_copy_b.cpp)
- ⬜ [make_tiled_copy_C · 从输出反推写回分工](cute/atom/make_tiled_copy_c.cpp)
- ⬜ [retile_D · 重排片段视图](cute/atom/retile_d.cpp)
- ⬜ [retile_S · 用复制源的索引查看寄存器](cute/atom/retile_s.cpp)
- ⬜ [组合 · 合并源视图的两个重复轴](cute/atom/grouped_view.cpp)
- ⬜ [组合 · 区分乘加的输入片段和输出片段](cute/atom/mma_accumulate.cu)

</details>

<details><summary>cute/arch · 内存指令与描述符 · 0/28</summary>

[主题说明](cute/arch/README.md)

- ⬜ [Layout_K_SW128_Atom · 128 字节重排的连续方向](cute/arch/layout_k_sw128.cpp)
- ⬜ [Layout_MN_SW128_Atom · 128 字节重排的连续方向](cute/arch/layout_mn_sw128.cpp)
- ⬜ [tile_to_shape · 扩展布局到指定形状](cute/arch/tile_to_shape.cpp)
- ⬜ [SRegisters · 一次复制的源操作数](cute/arch/s_registers.cu)
- ⬜ [SM80_CP_ASYNC_CACHEALWAYS · 异步复制的访问宽度](cute/arch/cp_async_load.cu)
- ⬜ [cp_async_fence · 提交当前组](cute/arch/cp_async_fence.cu)
- ⬜ [cp_async_wait · 指定允许剩余的组数](cute/arch/cp_async_wait.cu)
- ⬜ [SM80_CP_ASYNC_CACHEGLOBAL · 一次异步复制 16 字节](cute/arch/cp_async_cacheglobal.cu)
- ⬜ [组合 · 从位布局推导一次异步搬运的元素数](cute/arch/cacheglobal_atom.cpp)
- ⬜ [组合 · 跨线程读取两组异步复制的结果](cute/arch/cp_async.cu)
- ⬜ [fence_barrier_init · 发布屏障初始化](cute/arch/fence_barrier_init.cu)
- ⬜ [ClusterTransactionBarrier · 到达计数和事务字节数](cute/arch/transaction_barrier.cu)
- ⬜ [fence_view_async_shared · 共享内存的异步可见性](cute/arch/fence_view_async_shared.cu)
- ⬜ [SM90_TMA_LOAD · TMA 读入](cute/arch/sm90_tma_load.cu)
- ⬜ [SM90_TMA_STORE · TMA 写出](cute/arch/sm90_tma_store.cu)
- ⬜ [make_tma_copy · 用两种布局构造传输计划](cute/arch/make_tma_copy.cu)
- ⬜ [get_tma_tensor · 按全局形状生成坐标视图](cute/arch/get_tma_tensor.cu)
- ⬜ [tma_store_arrive · 提交异步写出组](cute/arch/tma_store_arrive.cu)
- ⬜ [tma_store_wait · 等待写出组读取完毕](cute/arch/tma_store_wait.cu)
- ⬜ [with · 绑定加载完成屏障](cute/arch/with.cu)
- ⬜ [组合 · 一个 warp 协同完成 TMA 往返复制](cute/arch/tma_roundtrip.cu)
- ⬜ [ScaleOut · 是否使用旧的累加值](cute/arch/scale_out.cpp)
- ⬜ [MMA_64x8x32_F32E4M3E4M3_SS_TN · 每线程的累加器数量](cute/arch/gmma_n8.cpp)
- ⬜ [MMA_64x64x32_F32E4M3E4M3_SS_TN · 每线程的累加器数量](cute/arch/gmma_n64.cpp)
- ⬜ [fma · 验证寄存器展开后的签名](cute/arch/gmma_fma.cpp)
- ⬜ [float_e4m3_t · FP8 元素宽度](cute/arch/float_e4m3.cpp)
- ⬜ [LayoutType · 共享内存布局的编码](cute/arch/layout_type.cpp)
- ⬜ [GmmaDescriptor · 字节偏移的编码单位](cute/arch/gmma_descriptor.cpp)

</details>

<details><summary>cutlass/layout · 矩阵布局与维度 · 0/5</summary>

[主题说明](cutlass/layout/README.md)

- ⬜ [GemmCoord · 读取三个维度](cutlass/layout/gemm_coord.cpp)
- ⬜ [RowMajor::packed · 行主序的行距](cutlass/layout/row_major.cpp)
- ⬜ [ColumnMajor::packed · 列主序的列距](cutlass/layout/column_major.cpp)
- ⬜ [组合 · 比较两种布局的对齐条件](cutlass/layout/packed.cpp)
- ⬜ [make_cute_packed_stride · 连续存储和零步长广播](cutlass/layout/make_cute_packed_stride.cpp)

</details>

<details><summary>cutlass/pipeline · 流水线状态 · 0/1</summary>

[主题说明](cutlass/pipeline/README.md)

- ⬜ [PipelineState · 区分槽号与轮次](cutlass/pipeline/pipeline_state.cu)

</details>

<details><summary>cutlass/epilogue · 尾处理表达式 · 0/8</summary>

[主题说明](cutlass/epilogue/README.md)

- ⬜ [Sm90ScalarBroadcast · 保存广播常量](cutlass/epilogue/scalar_broadcast.cu)
- ⬜ [Sm90AccFetch · 读取累加器](cutlass/epilogue/acc_fetch.cu)
- ⬜ [Sm90SrcFetch · 读取源矩阵](cutlass/epilogue/src_fetch.cu)
- ⬜ [FloatRoundStyle · 数值转换中的舍入方向](cutlass/epilogue/round_style.cu)
- ⬜ [multiplies · 两个同类型值相乘](cutlass/epilogue/multiplies.cpp)
- ⬜ [Sm90Compute · 描述逐元素计算](cutlass/epilogue/sm90_compute.cu)
- ⬜ [homogeneous_multiply_add · 三个同类型值的乘加](cutlass/epilogue/multiply_add.cpp)
- ⬜ [Sm90EVT · 组装嵌套参数树](cutlass/epilogue/sm90_evt.cu)

</details>

<details><summary>cutlass/gemm · 设备接口参数 · 0/36</summary>

[主题说明](cutlass/gemm/README.md)

- ⬜ [device::Gemm · 绑定输入输出类型](cutlass/gemm/device_gemm.cu)
- ⬜ [Gemm::Arguments · 绑定形状和步长](cutlass/gemm/gemm_arguments.cu)
- ⬜ [Status · 区分成功和失败](cutlass/gemm/status.cpp)
- ⬜ [can_implement · 检查给定参数](cutlass/gemm/can_implement.cu)
- ⬜ [get_workspace_size · 查询工作区字节数](cutlass/gemm/get_workspace_size.cu)
- ⬜ [device_memory::allocation · 按元素数量申请设备存储](cutlass/gemm/allocation.cu)
- ⬜ [initialize · 准备设备端参数](cutlass/gemm/initialize.cu)
- ⬜ [run · 提交已经初始化的操作](cutlass/gemm/run.cu)
- ⬜ [GemmUniversalMode · 单次与批量调用模式](cutlass/gemm/universal_mode.cpp)
- ⬜ [device::GemmUniversal · 配置通用调用模式](cutlass/gemm/gemm_universal.cu)
- ⬜ [组合 · 验证矩阵跨度与行步长](cutlass/gemm/universal_call.cu)
- ⬜ [StageCountAutoCarveout · 预留共享存储容量](cutlass/gemm/stage_count.cu)
- ⬜ [Sm80 · 目标架构标签](cutlass/gemm/sm80.cpp)
- ⬜ [Sm90 · 目标架构标签](cutlass/gemm/sm90.cpp)
- ⬜ [OpClassTensorOp · 选择张量核心操作类别](cutlass/gemm/tensor_op.cu)
- ⬜ [EpilogueTileAuto · 自动选择尾处理的分块形状](cutlass/gemm/epilogue_tile.cu)
- ⬜ [EpilogueScheduleAuto · 自动选择尾处理的调度方式](cutlass/gemm/epilogue_schedule.cu)
- ⬜ [KernelScheduleAuto · 自动选择主循环的调度方式](cutlass/gemm/kernel_schedule.cu)
- ⬜ [CollectiveBuilder · 选择主循环和尾处理类型](cutlass/gemm/collective_builder.cu)
- ⬜ [kernel::GemmUniversal · 组合主循环和尾处理](cutlass/gemm/kernel_universal.cu)
- ⬜ [GemmUniversalAdapter · 包装内核类型](cutlass/gemm/universal_adapter.cu)
- ⬜ [HostTensor · 同时持有主机和设备存储](cutlass/gemm/host_tensor.cu)
- ⬜ [host_data · 取得主机副本的起始指针](cutlass/gemm/host_data.cu)
- ⬜ [device_data · 取得设备副本的起始指针](cutlass/gemm/device_data.cu)
- ⬜ [sync_device · 把主机副本复制到设备](cutlass/gemm/sync_device.cu)
- ⬜ [sync_host · 从设备恢复主机副本](cutlass/gemm/sync_host.cu)
- ⬜ [组合 · 绑定步长并提交适配器](cutlass/gemm/adapter_call.cu)
- ⬜ [GemmShape · 静态块的三个轴](cutlass/gemm/gemm_shape.cu)
- ⬜ [LinearCombination · 每次处理的元素数](cutlass/gemm/linear_combination.cu)
- ⬜ [GroupScheduleMode · 分组调度发生在哪里](cutlass/gemm/group_schedule.cu)
- ⬜ [GemmBatchedIdentityThreadblockSwizzle · 从矩阵尺寸得到块网格](cutlass/gemm/batched_swizzle.cu)
- ⬜ [ComplexTransform · 输入是否需要共轭](cutlass/gemm/complex_transform.cpp)
- ⬜ [DefaultGemmGrouped · 选择分组内核](cutlass/gemm/default_gemm_grouped.cu)
- ⬜ [device::GemmGrouped · 为分组内核提供主机接口](cutlass/gemm/device_grouped.cu)
- ⬜ [sufficient · 估计启动块数](cutlass/gemm/sufficient.cu)
- ⬜ [组合 · 准备两组形状和指针数组](cutlass/gemm/grouped_call.cu)

</details>
