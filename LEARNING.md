# 学习进度 0/50

✅ 已学 · ⬜ 未学 · 点接口名看断言, 点主题说明看定义和先修.

<details open><summary>cute · 0/40</summary>

<details><summary>cute/layout · 0/10</summary>

[主题说明](cute/layout/README.md)

- ⬜ [Int · 编译期整数](cute/layout/int.cpp)
- ⬜ [make_shape / rank / get · 每个轴有多长](cute/layout/make_shape.cpp)
- ⬜ [make_stride · 沿每个轴走一步有多远](cute/layout/make_stride.cpp)
- ⬜ [make_layout · 坐标如何变成偏移](cute/layout/make_layout.cpp)
- ⬜ [size · 有多少个逻辑位置](cute/layout/size.cpp)
- ⬜ [cosize · 偏移覆盖多少格](cute/layout/cosize.cpp)
- ⬜ [GenRowMajor / GenColMajor / stride · 行主序与列主序](cute/layout/major.cpp)
- ⬜ [composition · 组合两个布局](cute/layout/composition.cpp)
- ⬜ [Swizzle · 按位重排偏移](cute/layout/swizzle.cpp)
- ⬜ [logical_divide · 拆分布局的轴](cute/layout/logical_divide.cpp)

</details>

<details><summary>cute/tensor · 0/10</summary>

[主题说明](cute/tensor/README.md)

- ⬜ [make_tensor · 视图与独立存储](cute/tensor/make_tensor.cpp)
- ⬜ [make_tensor · 两个视图如何共享一次写入](cute/tensor/make_tensor_alias.cpp)
- ⬜ [make_coord / _ · 固定一轴并保留另一轴](cute/tensor/make_coord.cpp)
- ⬜ [make_identity_tensor · 用坐标追踪元素](cute/tensor/make_identity_tensor.cpp)
- ⬜ [tiled_divide · 块内位置与块编号](cute/tensor/tiled_divide.cpp)
- ⬜ [local_partition · 按线程编号选取元素](cute/tensor/local_partition.cpp)
- ⬜ [local_tile / make_tile · 按块坐标选取元素](cute/tensor/local_tile.cpp)
- ⬜ [select / Step · 把三轴坐标投影到两轴](cute/tensor/select.cpp)
- ⬜ [recast · 改变访问单位](cute/tensor/recast.cpp)
- ⬜ [make_gmem_ptr / make_smem_ptr / make_rmem_ptr · 给指针标记地址空间](cute/tensor/make_gmem_ptr.cpp)

</details>

<details><summary>cute/algorithm · 0/8</summary>

[主题说明](cute/algorithm/README.md)

- ⬜ [fill / clear · 初始化张量](cute/algorithm/clear.cpp)
- ⬜ [copy / make_fragment_like · 分配片段与复制数据](cute/algorithm/copy.cpp)
- ⬜ [copy_if · 逐元素控制写入](cute/algorithm/copy_if.cpp)
- ⬜ [copy_if · 按原坐标过滤分片](cute/algorithm/copy_if_partition.cpp)
- ⬜ [make_tensor_like · 为带空位的视图创建紧凑副本](cute/algorithm/make_tensor_like.cpp)
- ⬜ [axpby · 缩放后相加](cute/algorithm/axpby.cpp)
- ⬜ [gemm · 沿共同轴累加](cute/algorithm/gemm.cpp)
- ⬜ [axpby · 有条件地更新旧值](cute/algorithm/axpby_if.cpp)

</details>

<details><summary>cute/atom · 0/7</summary>

[主题说明](cute/atom/README.md)

- ⬜ [Copy_Atom / UniversalCopy / make_tiled_copy / partition_S / partition_D / get_thread_slice · 把复制分配给线程](cute/atom/make_tiled_copy.cpp)
- ⬜ [get_slice / partition_S · 取出线程对应的源坐标](cute/atom/partition_s.cpp)
- ⬜ [AlignedArray / copy_if · 一组元素共用一个谓词](cute/atom/aligned_array.cpp)
- ⬜ [MMA_Traits / MMA_Atom / make_tiled_mma / partition_C / partition_fragment_C · 区分输出视图和私有片段](cute/atom/make_tiled_mma.cpp)
- ⬜ [tile_size · 区分线程数和覆盖范围](cute/atom/tile_size.cpp)
- ⬜ [make_tiled_copy_A / partition_fragment_A / retile_D · 重排片段视图](cute/atom/retile_d.cpp)
- ⬜ [ARegisters / BRegisters / CRegisters / DRegisters · 从类型读取每线程寄存器数](cute/atom/registers.cpp)

</details>

<details><summary>cute/arch · 0/5</summary>

[主题说明](cute/arch/README.md)

- ⬜ [tile_to_shape · 扩展布局到指定形状](cute/arch/tile_to_shape.cpp)
- ⬜ [SM80_CP_ASYNC_CACHEALWAYS / cp_async_fence / cp_async_wait · 提交和等待复制组](cute/arch/cp_async.cu)
- ⬜ [make_tma_copy / get_tma_tensor / ClusterTransactionBarrier / tma_store_arrive / tma_store_wait · 按事务字节等待复制](cute/arch/make_tma_copy.cu)
- ⬜ [fma · 验证寄存器展开后的签名](cute/arch/gmma_fma.cpp)
- ⬜ [GmmaDescriptor · 字节偏移的编码单位](cute/arch/gmma_descriptor.cpp)

</details>

</details>

<details open><summary>cutlass · 0/10</summary>

<details><summary>cutlass/layout · 0/3</summary>

[主题说明](cutlass/layout/README.md)

- ⬜ [GemmCoord · 读取三个维度](cutlass/layout/gemm_coord.cpp)
- ⬜ [RowMajor::packed / ColumnMajor::packed · 推导行列跨度](cutlass/layout/packed.cpp)
- ⬜ [make_cute_packed_stride · 连续存储和零步长广播](cutlass/layout/make_cute_packed_stride.cpp)

</details>

<details><summary>cutlass/numeric · 0/1</summary>

[主题说明](cutlass/numeric/README.md)

- ⬜ [Array / NumericArrayConverter / make_rmem_ptr · 批量转换元素类型](cutlass/numeric/numeric_array_converter.cu)

</details>

<details><summary>cutlass/pipeline · 0/1</summary>

[主题说明](cutlass/pipeline/README.md)

- ⬜ [PipelineState · 区分槽号与轮次](cutlass/pipeline/pipeline_state.cu)

</details>

<details><summary>cutlass/epilogue · 0/1</summary>

[主题说明](cutlass/epilogue/README.md)

- ⬜ [Sm90EVT / Sm90ScalarBroadcast / Sm90AccFetch / Sm90SrcFetch · 区分表达式的输入来源](cutlass/epilogue/sm90_evt.cu)

</details>

<details><summary>cutlass/gemm · 0/4</summary>

[主题说明](cutlass/gemm/README.md)

- ⬜ [Gemm::Arguments · 绑定指针与主维步长](cutlass/gemm/gemm_arguments.cu)
- ⬜ [GemmUniversal / can_implement / get_workspace_size / initialize / run · 检查参数和工作区](cutlass/gemm/gemm_universal.cu)
- ⬜ [CollectiveBuilder / StageCountAutoCarveout / GemmUniversalAdapter · 从配置得到可调用类型](cutlass/gemm/collective_builder.cu)
- ⬜ [DefaultGemmGrouped / sufficient · 按组传入形状和指针](cutlass/gemm/gemm_grouped.cu)

</details>

</details>
