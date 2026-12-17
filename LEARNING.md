# 学习进度 0/380

✅ 已学 · ⬜ 未学 · 点接口名看断言, 点主题说明看定义和先修.

<details><summary>cute/layout · 形状、步长与偏移 · 0/35</summary>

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
- ⬜ [cute::Layout · 显式指定布局类型](cute/layout/layout.cpp)
- ⬜ [is_static · 检查长度是否编码在类型中](cute/layout/is_static.cpp)
- ⬜ [cosize_v · 按类型确定存储跨度](cute/layout/cosize_v.cpp)
- ⬜ [cute::shape · 从布局取回形状](cute/layout/shape_of.cpp)
- ⬜ [congruent · 比较轴的嵌套结构](cute/layout/congruent.cpp)
- ⬜ [ceil_div · 计算覆盖范围所需的块数](cute/layout/ceil_div.cpp)
- ⬜ [round_up · 补齐到指定倍数](cute/layout/round_up.cpp)
- ⬜ [append · 把缺少的轴补到指定数量](cute/layout/append.cpp)
- ⬜ [take · 截取连续的轴](cute/layout/take.cpp)
- ⬜ [LayoutRight · 末轴连续的紧凑布局](cute/layout/layout_right.cpp)
- ⬜ [LayoutLeft · 首轴连续的紧凑布局](cute/layout/layout_left.cpp)
- ⬜ [get_nonswizzle_portion · 取出重排之前的布局](cute/layout/get_nonswizzle_portion.cpp)
- ⬜ [coalesce · 合并可线性表达的相邻模式](cute/layout/coalesce.cpp)
- ⬜ [make_identity_layout · 保留多维坐标本身](cute/layout/identity_layout.cpp)
- ⬜ [right_inverse · 反求紧凑偏移对应的输入编号](cute/layout/right_inverse.cpp)
- ⬜ [conditional_return · 按布局条件选择不同返回类型](cute/layout/conditional_return.cpp)
- ⬜ [get_flat_coord · 把存储偏移转换为逐轴坐标](cute/layout/get_flat_coord.cpp)

</details>

<details><summary>cutlass/numeric · 元素与数组 · 0/10</summary>

[主题说明](cutlass/numeric/README.md)

- ⬜ [half_t · 半精度数值](cutlass/numeric/half_t.cpp)
- ⬜ [Array · 固定长度数组](cutlass/numeric/array.cpp)
- ⬜ [AlignedArray · 对齐由类型保证](cutlass/numeric/aligned_array.cpp)
- ⬜ [NumericArrayConverter · 批量转换元素类型](cutlass/numeric/numeric_array_converter.cu)
- ⬜ [sizeof_bits · 按位计算访问宽度](cutlass/numeric/sizeof_bits.cpp)
- ⬜ [bfloat16_t · 浮点元素的存储宽度](cutlass/numeric/bf16.cpp)
- ⬜ [float_e5m2_t · 浮点元素的存储宽度](cutlass/numeric/fp8_e5m2.cpp)
- ⬜ [int4b_t · 用 4 位表示量化权重](cutlass/numeric/int4.cpp)
- ⬜ [uint4b_t · 用 4 位表示量化权重](cutlass/numeric/uint4.cpp)
- ⬜ [cute::sizeof_bits_v · 按逻辑位宽计算打包字节数](cutlass/numeric/sizeof_bits_v.cpp)

</details>

<details><summary>cute/tensor · 张量、坐标与切片 · 0/31</summary>

[主题说明](cute/tensor/README.md)

- ⬜ [make_tensor · 视图、自有存储和别名](cute/tensor/make_tensor.cpp)
- ⬜ [Tensor · 由构造结果推导张量类型](cute/tensor/tensor.cpp)
- ⬜ [value_type · 从张量类型取得元素类型](cute/tensor/value_type.cpp)
- ⬜ [make_coord · 用一组下标定位元素](cute/tensor/make_coord.cpp)
- ⬜ [_ · 切片时保留一轴](cute/tensor/underscore.cpp)
- ⬜ [data · 取得切片的存储起点](cute/tensor/data.cpp)
- ⬜ [make_identity_tensor · 用坐标追踪元素](cute/tensor/make_identity_tensor.cpp)
- ⬜ [tiled_divide · 块内位置与块编号](cute/tensor/tiled_divide.cpp)
- ⬜ [make_tile · 组合各轴分块描述](cute/tensor/make_tile.cpp)
- ⬜ [cute::Tile · 显式写出分块类型](cute/tensor/tile.cpp)
- ⬜ [local_tile · 按块坐标选取元素](cute/tensor/local_tile.cpp)
- ⬜ [group_modes · 把相邻轴合成一个可索引的轴](cute/tensor/group_modes.cpp)
- ⬜ [print_tensor · 按逻辑坐标查看数值](cute/tensor/print_tensor.cpp)
- ⬜ [select · 提取指定的轴](cute/tensor/select.cpp)
- ⬜ [Step · 分块时忽略一个轴](cute/tensor/step.cpp)
- ⬜ [local_partition · 按线程编号选取元素](cute/tensor/local_partition.cpp)
- ⬜ [uint128_t · 128 位访问单位](cute/tensor/uint128.cpp)
- ⬜ [recast · 改变访问单位](cute/tensor/recast.cpp)
- ⬜ [make_gmem_ptr · 全局内存指针标签](cute/tensor/make_gmem_ptr.cpp)
- ⬜ [make_smem_ptr · 共享内存指针标签](cute/tensor/make_smem_ptr.cpp)
- ⬜ [make_rmem_ptr · 普通指针的默认空间](cute/tensor/make_rmem_ptr.cpp)
- ⬜ [make_ordered_layout · 指定各轴紧凑排列的优先级](cute/tensor/make_ordered_layout.cpp)
- ⬜ [flat_divide · 将块内轴和块号轴并列](cute/tensor/flat_divide.cpp)
- ⬜ [make_coord_tensor · 把布局输出当作张量元素](cute/tensor/make_coord_tensor.cpp)
- ⬜ [array_aligned · 按布局和字节对齐分配存储](cute/tensor/array_aligned.cpp)
- ⬜ [elem_less · 逐轴判断是否在边界内](cute/tensor/elem_less.cpp)
- ⬜ [lazy::transform · 按需生成坐标谓词](cute/tensor/lazy_transform.cpp)
- ⬜ [ArrayEngine · 查看张量的自有元素存储](cute/tensor/array_engine.cpp)
- ⬜ [domain_offset · 从共享缓冲区切到某条序列的起点](cute/tensor/domain_offset.cpp)
- ⬜ [zipped_divide · 把块内坐标与块编号分成两个模式](cute/tensor/zipped_divide.cpp)
- ⬜ [raw_pointer_cast · 从张量指针提取底层地址](cute/tensor/raw_pointer_cast.cpp)

</details>

<details><summary>cute/algorithm · 赋值、复制与乘加 · 0/16</summary>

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
- ⬜ [AutoVectorizingCopyWithAssumedAlignment · 声明复制可利用的对齐](cute/algorithm/auto_vector.cpp)
- ⬜ [组合 · 用坐标谓词保护二维边缘块](cute/algorithm/predicated_copy_2d.cpp)
- ⬜ [组合 · 分块计算注意力并重标定旧输出](cute/algorithm/online_attention.cpp)
- ⬜ [组合 · 从 log-sum-exp 重算概率并求注意力梯度](cute/algorithm/attention_backward.cpp)
- ⬜ [组合 · 按 log-sum-exp 合并独立的 KV 分片](cute/algorithm/split_kv_combine.cpp)
- ⬜ [组合 · 把 GEMM 的部分和送到拥有输出行的 rank](cute/algorithm/gemm_reduce_scatter.cpp)
- ⬜ [组合 · 通过页表读取压缩 KV 并完成两次乘法](cute/algorithm/paged_mla.cpp)

</details>

<details><summary>cute/atom · 复制与乘加原子 · 0/48</summary>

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
- ⬜ [UniversalFMA · 用标量乘加作为操作原子](cute/atom/universal_fma.cpp)
- ⬜ [make_fragment_C · 由输出视图构造累加片段](cute/atom/make_fragment_c.cpp)
- ⬜ [get_layoutB_TV · 把线程编号和槽位映射到 B 的偏移](cute/atom/get_layout_b_tv.cpp)
- ⬜ [get_layoutC_TV · 把线程编号和槽位映射到 C 的偏移](cute/atom/get_layout_c_tv.cpp)
- ⬜ [SM80_16x8x16_F32F16F16F32_TN · F16 输入与 FP32 累加](cute/atom/sm80_mma_f16_f32.cu)
- ⬜ [SM80_16x8x16_F32BF16BF16F32_TN · BF16 输入与 FP32 累加](cute/atom/sm80_mma_bf16_f32.cu)
- ⬜ [SM75_U16x8_LDSM_T · 按转置映射读取四块共享矩阵](cute/atom/ldsm_transpose_x4.cu)
- ⬜ [partition_shape_A · 预先计算 A 的线程分片形状](cute/atom/partition_shape_a.cpp)
- ⬜ [partition_shape_B · 按 MMA 计划推导 B 的分片形状](cute/atom/partition_shape_b.cpp)
- ⬜ [partition_shape_C · 按 MMA 计划推导 C 的分片形状](cute/atom/partition_shape_c.cpp)

</details>

<details><summary>cute/arch · 内存指令与描述符 · 0/37</summary>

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
- ⬜ [Layout_K_INTER_Atom · K 连续的 16 字节基本布局](cute/arch/layout_k_inter_atom.cpp)
- ⬜ [Layout_K_SW32_Atom · K 连续的 32 字节基本布局](cute/arch/layout_k_sw32_atom.cpp)
- ⬜ [Layout_K_SW64_Atom · K 连续的 64 字节基本布局](cute/arch/layout_k_sw64_atom.cpp)
- ⬜ [Layout_MN_INTER_Atom · MN 连续的 16 字节基本布局](cute/arch/layout_mn_inter_atom.cpp)
- ⬜ [Layout_MN_SW32_Atom · MN 连续的 32 字节基本布局](cute/arch/layout_mn_sw32_atom.cpp)
- ⬜ [Layout_MN_SW64_Atom · MN 连续的 64 字节基本布局](cute/arch/layout_mn_sw64_atom.cpp)
- ⬜ [cast_smem_ptr_to_uint · 取得共享内存地址空间中的字节地址](cute/arch/cast_smem_ptr_to_uint.cu)
- ⬜ [SM80_CP_ASYNC_CACHEGLOBAL_ZFILL · 在无效载入位置补零](cute/arch/cp_async_cacheglobal_zfill.cu)
- ⬜ [cp_async_zfill · 按谓词加载或清零一个向量](cute/arch/cutlass_cp_async_zfill.cu)

</details>

<details><summary>cutlass/runtime · 运行时状态 · 0/6</summary>

[主题说明](cutlass/runtime/README.md)

- ⬜ [CommandLine · 读取命令行参数](cutlass/runtime/command_line.cpp)
- ⬜ [DeviceAllocation · 持有可重置的设备存储](cutlass/runtime/device_allocation.cu)
- ⬜ [KernelHardwareInfo · 读取设备的 SM 数量](cutlass/runtime/kernel_info.cu)
- ⬜ [BlockCompareEqual · 验证设备缓冲区的逐位相等](cutlass/runtime/block_compare_equal.cu)
- ⬜ [BlockFillRandomUniform · 生成范围内的均匀随机元素](cutlass/runtime/block_fill_uniform.cu)
- ⬜ [canonical_lane_idx · 取得 warp 内的 lane 编号](cutlass/runtime/canonical_lane_idx.cu)

</details>

<details><summary>cute/tma · TMA 描述符与分片 · 0/21</summary>

[主题说明](cute/tma/README.md)

- ⬜ [make_tma_atom · 以单个块构造传输原子](cute/tma/make_tma_atom.cu)
- ⬜ [get_tma_descriptor · 取出描述符地址](cute/tma/get_tma_descriptor.cu)
- ⬜ [prefetch_tma_descriptor · 预取描述符](cute/tma/prefetch_tma_descriptor.cu)
- ⬜ [tma_partition · 配对全局坐标和共享内存](cute/tma/tma_partition.cu)
- ⬜ [SM90_TMA_LOAD_MULTICAST · 构造多播加载计划](cute/tma/multicast.cu)
- ⬜ [alignment_for_swizzle · 计算重排布局的基址对齐](cute/tma/alignment_for_swizzle.cpp)
- ⬜ [TmaDescriptor · 描述一个全局张量映射](cute/tma/tma_descriptor.cu)
- ⬜ [CacheHintSm90 · 编码 Hopper 的 TMA 缓存提示](cute/tma/cache_hint_sm90.cpp)
- ⬜ [tma_store_fence · 向 TMA 发布共享内存写入](cute/tma/tma_store_fence.cu)
- ⬜ [SM90_TMA_LOAD_2D · 从 2 维描述符读取一块](cute/tma/load_2d.cu)
- ⬜ [SM90_TMA_STORE_2D · 向 2 维全局张量写回](cute/tma/store_2d.cu)
- ⬜ [SM90_TMA_REDUCE_ADD_2D · 向 2 维全局张量累加](cute/tma/reduce_add_2d.cu)
- ⬜ [SM90_TMA_LOAD_3D · 从 3 维描述符读取一块](cute/tma/load_3d.cu)
- ⬜ [SM90_TMA_STORE_3D · 向 3 维全局张量写回](cute/tma/store_3d.cu)
- ⬜ [SM90_TMA_REDUCE_ADD_3D · 向 3 维全局张量累加](cute/tma/reduce_add_3d.cu)
- ⬜ [tma_desc_commit_group · 提交描述符相关的异步操作组](cute/tma/tma_desc_commit_group.cu)
- ⬜ [tma_desc_wait_group · 等待已提交组的源读取结束](cute/tma/tma_desc_wait_group.cu)
- ⬜ [make_tma_copy_A_sm90 · 从 MNK 构造 A 操作数的 TMA 计划](cute/tma/make_tma_copy_a_sm90.cu)
- ⬜ [make_tma_copy_B_sm90 · 从 MNK 构造 B 操作数的 TMA 计划](cute/tma/make_tma_copy_b_sm90.cu)
- ⬜ [make_tma_copy_C_sm90 · 为 C/D 矩阵建立二维 TMA 计划](cute/tma/make_tma_copy_c_sm90.cu)
- ⬜ [create_tma_multicast_mask · 从 CTA 布局计算 TMA 多播位掩码](cute/tma/create_tma_multicast_mask.cpp)

</details>

<details><summary>cutlass/layout · 矩阵布局与维度 · 0/16</summary>

[主题说明](cutlass/layout/README.md)

- ⬜ [GemmCoord · 读取三个维度](cutlass/layout/gemm_coord.cpp)
- ⬜ [RowMajor::packed · 行主序的行距](cutlass/layout/row_major.cpp)
- ⬜ [ColumnMajor::packed · 列主序的列距](cutlass/layout/column_major.cpp)
- ⬜ [组合 · 比较两种布局的对齐条件](cutlass/layout/packed.cpp)
- ⬜ [make_cute_packed_stride · 连续存储和零步长广播](cutlass/layout/make_cute_packed_stride.cpp)
- ⬜ [FastDivmod · 把线性编号拆成商和余数](cutlass/layout/fast_divmod.cpp)
- ⬜ [TensorRef · 把指针与矩阵布局一起传递](cutlass/layout/tensor_ref.cpp)
- ⬜ [MatrixCoord · 保存矩阵的行列坐标](cutlass/layout/matrix_coord.cpp)
- ⬜ [MatrixShape · 在类型中保存行列维度](cutlass/layout/matrix_shape.cpp)
- ⬜ [TensorView · 为矩阵引用加上逻辑范围](cutlass/layout/tensor_view.cpp)
- ⬜ [RowMajorInterleaved · 每两行交错存储](cutlass/layout/rowmajorinterleaved.cpp)
- ⬜ [ColumnMajorInterleaved · 每两列交错存储](cutlass/layout/columnmajorinterleaved.cpp)
- ⬜ [LayoutTranspose · 在类型层面切换行列布局](cutlass/layout/layout_transpose.cpp)
- ⬜ [TagToStrideA_t · A 的行主序步长](cutlass/layout/tag_stride_a.cpp)
- ⬜ [TagToStrideB_t · B 的行主序步长](cutlass/layout/tag_stride_b.cpp)
- ⬜ [TagToStrideC_t · C 的行主序步长](cutlass/layout/tag_stride_c.cpp)

</details>

<details><summary>cutlass/reference · 主机张量参考工具 · 0/5</summary>

[主题说明](cutlass/reference/README.md)

- ⬜ [TensorFill · 填充指定常量](cutlass/reference/tensor_fill.cu)
- ⬜ [TensorFillIdentity · 写入单位矩阵](cutlass/reference/tensor_fill_identity.cu)
- ⬜ [TensorEquals · 逐坐标核对结果](cutlass/reference/tensor_equals.cpp)
- ⬜ [TensorCopy · 在两种内存布局间按坐标复制](cutlass/reference/tensor_copy.cpp)
- ⬜ [BlockFillSequential · 在设备缓冲区生成等差数列](cutlass/reference/block_fill_sequential.cu)

</details>

<details><summary>cutlass/pipeline · 流水线状态 · 0/23</summary>

[主题说明](cutlass/pipeline/README.md)

- ⬜ [PipelineState · 区分槽号与轮次](cutlass/pipeline/pipeline_state.cu)
- ⬜ [NumThreadsPerWarp · 一个 warp 的线程数](cutlass/pipeline/warp_size.cpp)
- ⬜ [NumThreadsPerWarpGroup · 一个 warpgroup 的线程数](cutlass/pipeline/warpgroup_size.cpp)
- ⬜ [canonical_warp_idx_sync · 获得块内一致的 warp 编号](cutlass/pipeline/warp_idx.cu)
- ⬜ [canonical_warp_group_idx · 获得块内 warpgroup 编号](cutlass/pipeline/group_idx.cu)
- ⬜ [elect_one_sync · 从一个 warp 选出发起者](cutlass/pipeline/elect.cu)
- ⬜ [ClusterBarrier · 按到达数完成一个相位](cutlass/pipeline/cluster_barrier.cu)
- ⬜ [NamedBarrier · 按编号同步指定数量的线程](cutlass/pipeline/named_barrier.cu)
- ⬜ [PipelineTmaAsync · 配置流水线的参与者与事务大小](cutlass/pipeline/pipeline_tma_async.cu)
- ⬜ [make_producer_start_state · 从空槽开始写](cutlass/pipeline/producer_start.cu)
- ⬜ [producer_get_barrier · 取当前槽的传输屏障](cutlass/pipeline/producer_get_barrier.cu)
- ⬜ [producer_acquire · 等待可写槽位](cutlass/pipeline/producer_acquire.cu)
- ⬜ [consumer_wait · 等待当前槽完成事务](cutlass/pipeline/consumer_wait.cu)
- ⬜ [consumer_release · 通知生产者允许复用槽位](cutlass/pipeline/consumer_release.cu)
- ⬜ [producer_tail · 退出前等所有槽释放](cutlass/pipeline/producer_tail.cu)
- ⬜ [组合 · 按事务完成信号复用两个槽位](cutlass/pipeline/tma_pipeline.cu)
- ⬜ [NamedBarrierManager · 协调一次到达计数](cutlass/pipeline/named_barrier_manager.cu)
- ⬜ [PipelineAsync · 用两组屏障管理普通共享内存槽](cutlass/pipeline/pipeline_async.cu)
- ⬜ [producer_commit · 向消费者发布当前槽](cutlass/pipeline/producer_commit.cu)
- ⬜ [consumer_try_wait · 取得槽位等待令牌](cutlass/pipeline/consumer_try_wait.cu)
- ⬜ [cutlass::Barrier · 用全局计数器交接已就绪的数据](cutlass/pipeline/global_barrier.cu)
- ⬜ [OrderedSequenceBarrier · 让两个 warp 按顺序交接同一个槽](cutlass/pipeline/ordered_sequence_barrier.cu)
- ⬜ [wait_eq_reset · 消费到达计数并清零](cutlass/pipeline/global_barrier_wait_eq_reset.cu)

</details>

<details><summary>cute/gmma · 共享内存操作数与异步乘加 · 0/22</summary>

[主题说明](cute/gmma/README.md)

- ⬜ [GMMA::Major · 选择输入连续方向](cute/gmma/major.cpp)
- ⬜ [SM90_64x64x16_F32F16F16_SS · 核算共享内存输入的累加器数量](cute/gmma/ss_64.cpp)
- ⬜ [SM90_64x192x16_F32F16F16_SS · 核算共享内存输入的累加器数量](cute/gmma/ss_192.cpp)
- ⬜ [ss_op_selector · 根据静态块形状选择指令](cute/gmma/ss_op_selector.cpp)
- ⬜ [SM90_U32x4_STSM_N · 非转置写入共享内存](cute/gmma/stsm.cu)
- ⬜ [SM90_U32x2_STSM_N · 非转置写入共享内存](cute/gmma/stsm_x2.cu)
- ⬜ [SM90_U16x4_STSM_T · 转置写入共享内存](cute/gmma/stsm_transpose_x2.cu)
- ⬜ [SM90_U16x8_STSM_T · 转置写入共享内存](cute/gmma/stsm_transpose_x4.cu)
- ⬜ [make_fragment_A · 从已分片的 A 构造操作数](cute/gmma/make_fragment_a.cpp)
- ⬜ [make_fragment_B · 从已分片的 B 构造操作数](cute/gmma/make_fragment_b.cpp)
- ⬜ [warpgroup_arrive · 为异步矩阵乘建立寄存器顺序](cute/gmma/warpgroup_arrive.cu)
- ⬜ [warpgroup_commit_batch · 提交当前异步乘加组](cute/gmma/warpgroup_commit_batch.cu)
- ⬜ [warpgroup_wait · 等到只剩指定数量的未完成组](cute/gmma/warpgroup_wait.cu)
- ⬜ [组合 · 让整个 warpgroup 检查同一个内积](cute/gmma/shared_operands.cu)
- ⬜ [ss_smem_selector · 选择能整除块形状的重排布局](cute/gmma/smem_selector.cu)
- ⬜ [warpgroup_reg_alloc · 增加每线程的寄存器预算](cute/gmma/warpgroup_reg_alloc.cu)
- ⬜ [warpgroup_reg_dealloc · 减少每线程的寄存器预算](cute/gmma/warpgroup_reg_dealloc.cu)
- ⬜ [warpgroup_fence_operand · 约束编译器对累加值的排序](cute/gmma/warpgroup_fence_operand.cu)
- ⬜ [SM90_64x64x16_F16F16F16_SS · 半精度输出的寄存器打包](cute/gmma/ss_half.cpp)
- ⬜ [MMA_64x64x16_F32BF16BF16_SS · BF16 从两个共享内存描述符读取](cute/gmma/ss_bf16.cpp)
- ⬜ [MMA_64x8x8_F32TF32TF32_RS_TN · TF32 从寄存器 A 和共享内存 B 读取](cute/gmma/rs_tf32.cpp)
- ⬜ [as_position_independent_swizzle_tensor · 把共享指针的重排移到张量布局](cute/gmma/as_position_independent_swizzle_tensor.cu)

</details>

<details><summary>cutlass/epilogue · 尾处理表达式 · 0/28</summary>

[主题说明](cutlass/epilogue/README.md)

- ⬜ [Sm90ScalarBroadcast · 保存广播常量](cutlass/epilogue/scalar_broadcast.cu)
- ⬜ [Sm90AccFetch · 读取累加器](cutlass/epilogue/acc_fetch.cu)
- ⬜ [Sm90SrcFetch · 读取源矩阵](cutlass/epilogue/src_fetch.cu)
- ⬜ [FloatRoundStyle · 数值转换中的舍入方向](cutlass/epilogue/round_style.cu)
- ⬜ [multiplies · 两个同类型值相乘](cutlass/epilogue/multiplies.cpp)
- ⬜ [Sm90Compute · 描述逐元素计算](cutlass/epilogue/sm90_compute.cu)
- ⬜ [homogeneous_multiply_add · 三个同类型值的乘加](cutlass/epilogue/multiply_add.cpp)
- ⬜ [Sm90EVT · 组装嵌套参数树](cutlass/epilogue/sm90_evt.cu)
- ⬜ [plus · 逐元素加法](cutlass/epilogue/plus.cpp)
- ⬜ [minus · 逐元素减法](cutlass/epilogue/minus.cpp)
- ⬜ [Sigmoid · 把输入映射为概率值](cutlass/epilogue/sigmoid.cu)
- ⬜ [Clamp · 限制元素取值范围](cutlass/epilogue/clamp.cu)
- ⬜ [fast_log · 对正数求自然对数](cutlass/epilogue/fast_log.cu)
- ⬜ [Sm90ColBroadcast · 沿列重复同一个行值](cutlass/epilogue/col_broadcast.cu)
- ⬜ [to_underlying_arguments · 把调用参数转换成设备参数](cutlass/epilogue/underlying.cu)
- ⬜ [cute::seq · 用类型表示输入节点编号](cutlass/epilogue/seq.cpp)
- ⬜ [cute::tuple · 组合不同类型的参数](cutlass/epilogue/tuple.cpp)
- ⬜ [Sm90TopologicalVisitor · 按依赖顺序绑定节点](cutlass/epilogue/topological.cu)
- ⬜ [atomic_add · 将多个线程的值累加到同一地址](cutlass/epilogue/atomic_add.cu)
- ⬜ [Sm90ScalarReduction · 把多行多列归约到一个标量](cutlass/epilogue/scalar_reduction.cu)
- ⬜ [fusion::LinearCombination · 指定融合尾处理的线性组合](cutlass/epilogue/fusion_linear_combination.cu)
- ⬜ [ReLu · 应用可配置的下界](cutlass/epilogue/relu.cu)
- ⬜ [LinearCombinationRelu · 在线性组合后应用阈值](cutlass/epilogue/linear_relu.cu)
- ⬜ [SiLu · 对输入乘上其 sigmoid](cutlass/epilogue/silu.cu)
- ⬜ [NumericConverter · 转换一个元素并选择舍入方式](cutlass/epilogue/numeric_converter.cu)
- ⬜ [Sm90TmaWarpSpecialized · 设定尾处理的 C/D stage](cutlass/epilogue/sm90_tma_dispatch.cu)
- ⬜ [Sm90RowBroadcast · 沿 M 轴复用同一行参数](cutlass/epilogue/row_broadcast.cu)
- ⬜ [LinearCombinationSilu · 对线性组合应用 SiLU 激活](cutlass/epilogue/linear_combination_silu.cu)

</details>

<details><summary>cutlass/gemm · 设备接口参数 · 0/64</summary>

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
- ⬜ [StageCountAuto · 选择编译期调度策略](cutlass/gemm/stage_auto.cu)
- ⬜ [KernelTmaWarpSpecializedCooperative · 选择编译期调度策略](cutlass/gemm/kernel_cooperative.cu)
- ⬜ [TmaWarpSpecialized · 选择编译期调度策略](cutlass/gemm/epi_tma.cu)
- ⬜ [TmaWarpSpecializedCooperative · 选择编译期调度策略](cutlass/gemm/epi_tma_cooperative.cu)
- ⬜ [PersistentScheduler · 选择 SM90 块调度器](cutlass/gemm/persistent_scheduler.cu)
- ⬜ [StreamKScheduler · 选择 SM90 块调度器](cutlass/gemm/streamk_scheduler.cu)
- ⬜ [TileScheduler::Arguments · 设置 K 拆分与遍历方向](cutlass/gemm/streamk_arguments.cu)
- ⬜ [GemmBatched · 分开设置主维步长和批次跨度](cutlass/gemm/gemm_batched.cu)
- ⬜ [GemmSplitKParallel · 为 K 分片保留部分结果空间](cutlass/gemm/gemm_splitk_parallel.cu)
- ⬜ [OpMultiplyAdd · 指定普通乘加运算类别](cutlass/gemm/op_multiply_add.cu)
- ⬜ [GemmArray · 用指针表选择每批数据的地址](cutlass/gemm/gemm_array.cu)
- ⬜ [Sm75 · 标记 Turing 架构](cutlass/gemm/sm75.cpp)
- ⬜ [OpMultiplyAddSaturate · 为整数乘加选择饱和操作](cutlass/gemm/op_saturate.cu)
- ⬜ [SparseGemm · 读取结构化稀疏操作的压缩率](cutlass/gemm/sparse_gemm.cu)
- ⬜ [PtrArrayTmaWarpSpecializedPingpong · 选择尾处理调度标签](cutlass/gemm/ptr_array_tma_warp_specialized_pingpong.cu)
- ⬜ [PtrArrayTmaWarpSpecializedCooperative · 选择尾处理调度标签](cutlass/gemm/ptr_array_tma_warp_specialized_cooperative.cu)
- ⬜ [NoSmemWarpSpecialized · 选择尾处理调度标签](cutlass/gemm/no_smem_warp_specialized.cu)
- ⬜ [GroupProblemShape · 传递每个专家各自的 GEMM 形状](cutlass/gemm/group_problem_shape.cu)
- ⬜ [KernelTmaWarpSpecializedPingpong · 选择交替推进输出 tile 的主循环](cutlass/gemm/kernel_pingpong.cu)
- ⬜ [KernelPtrArrayTmaWarpSpecializedCooperative · 为异形问题选择指针数组主循环](cutlass/gemm/kernel_ptr_array_cooperative.cu)
- ⬜ [组合 · 跟踪持久化 GEMM 的 tile 分派](cutlass/gemm/persistent_tiles.cu)
- ⬜ [组合 · 在 GEMM 尾处理同时应用行缩放、列缩放与列偏置](cutlass/gemm/row_col_scaled_gemm.cu)
- ⬜ [组合 · 用指针数组一次运行两个不同形状的 GEMM](cutlass/gemm/adapter_grouped_call.cu)
- ⬜ [StageCount · 固定主循环的流水线深度](cutlass/gemm/stage_count_fixed.cu)
- ⬜ [KernelTmaWarpSpecializedCooperativeFP8FastAccum · 为 FP8 GEMM 选择 fast accumulation 调度](cutlass/gemm/kernel_cooperative_fp8_fast_accum.cu)
- ⬜ [KernelTmaWarpSpecializedPingpongFP8FastAccum · 选择 FP8 ping-pong 主循环](cutlass/gemm/kernel_pingpong_fp8_fast_accum.cu)
- ⬜ [KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum · 构建 FP8 指针数组的协作主循环](cutlass/gemm/kernel_ptr_array_fp8_fast_accum.cu)
- ⬜ [组合 · 将 INT4 权重按 K 分组解量化后做 GEMM](cutlass/gemm/mixed_int4_group_scale.cu)

</details>

<details><summary>cute/cluster · 集群启动与同步 · 0/8</summary>

[主题说明](cute/cluster/README.md)

- ⬜ [ClusterLaunchParams · 描述线程块怎样组成集群](cute/cluster/cluster_launch_params.cu)
- ⬜ [launch_kernel_on_cluster · 按集群配置提交 kernel](cute/cluster/cluster_launch.cu)
- ⬜ [block_rank_in_cluster · 读取当前块在集群内的编号](cute/cluster/cluster_rank.cu)
- ⬜ [cluster_sync · 同步集群内的块](cute/cluster/cluster_sync.cu)
- ⬜ [cluster_wait · 等到已到达的集群屏障完成](cute/cluster/cluster_wait.cu)
- ⬜ [cluster_arrive_relaxed · 把集群到达与等待拆成两步](cute/cluster/cluster_arrive_relaxed.cu)
- ⬜ [SM90_TMA_LOAD_MULTICAST_2D · 把 2 维 tile 送到两个线程块](cute/cluster/tma_multicast_2d.cu)
- ⬜ [SM90_TMA_LOAD_MULTICAST_3D · 把 3 维 tile 送到两个线程块](cute/cluster/tma_multicast_3d.cu)

</details>

<details><summary>cutlass/conv · 卷积尺寸与布局 · 0/10</summary>

[主题说明](cutlass/conv/README.md)

- ⬜ [Tensor4DCoord · 用名称读取 NHWC 坐标](cutlass/conv/tensor4d_coord.cpp)
- ⬜ [TensorNHWC · 计算 NHWC 布局的元素偏移](cutlass/conv/tensor_nhwc.cpp)
- ⬜ [cutlass::conv::Mode · 选择卷积或互相关模式](cutlass/conv/mode.cpp)
- ⬜ [Conv2dProblemSize · 从输入和滤波器计算输出尺寸](cutlass/conv/conv2d_size.cpp)
- ⬜ [cutlass::conv::Operator · 标识前向和两类反向问题](cutlass/conv/operator.cpp)
- ⬜ [implicit_gemm_problem_size · 换算卷积对应的矩阵尺寸](cutlass/conv/implicit_problem_size.cpp)
- ⬜ [IteratorAlgorithm · 选择卷积迭代器策略](cutlass/conv/iterator_algorithm.cpp)
- ⬜ [GemmIdentityThreadblockSwizzle · 将网格映射到输出块](cutlass/conv/identity_swizzle.cu)
- ⬜ [DefaultConv2dFprop · 生成前向卷积的内核类型](cutlass/conv/default_fprop.cu)
- ⬜ [ImplicitGemmConvolution · 把卷积内核包装成设备调用接口](cutlass/conv/implicit_conv.cu)

</details>
