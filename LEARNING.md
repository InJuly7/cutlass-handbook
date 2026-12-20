# 学习进度 19/417

已学习 19 / 417, 未学习 398.

[完整学习顺序](LEARNING_ORDER.md) - [x] 已学 - [ ] 未学

完成课程后将对应的 [ ] 改成 [x], 运行 `python3 tools/learning.py progress` 同步并记录本机时区的完成时间, 格式 MM-DD HH:MM.

## 按目标项目学习

- [FlashAttention-3 - Hopper](learning/LEARNING_FLASH_ATTN3.md)
- [FlashMLA - Hopper](learning/LEARNING_FLASHMLA.md)
- [DeepGEMM - Hopper](learning/LEARNING_DEEPGEMM.md)
- [MegaMoE - nv_dev Hopper](learning/LEARNING_MEGAMOE_NV_DEV.md)
- [MegaMoE - PR #323 Hopper](learning/LEARNING_MEGAMOE_PR323.md)
- [MegaMoE - vLLM Hopper](learning/LEARNING_MEGAMOE_VLLM.md)

<details><summary>cute/layout - 形状, 步长与偏移 - 19/78</summary>

[主题说明](cute/layout/README.md)

- [Int - 编译期整数](cute/layout/int.cpp) [x] 12-20 15:19
- [min - 限制预览范围](cute/layout/min.cu) [x] 12-20 15:19
- [max - 比较两段空间需求](cute/layout/max.cu) [x] 12-20 15:19
- [make_shape - 按轴排列长度](cute/layout/make_shape.cu) [x] 12-20 15:19
- [rank - 最外层有几个轴](cute/layout/rank.cu) [x] 12-20 15:19
- [get - 按下标取一项](cute/layout/get.cu) [x] 12-20 15:19
- [Shape - 显式写出形状类型](cute/layout/shape.cu) [x] 12-20 15:19
- [make_stride - 沿每个轴走一步有多远](cute/layout/make_stride.cu) [x] 12-20 15:19
- [Stride - 显式写出步长类型](cute/layout/stride_type.cu) [x] 12-20 15:19
- [make_layout - 坐标如何变成偏移](cute/layout/make_layout.cu) [x] 12-20 15:19
- [size - 有多少个逻辑位置](cute/layout/size.cu) [x] 12-20 15:19
- [cosize - 偏移覆盖多少格](cute/layout/cosize.cu) [x] 12-20 15:19
- [stride - 读取某一轴的步长](cute/layout/stride.cu) [x] 12-20 15:19
- [GenRowMajor - 行主序](cute/layout/gen_row_major.cu) [x] 12-20 15:19
- [GenColMajor - 列主序](cute/layout/gen_col_major.cu) [x] 12-20 15:19
- [composition - 组合两个布局](cute/layout/composition.cu) [x] 12-20 15:25
- [组合 - Warp 搬运视图与矩阵转置](cute/layout/composition_examples.cpp) [x] 12-20 15:25
- [Swizzle - 按位重排偏移](cute/layout/swizzle.cu) [ ]
- [logical_divide - 拆分布局的轴](cute/layout/logical_divide.cu) [ ]
- [cute::Layout - 显式指定布局类型](cute/layout/layout.cu) [ ]
- [cosize_v - 按类型确定存储跨度](cute/layout/cosize_v.cu) [ ]
- [cute::shape - 从布局取回形状](cute/layout/shape_of.cu) [ ]
- [ceil_div - 计算覆盖范围所需的块数](cute/layout/ceil_div.cu) [ ]
- [round_up - 补齐到指定倍数](cute/layout/round_up.cu) [ ]
- [take - 截取连续的轴](cute/layout/take.cu) [ ]
- [LayoutRight - 末轴连续的紧凑布局](cute/layout/layout_right.cu) [ ]
- [coalesce - 合并可线性表达的相邻模式](cute/layout/coalesce.cu) [ ]
- [conditional_return - 按布局条件选择不同返回类型](cute/layout/conditional_return.cu) [ ]
- [flatten - 展开层次形状和布局](cute/layout/flatten.cu) [ ]
- [make_tuple - 保留异构值的元组类型](cute/layout/make_tuple.cu) [ ]
- [cute::is_valid - 探测某个表达式能否实例化](cute/layout/is_valid.cpp) [ ]
- [cute::Underscore - 切片时保留一个维度](cute/layout/underscore.cu) [ ]
- [cute::array - 固定长度容器也支持零元素模式](cute/layout/array.cu) [ ]
- [cute::index_sequence - 用类型携带编译期下标包](cute/layout/index_sequence.cpp) [ ]
- [cute::make_index_sequence - 生成从零到上界之前的编译期下标](cute/layout/make_index_sequence.cpp) [ ]
- [CUTE_STATIC_V - 从静态表达式读取编译期整数](cute/layout/static_v.cpp) [ ]
- [CUTE_STATIC_ASSERT_V - 检查静态布尔表达式](cute/layout/static_assert_v.cpp) [ ]
- [Layout::rank - 读取布局最外层轴数](cute/layout/layout_rank.cpp) [ ]
- [append - 在尾部追加模式或补齐秩](cute/layout/append.cu) [ ]
- [blocked_product - 按轴保留块内与块间坐标的层次](cute/layout/blocked_product.cu) [ ]
- [congruent - 比较轴的嵌套结构](cute/layout/congruent.cu) [ ]
- [flat_product - 把块内模式与块间模式展开到同一层](cute/layout/flat_product.cu) [ ]
- [cute::group - 把相邻布局模式收进一个坐标](cute/layout/group.cu) [ ]
- [idx2crd - 把线性索引分解成坐标](cute/layout/idx2crd.cu) [ ]
- [is_static - 检查长度是否编码在类型中](cute/layout/is_static.cu) [ ]
- [left_inverse - 在布局像集上恢复逻辑坐标](cute/layout/left_inverse.cu) [ ]
- [logical_product - 将基础布局按互补偏移复制到多个块](cute/layout/logical_product.cu) [ ]
- [max_common_vector - 计算两个布局共同支持的连续向量长度](cute/layout/max_common_vector.cu) [ ]
- [prepend - 在前端拼入或填充模式](cute/layout/prepend.cu) [ ]
- [recast_layout - 按新元素宽度重解释布局](cute/layout/recast_layout.cu) [ ]
- [cute::replace - 替换形状或步长的一个轴](cute/layout/replace.cu) [ ]
- [right_inverse - 反求紧凑偏移对应的输入编号](cute/layout/right_inverse.cu) [ ]
- [组合 - 左逆与右逆的四种布局](cute/layout/inverse_examples.cpp) [x] 12-20 15:25
- [upcast - 把布局转换为宽元素单位](cute/layout/upcast.cu) [ ]
- [cute::is_integral - 同时识别运行期整数与静态整数](cute/layout/cute_is_integral.cpp) [ ]
- [cute::is_constant - 区分静态整数与运行时值](cute/layout/is_constant.cpp) [ ]
- [cute::product_each - 把嵌套形状每个顶层轴压成长度](cute/layout/product_each.cu) [ ]
- [make_arithmetic_tuple - 直接构造支持逐轴运算的坐标](cute/layout/make_arithmetic_tuple.cu) [ ]
- [ScaledBasis - 把标量附到分层坐标指定的叶子位置](cute/layout/scaled_basis.cu) [ ]
- [Layout::get_flat_coord - 把存储偏移转换为逐轴坐标](cute/layout/get_flat_coord.cu) [ ]
- [Layout::get_hier_coord - 从紧凑布局的偏移反算分层坐标](cute/layout/get_hier_coord.cu) [ ]
- [Layout::with_shape - 按线性坐标重新解释布局](cute/layout/with_shape.cu) [ ]
- [ArithmeticTupleIterator - 把坐标作为迭代器值](cute/layout/arithmetic_tuple_iterator.cu) [ ]
- [make_inttuple_iter - 用坐标元组作为迭代器的元素](cute/layout/make_inttuple_iter.cu) [ ]
- [Layout::get_1d_coord - 偏移反算线性逻辑坐标](cute/layout/get_1d_coord.cu) [ ]
- [basis_value - 取坐标基向量的系数](cute/layout/basis_value.cu) [ ]
- [compatible - 检查形状能否细分](cute/layout/compatible.cu) [ ]
- [complement - 补齐布局覆盖的偏移](cute/layout/complement.cu) [ ]
- [组合 - Complement 与 Concat 的 Warp 搬运布局](cute/layout/complement_examples.cpp) [x] 12-20 15:25
- [crd2idx - 坐标换算成线性偏移](cute/layout/crd2idx.cu) [ ]
- [depth - 形状的嵌套层数](cute/layout/depth.cu) [ ]
- [downcast - 用更窄元素的单位描述布局](cute/layout/downcast.cu) [ ]
- [max_alignment - 布局允许的元素对齐因子](cute/layout/max_alignment.cu) [ ]
- [max_common_layout - 两布局可共用的连续索引段](cute/layout/max_common_layout.cu) [ ]
- [print_layout - 打印坐标到偏移的表格](cute/layout/print_layout.cu) [ ]
- [raked_product - 将布局块交错展开](cute/layout/raked_product.cu) [ ]
- [zipped_product - 将逐模式乘积的块坐标归组](cute/layout/zipped_product.cu) [ ]
- [tiled_product - 保留块内组并展开块间模式](cute/layout/tiled_product.cu) [ ]

</details>

<details><summary>cutlass/numeric - 元素与数组 - 0/18</summary>

[主题说明](cutlass/numeric/README.md)

- [half_t - 半精度数值](cutlass/numeric/half_t.cu) [ ]
- [Array - 固定长度数组](cutlass/numeric/array.cu) [ ]
- [AlignedArray - 对齐由类型保证](cutlass/numeric/aligned_array.cu) [ ]
- [NumericArrayConverter - 批量转换元素类型](cutlass/numeric/numeric_array_converter.cu) [ ]
- [sizeof_bits - 按位计算访问宽度](cutlass/numeric/sizeof_bits.cpp) [ ]
- [bfloat16_t - 浮点元素的存储宽度](cutlass/numeric/bf16.cu) [ ]
- [float_e5m2_t - 浮点元素的存储宽度](cutlass/numeric/fp8_e5m2.cu) [ ]
- [int4b_t - 用 4 位表示量化权重](cutlass/numeric/int4.cu) [ ]
- [cute::sizeof_bits_v - 按逻辑位宽计算打包字节数](cutlass/numeric/sizeof_bits_v.cpp) [ ]
- [float_e2m1_t - 表示有符号的四位浮点输入](cutlass/numeric/float_e2m1_t.cu) [ ]
- [float_ue8m0_t - 用八位指数表示正的缩放因子](cutlass/numeric/float_ue8m0_t.cu) [ ]
- [cutlass::fast_tanh - 计算设备端近似双曲正切](cutlass/numeric/fast_tanh.cu) [ ]
- [cutlass::epilogue::thread::Identity - 在尾处理传递数值而不应用激活](cutlass/numeric/identity_activation.cu) [ ]
- [cutlass::gcd - 计算两个分块尺寸的最大公约数](cutlass/numeric/gcd.cu) [ ]
- [cutlass::clz - 计算整数二进制的前导零](cutlass/numeric/clz.cu) [ ]
- [cutlass::swap - 交换两个标量值](cutlass/numeric/swap.cu) [ ]
- [cutlass::ceil_div - 向上取整计算 tile 数量](cutlass/numeric/ceil_div.cu) [ ]
- [cutlass::round_up - 将数量向上对齐到倍数](cutlass/numeric/round_up.cu) [ ]

</details>

<details><summary>cute/tensor - 张量, 坐标与切片 - 0/52</summary>

[主题说明](cute/tensor/README.md)

- [make_tensor - 视图, 自有存储和别名](cute/tensor/make_tensor.cu) [ ]
- [Tensor - 由构造结果推导张量类型](cute/tensor/tensor.cu) [ ]
- [value_type - 从张量类型取得元素类型](cute/tensor/value_type.cu) [ ]
- [make_coord - 用一组下标定位元素](cute/tensor/make_coord.cu) [ ]
- [_ - 切片时保留一轴](cute/tensor/underscore.cu) [ ]
- [data - 取得切片的存储起点](cute/tensor/data.cu) [ ]
- [make_identity_tensor - 用坐标追踪元素](cute/tensor/make_identity_tensor.cu) [ ]
- [tiled_divide - 块内位置与块编号](cute/tensor/tiled_divide.cu) [ ]
- [make_tile - 组合各轴分块描述](cute/tensor/make_tile.cu) [ ]
- [cute::Tile - 显式写出分块类型](cute/tensor/tile.cpp) [ ]
- [local_tile - 按块坐标选取元素](cute/tensor/local_tile.cu) [ ]
- [group_modes - 把相邻轴合成一个可索引的轴](cute/tensor/group_modes.cu) [ ]
- [select - 提取指定的轴](cute/tensor/select.cu) [ ]
- [Step - 分块时忽略一个轴](cute/tensor/step.cu) [ ]
- [local_partition - 按线程编号选取元素](cute/tensor/local_partition.cu) [ ]
- [uint128_t - 128 位访问单位](cute/tensor/uint128.cpp) [ ]
- [recast - 改变访问单位](cute/tensor/recast.cu) [ ]
- [make_gmem_ptr - 全局内存指针标签](cute/tensor/make_gmem_ptr.cu) [ ]
- [make_smem_ptr - 共享内存指针标签](cute/tensor/make_smem_ptr.cu) [ ]
- [make_rmem_ptr - 普通指针的默认空间](cute/tensor/make_rmem_ptr.cu) [ ]
- [flat_divide - 将块内轴和块号轴并列](cute/tensor/flat_divide.cu) [ ]
- [array_aligned - 按布局和字节对齐分配存储](cute/tensor/array_aligned.cu) [ ]
- [lazy::transform - 按需生成坐标谓词](cute/tensor/lazy_transform.cu) [ ]
- [domain_offset - 从共享缓冲区切到某条序列的起点](cute/tensor/domain_offset.cu) [ ]
- [raw_pointer_cast - 从张量指针提取底层地址](cute/tensor/raw_pointer_cast.cu) [ ]
- [aligned_struct - 为自定义缓冲区声明起始对齐](cute/tensor/aligned_struct.cu) [ ]
- [is_rmem - 核对寄存器张量的地址空间标签](cute/tensor/is_rmem.cu) [ ]
- [uint_bit - 按逻辑位宽选无符号访问类型](cute/tensor/uint_bit.cpp) [ ]
- [uint_bit_t - 直接取得按位宽选出的类型](cute/tensor/uint_bit_t.cpp) [ ]
- [uint_byte_t - 按字节数选择向量访问类型](cute/tensor/uint_byte_t.cpp) [ ]
- [cute::Coord - 显式构造坐标类型](cute/tensor/coord_type.cu) [ ]
- [Tensor::layout - 取出张量的布局对象](cute/tensor/tensor_layout.cu) [ ]
- [Tensor::shape - 返回视图的各轴形状](cute/tensor/tensor_shape.cu) [ ]
- [Tensor::size - 返回视图的逻辑元素数量](cute/tensor/tensor_size.cu) [ ]
- [Tensor::stride - 返回视图的各轴步长](cute/tensor/tensor_stride.cu) [ ]
- [cute::layout - 通过自由函数取得张量布局](cute/tensor/layout_of.cu) [ ]
- [make_ordered_layout - 指定各轴紧凑排列的优先级](cute/tensor/make_ordered_layout.cu) [ ]
- [outer_partition - 固定块内坐标并取出各块对应的元素](cute/tensor/outer_partition.cu) [ ]
- [print_tensor - 按逻辑坐标查看数值](cute/tensor/print_tensor.cu) [ ]
- [zipped_divide - 把块内坐标与块编号分成两个模式](cute/tensor/zipped_divide.cu) [ ]
- [elem_less - 逐轴判断是否在边界内](cute/tensor/elem_less.cu) [ ]
- [cute::filter - 消去广播和退化轴](cute/tensor/filter.cu) [ ]
- [ArrayEngine - 查看张量的自有元素存储](cute/tensor/array_engine.cu) [ ]
- [Layout::compose - 为布局应用新的索引映射](cute/tensor/compose.cu) [ ]
- [ArrayEngine::begin - 取得自有存储的首地址](cute/tensor/array_engine_begin.cu) [ ]
- [ViewEngine - 保存借用型迭代器](cute/tensor/view_engine.cu) [ ]
- [Tensor::engine - 取回张量存储引擎](cute/tensor/tensor_engine.cu) [ ]
- [Tensor::operator&#91;&#93; - 用中括号访问元素](cute/tensor/tensor_subscript.cu) [ ]
- [ViewEngine::begin - 读取借用存储迭代器](cute/tensor/view_engine_begin.cu) [ ]
- [ViewEngine::value_type - 借用引擎的元素类型](cute/tensor/view_engine_value_type.cu) [ ]
- [counting_iterator - 用整数序列代替实际数组](cute/tensor/counting_iterator.cu) [ ]
- [inner_partition - 固定块编号取块内视图](cute/tensor/inner_partition.cu) [ ]

</details>

<details><summary>cute/algorithm - 赋值, 复制与乘加 - 0/13</summary>

[主题说明](cute/algorithm/README.md)

- [fill - 写入同一个值](cute/algorithm/fill.cu) [ ]
- [clear - 将所有位置清零](cute/algorithm/clear.cu) [ ]
- [make_fragment_like - 创建独立片段](cute/algorithm/make_fragment_like.cu) [ ]
- [copy - 分配片段与复制数据](cute/algorithm/copy.cu) [ ]
- [make_tensor_like - 为带空位的视图创建紧凑副本](cute/algorithm/make_tensor_like.cu) [ ]
- [gemm - 沿共同轴累加](cute/algorithm/gemm.cu) [ ]
- [gemm - 由输入与输出的秩选择乘加形式](cute/algorithm/gemm_dispatch.cu) [ ]
- [AutoVectorizingCopyWithAssumedAlignment - 声明复制可利用的对齐](cute/algorithm/auto_vector.cu) [ ]
- [组合 - 分块计算注意力并重标定旧输出](cute/algorithm/online_attention.cu) [ ]
- [组合 - 从 log-sum-exp 重算概率并求注意力梯度](cute/algorithm/attention_backward.cu) [ ]
- [组合 - 按 log-sum-exp 合并独立的 KV 分片](cute/algorithm/split_kv_combine.cu) [ ]
- [axpby - 缩放相加与条件写回](cute/algorithm/axpby.cu) [ ]
- [copy_if - 逐元素控制写入](cute/algorithm/copy_if.cu) [ ]

</details>

<details><summary>cute/atom - 复制与乘加原子 - 0/59</summary>

[主题说明](cute/atom/README.md)

- [UniversalCopy - 指定一次赋值的访问类型](cute/atom/universal_copy.cu) [ ]
- [Copy_Traits - 复制操作的 traits 类型](cute/atom/copy_traits.cpp) [ ]
- [Copy_Traits::ThrID - 标量复制操作的参与线程数为 1](cute/atom/copy_traits_thr_id.cpp) [ ]
- [Copy_Traits::SrcLayout - 32 位 int 的源布局中每线程负责 32 个 bit](cute/atom/copy_traits_src_layout.cpp) [ ]
- [Copy_Traits::DstLayout - 32 位 int 的目标布局中每线程负责 32 个 bit](cute/atom/copy_traits_dst_layout.cpp) [ ]
- [Copy_Atom - 将复制操作与元素类型绑定](cute/atom/copy_atom.cu) [ ]
- [Copy_Atom::NumValSrc - 源操作数中包含的逻辑元素数](cute/atom/copy_atom_num_val_src.cpp) [ ]
- [Copy_Atom::NumValDst - 目标操作数中包含的逻辑元素数](cute/atom/copy_atom_num_val_dst.cpp) [ ]
- [make_tiled_copy - 把线程布局和值布局组合为复制计划](cute/atom/make_tiled_copy.cu) [ ]
- [get_slice - 选取编号对应的线程对象](cute/atom/get_slice.cu) [ ]
- [get_thread_slice - 按编号取得复制对象](cute/atom/get_thread_slice.cu) [ ]
- [partition_S - 线程从哪里读](cute/atom/partition_s.cu) [ ]
- [partition_D - 线程向哪里写](cute/atom/partition_d.cu) [ ]
- [组合 - 按线程配对源, 片段和目标](cute/atom/tiled_copy.cu) [ ]
- [SM80_16x8x16_F16F16F16F16_TN - warp 级 mma.sync指令家族](cute/atom/sm80_mma.cpp) [ ]
- [ARegisters - 每个线程的 A 寄存器](cute/atom/a_registers.cpp) [ ]
- [BRegisters - 每个线程的 B 寄存器](cute/atom/b_registers.cpp) [ ]
- [CRegisters - 每个线程的 C 寄存器](cute/atom/c_registers.cpp) [ ]
- [DRegisters - 每个线程的 D 寄存器](cute/atom/d_registers.cpp) [ ]
- [MMA_Traits - 乘加操作的 traits 类型](cute/atom/mma_traits.cpp) [ ]
- [MMA_Traits::Shape_MNK - 读取乘加的 M, N, K](cute/atom/mma_traits_shape_mnk.cpp) [ ]
- [MMA_Atom - 把乘加操作封装为原子](cute/atom/mma_atom.cpp) [ ]
- [MMA_Atom::ThrID - 读取参与线程的布局](cute/atom/mma_atom_thr_id.cpp) [ ]
- [make_tiled_mma - 从单个原子构造乘加计划](cute/atom/make_tiled_mma.cu) [ ]
- [TiledMMA - 从返回值推导乘加计划类型](cute/atom/tiled_mma.cu) [ ]
- [tile_size - 读取三个轴的覆盖范围](cute/atom/tile_size.cu) [ ]
- [print - 查看乘加布局](cute/atom/print.cu) [ ]
- [partition_A - 定位线程的左输入](cute/atom/partition_a.cu) [ ]
- [partition_B - 定位线程的右输入](cute/atom/partition_b.cu) [ ]
- [partition_C - 线程持有的输出视图](cute/atom/partition_c.cu) [ ]
- [partition_fragment_C - 私有输出片段](cute/atom/partition_fragment_c.cu) [ ]
- [partition_fragment_A - 左输入的私有片段](cute/atom/partition_fragment_a.cu) [ ]
- [partition_fragment_B - 右输入的私有片段](cute/atom/partition_fragment_b.cu) [ ]
- [SM75_U32x4_LDSM_N - warp 从共享内存加载四块矩阵](cute/atom/ldsm.cu) [ ]
- [make_tiled_copy_A - 由乘加分工推导左输入加载计划](cute/atom/make_tiled_copy_a.cu) [ ]
- [make_tiled_copy_B - 从 B 反推加载分工](cute/atom/make_tiled_copy_b.cu) [ ]
- [make_tiled_copy_C - 从输出反推写回分工](cute/atom/make_tiled_copy_c.cu) [ ]
- [retile_D - 重排片段视图](cute/atom/retile_d.cu) [ ]
- [retile_S - 用复制源的索引查看寄存器](cute/atom/retile_s.cu) [ ]
- [组合 - 区分乘加的输入片段和输出片段](cute/atom/mma_accumulate.cu) [ ]
- [SM80_16x8x16_F16F16F16F16_TN - warp 级 mma.sync设备验证](cute/atom/sm80_mma_f16_f32.cu) [ ]
- [SM75_U16x8_LDSM_T - 按转置映射读取四块共享矩阵](cute/atom/ldsm_transpose_x4.cu) [ ]
- [partition_shape_A - 预先计算 A 的线程分片形状](cute/atom/partition_shape_a.cu) [ ]
- [DefaultCopy - 用默认复制策略处理动态步长](cute/atom/default_copy.cu) [ ]
- [TiledCopy - 把复制计划表示为具名类型](cute/atom/tiled_copy_type.cu) [ ]
- [ThrCopy - 显式表达复制计划中某个线程的视图](cute/atom/thr_copy.cu) [ ]
- [cute::ThrMMA - 用具名类型表示 MMA 的线程切片](cute/atom/thr_mma.cu) [ ]
- [MMA_Traits::ValTypeA - 读取操作 A 的逻辑元素类型](cute/atom/mma_traits_val_type_a.cpp) [ ]
- [MMA_Traits::ValTypeB - 读取操作 B 的逻辑元素类型](cute/atom/mma_traits_val_type_b.cpp) [ ]
- [UniversalFMA - 用标量乘加作为操作原子](cute/atom/universal_fma.cu) [ ]
- [print_latex - 绘制线程和值的分块映射](cute/atom/print_latex.cpp) [ ]
- [TiledMMA::get_thr_layout_vmnk - 读取 TiledMMA 的四轴线程布局](cute/atom/get_thr_layout_vmnk.cu) [ ]
- [ThrMMA::make_fragment_C - 由输出视图构造累加片段](cute/atom/make_fragment_c.cu) [ ]
- [MMA_Traits::ALayout - 线程与A元素的映射](cute/atom/mma_traits_alayout.cu) [ ]
- [MMA_Traits::BLayout - 线程与B元素的映射](cute/atom/mma_traits_blayout.cu) [ ]
- [MMA_Traits::CLayout - 线程与C元素的映射](cute/atom/mma_traits_clayout.cu) [ ]
- [MMA_Traits::ThrID - 原子逻辑线程到物理线程](cute/atom/mma_traits_thrid.cu) [ ]
- [MMA_Traits::ValTypeC - 累加值 C的元素类型](cute/atom/mma_traits_valtypec.cu) [ ]
- [MMA_Traits::ValTypeD - 结果 D的元素类型](cute/atom/mma_traits_valtyped.cu) [ ]

</details>

<details><summary>cute/arch - 内存指令与描述符 - 0/44</summary>

[主题说明](cute/arch/README.md)

- [Layout_K_SW128_Atom - 128 字节重排的连续方向](cute/arch/layout_k_sw128.cu) [ ]
- [Layout_MN_SW128_Atom - 128 字节重排的连续方向](cute/arch/layout_mn_sw128.cu) [ ]
- [tile_to_shape - 扩展布局到指定形状](cute/arch/tile_to_shape.cu) [ ]
- [SRegisters - 一次复制的源操作数](cute/arch/s_registers.cu) [ ]
- [cp_async_fence - 提交当前组](cute/arch/cp_async_fence.cu) [ ]
- [cp_async_wait - 指定允许剩余的组数](cute/arch/cp_async_wait.cu) [ ]
- [SM80_CP_ASYNC_CACHEALWAYS - 异步复制的访问宽度](cute/arch/cp_async_load.cu) [ ]
- [SM80_CP_ASYNC_CACHEGLOBAL - 一次异步复制 16 字节](cute/arch/cp_async_cacheglobal.cu) [ ]
- [组合 - 跨线程读取两组异步复制的结果](cute/arch/cp_async.cu) [ ]
- [fence_barrier_init - 发布屏障初始化](cute/arch/fence_barrier_init.cu) [ ]
- [ClusterBarrier - 共享内存中的屏障对象](cute/arch/cluster_barrier_type.cu) [ ]
- [ClusterBarrier::init - 初始化到达计数](cute/arch/cluster_barrier_init.cu) [ ]
- [ClusterBarrier::arrive - 登记一次到达](cute/arch/cluster_barrier_arrive.cu) [ ]
- [ClusterBarrier::wait - 等待指定相位结束](cute/arch/cluster_barrier_wait.cu) [ ]
- [ClusterTransactionBarrier - 到达计数和事务字节数](cute/arch/transaction_barrier.cu) [ ]
- [ClusterTransactionBarrier::arrive_and_expect_tx - 到达并登记事务字节数](cute/arch/arrive_and_expect_tx.cu) [ ]
- [fence_view_async_shared - 共享内存的异步可见性](cute/arch/fence_view_async_shared.cu) [ ]
- [SM90_TMA_LOAD - TMA 读入](cute/arch/sm90_tma_load.cu) [ ]
- [SM90_TMA_STORE - TMA 写出](cute/arch/sm90_tma_store.cu) [ ]
- [make_tma_copy - 用两种布局构造传输计划](cute/arch/make_tma_copy.cu) [ ]
- [get_tma_tensor - 按全局形状生成坐标视图](cute/arch/get_tma_tensor.cu) [ ]
- [tma_store_arrive - 提交异步写出组](cute/arch/tma_store_arrive.cu) [ ]
- [tma_store_wait - 等待写出组读取完毕](cute/arch/tma_store_wait.cu) [ ]
- [with - 绑定加载完成屏障](cute/arch/with.cu) [ ]
- [组合 - 一个 warp 协同完成 TMA 往返复制](cute/arch/tma_roundtrip.cu) [ ]
- [ScaleOut - 是否使用旧的累加值](cute/arch/scale_out.cpp) [ ]
- [MMA_64x8x32_F32E4M3E4M3_SS_TN - WGMMA 共享内存 A, B指令家族](cute/arch/gmma_n8.cpp) [ ]
- [float_e4m3_t - FP8 元素宽度](cute/arch/float_e4m3.cu) [ ]
- [LayoutType - 共享内存布局的编码](cute/arch/layout_type.cpp) [ ]
- [GmmaDescriptor - 字节偏移的编码单位](cute/arch/gmma_descriptor.cu) [ ]
- [Layout_K_INTER_Atom - K 连续的 16 字节基本布局](cute/arch/layout_k_inter_atom.cu) [ ]
- [Layout_K_SW32_Atom - K 连续的 32 字节基本布局](cute/arch/layout_k_sw32_atom.cu) [ ]
- [Layout_K_SW64_Atom - K 连续的 64 字节基本布局](cute/arch/layout_k_sw64_atom.cu) [ ]
- [Layout_MN_INTER_Atom - MN 连续的 16 字节基本布局](cute/arch/layout_mn_inter_atom.cu) [ ]
- [cast_smem_ptr_to_uint - 取得共享内存地址空间中的字节地址](cute/arch/cast_smem_ptr_to_uint.cu) [ ]
- [SM80_CP_ASYNC_CACHEGLOBAL_ZFILL - 在无效载入位置补零](cute/arch/cp_async_cacheglobal_zfill.cu) [ ]
- [cpasync_barrier_arrive - 把异步复制完成接到 mbarrier](cute/arch/cpasync_barrier_arrive.cu) [ ]
- [cpasync_barrier_arrive_noinc - 用已登记的到达等待异步复制](cute/arch/cpasync_barrier_arrive_noinc.cu) [ ]
- [cutlass::arch::cp_async_fence - 提交本线程发出的异步复制](cute/arch/cutlass_cp_async_fence.cu) [ ]
- [cutlass::arch::cp_async_wait - 等待本线程的异步复制组](cute/arch/cutlass_cp_async_wait.cu) [ ]
- [complete_transaction - 扣减屏障等待的事务字节数](cute/arch/complete_transaction.cu) [ ]
- [GmmaDescriptor::reg32_ - 访问 GMMA 描述符的低高 32 位](cute/arch/gmma_descriptor_reg32.cu) [ ]
- [cute::SM90::GMMA::DescriptorIterator - 移动 Hopper GMMA 共享操作数描述符](cute/arch/descriptor_iterator.cu) [ ]
- [ClusterTransactionBarrier::ValueType - 读取共享内存屏障的存储类型](cute/arch/transaction_barrier_value_type.cpp) [ ]

</details>

<details><summary>cutlass/runtime - 运行时状态 - 0/13</summary>

[主题说明](cutlass/runtime/README.md)

- [DeviceAllocation - 持有可重置的设备存储](cutlass/runtime/device_allocation.cu) [ ]
- [DeviceAllocation::get - 取出设备存储地址](cutlass/runtime/device_allocation_get.cu) [ ]
- [DeviceAllocation::size - 获取分配的元素数量](cutlass/runtime/device_allocation_size.cu) [ ]
- [DeviceAllocation::reset - 替换或释放设备缓冲区](cutlass/runtime/device_allocation_reset.cu) [ ]
- [KernelHardwareInfo - 保存设备调度信息](cutlass/runtime/kernel_info.cu) [ ]
- [KernelHardwareInfo::device_id - 记录 GPU 的设备编号](cutlass/runtime/kernel_info_device_id.cu) [ ]
- [KernelHardwareInfo::sm_count - 记录当前设备的 SM 数](cutlass/runtime/kernel_info_sm_count.cu) [ ]
- [KernelHardwareInfo::query_device_multiprocessor_count - 读取当前设备的 SM 数量](cutlass/runtime/query_device_multiprocessor_count.cu) [ ]
- [cutlass::arch::synclog_setup - 准备设备同步日志](cutlass/runtime/synclog_setup.cu) [ ]
- [launch_dependent_grids - 在生产者内发出依赖启动信号](cutlass/runtime/launch_dependent_grids.cu) [ ]
- [wait_on_dependent_grids - 在消费数据前等待依赖网格](cutlass/runtime/wait_on_dependent_grids.cu) [ ]
- [device_kernel - 从 CUTLASS Operator 生成 CUDA 入口](cutlass/runtime/device_kernel.cu) [ ]
- [cutlass::kernel_launch - 用主机包装器提交 CUTLASS operator](cutlass/runtime/kernel_launch.cu) [ ]

</details>

<details><summary>cute/tma - TMA 描述符与分片 - 0/27</summary>

[主题说明](cute/tma/README.md)

- [make_tma_atom - 以单个块构造传输原子](cute/tma/make_tma_atom.cu) [ ]
- [get_tma_descriptor - 取出描述符地址](cute/tma/get_tma_descriptor.cu) [ ]
- [prefetch_tma_descriptor - 预取描述符](cute/tma/prefetch_tma_descriptor.cu) [ ]
- [tma_partition - 配对全局坐标和共享内存](cute/tma/tma_partition.cu) [ ]
- [SM90_TMA_LOAD_MULTICAST - 构造多播加载计划](cute/tma/multicast.cu) [ ]
- [alignment_for_swizzle - 计算重排布局的基址对齐](cute/tma/alignment_for_swizzle.cpp) [ ]
- [TmaDescriptor - 描述一个全局张量映射](cute/tma/tma_descriptor.cu) [ ]
- [CacheHintSm90 - 编码 Hopper 的 TMA 缓存提示](cute/tma/cache_hint_sm90.cpp) [ ]
- [tma_store_fence - 向 TMA 发布共享内存写入](cute/tma/tma_store_fence.cu) [ ]
- [SM90_TMA_LOAD_2D - 从 2 维描述符读取一块](cute/tma/load_2d.cu) [ ]
- [SM90_TMA_STORE_2D - 向 2 维全局张量写回](cute/tma/store_2d.cu) [ ]
- [SM90_TMA_REDUCE_ADD_2D - 向 2 维全局张量累加](cute/tma/reduce_add_2d.cu) [ ]
- [SM90_TMA_LOAD_3D - 从 3 维描述符读取一块](cute/tma/load_3d.cu) [ ]
- [SM90_TMA_STORE_3D - 向 3 维全局张量写回](cute/tma/store_3d.cu) [ ]
- [SM90_TMA_REDUCE_ADD_3D - 向 3 维全局张量累加](cute/tma/reduce_add_3d.cu) [ ]
- [tma_desc_commit_group - 提交描述符相关的异步操作组](cute/tma/tma_desc_commit_group.cu) [ ]
- [tma_desc_wait_group - 等待已提交组的源读取结束](cute/tma/tma_desc_wait_group.cu) [ ]
- [make_tma_copy_A_sm90 - 从 MNK 构造 A 操作数的 TMA 计划](cute/tma/make_tma_copy_a_sm90.cu) [ ]
- [make_tma_copy_B_sm90 - 从 MNK 构造 B 操作数的 TMA 计划](cute/tma/make_tma_copy_b_sm90.cu) [ ]
- [SM90_BULK_COPY_G2S - 按字节传输连续的全局内存区间](cute/tma/bulk_copy_g2s.cu) [ ]
- [SM90_BULK_COPY_S2G - 把共享内存的一段连续字节写回全局内存](cute/tma/bulk_copy_s2g.cu) [ ]
- [cute::prefetch - 用复制原子预取 TMA 源数据](cute/tma/prefetch.cu) [ ]
- [SM90_TMA_LOAD_4D - 加载 4 维张量的一块](cute/tma/load_4d.cu) [ ]
- [SM90_TMA_LOAD_5D - 加载 5 维张量的一块](cute/tma/load_5d.cu) [ ]
- [SM90_BULK_COPY_AUTO - 根据张量地址空间选择 bulk copy 方向](cute/tma/bulk_copy_auto.cu) [ ]
- [SM90_TMA_STORE_5D - 向五维全局张量写回](cute/tma/store_5d.cu) [ ]
- [sm90_cluster_shape_to_tma_atom - 从单轴 CTA 集群大小选择 TMA 加载类型](cute/tma/sm90_cluster_shape_to_tma_atom.cpp) [ ]

</details>

<details><summary>cutlass/layout - 矩阵布局与维度 - 0/5</summary>

[主题说明](cutlass/layout/README.md)

- [FastDivmod - 把线性编号拆成商和余数](cutlass/layout/fast_divmod.cu) [ ]
- [FastDivmod::divmod - 返回商并写回余数](cutlass/layout/fast_divmod_mod.cu) [ ]
- [FastDivmod::div - 用预计算除数求商](cutlass/layout/fast_divmod_div.cu) [ ]
- [FastDivmod::divide - 用 divide 接口求商](cutlass/layout/fast_divmod_divide.cu) [ ]
- [FastDivmod::divisor - 读取预计算使用的除数](cutlass/layout/fast_divmod_divisor.cu) [ ]

</details>

<details><summary>cutlass/pipeline - 流水线状态 - 0/53</summary>

[主题说明](cutlass/pipeline/README.md)

- [PipelineState - 构造流水线游标](cutlass/pipeline/pipeline_state.cu) [ ]
- [PipelineState::index - 两个槽交替](cutlass/pipeline/pipeline_state_index.cu) [ ]
- [PipelineState::phase - 每绕过所有槽位翻转相位](cutlass/pipeline/pipeline_state_phase.cu) [ ]
- [PipelineState::count - 计数不会随槽号回绕](cutlass/pipeline/pipeline_state_count.cu) [ ]
- [PipelineState::advance - 一次跨过多个槽](cutlass/pipeline/pipeline_state_advance.cu) [ ]
- [NumThreadsPerWarp - 一个 warp 的线程数](cutlass/pipeline/warp_size.cpp) [ ]
- [NumThreadsPerWarpGroup - 一个 warpgroup 的线程数](cutlass/pipeline/warpgroup_size.cpp) [ ]
- [canonical_warp_idx_sync - 获得块内一致的 warp 编号](cutlass/pipeline/warp_idx.cu) [ ]
- [canonical_warp_group_idx - 获得块内 warpgroup 编号](cutlass/pipeline/group_idx.cu) [ ]
- [elect_one_sync - 从一个 warp 选出发起者](cutlass/pipeline/elect.cu) [ ]
- [组合 - 按到达数完成连续两个屏障相位](cutlass/pipeline/cluster_barrier.cu) [ ]
- [NamedBarrier - 保存屏障编号与参与线程数](cutlass/pipeline/named_barrier.cu) [ ]
- [PipelineTmaAsync - 定义多槽 TMA 流水线类型](cutlass/pipeline/pipeline_tma_async.cu) [ ]
- [Pipeline::ThreadCategory - 标记流水线线程的参与角色](cutlass/pipeline/tma_thread_category.cu) [ ]
- [PipelineTmaAsync::Params::transaction_bytes - 每次 TMA 事务等待的字节数, 与槽数无关](cutlass/pipeline/tma_transaction_bytes.cu) [ ]
- [PipelineTmaAsync::Params::num_consumers - 指定消费端参加释放屏障的线程数](cutlass/pipeline/tma_num_consumers.cu) [ ]
- [PipelineTmaAsync::Params::is_leader - 一个 warp 中只有 lane 0 被标记为登记事务的 leader](cutlass/pipeline/tma_is_leader.cu) [ ]
- [PipelineTmaAsync::SharedStorage::full_barrier_ - 每个槽对应一个 full 屏障, 记录生产完成](cutlass/pipeline/tma_full_barriers.cu) [ ]
- [PipelineTmaAsync::SharedStorage::empty_barrier_ - 每个槽对应一个 empty 屏障, 记录消费释放](cutlass/pipeline/tma_empty_barriers.cu) [ ]
- [make_producer_start_state - 从空槽开始写](cutlass/pipeline/producer_start.cu) [ ]
- [producer_get_barrier - 取当前槽的传输屏障](cutlass/pipeline/producer_get_barrier.cu) [ ]
- [producer_acquire - 等待可写槽位](cutlass/pipeline/producer_acquire.cu) [ ]
- [consumer_wait - 等待当前槽完成事务](cutlass/pipeline/consumer_wait.cu) [ ]
- [consumer_release - 通知生产者允许复用槽位](cutlass/pipeline/consumer_release.cu) [ ]
- [producer_tail - 退出前等所有槽释放](cutlass/pipeline/producer_tail.cu) [ ]
- [组合 - 按事务完成信号复用两个槽位](cutlass/pipeline/tma_pipeline.cu) [ ]
- [PipelineAsync - 用两组屏障管理普通共享内存槽](cutlass/pipeline/pipeline_async.cu) [ ]
- [producer_commit - 向消费者发布当前槽](cutlass/pipeline/producer_commit.cu) [ ]
- [BarrierStatus - 表示屏障探测的结果](cutlass/pipeline/barrier_status.cu) [ ]
- [ConsumerToken - 把探测状态交给消费者](cutlass/pipeline/consumer_token.cu) [ ]
- [consumer_try_wait - 取得槽位等待令牌](cutlass/pipeline/consumer_try_wait.cu) [ ]
- [cutlass::Barrier - 全局计数信号量类型](cutlass/pipeline/global_barrier.cu) [ ]
- [NamedBarrier::arrive - 让生产 warp 到达后继续](cutlass/pipeline/named_barrier_arrive.cu) [ ]
- [ReservedNamedBarriers - 区分库保留编号与用户屏障编号](cutlass/pipeline/reserved_named_barriers.cpp) [ ]
- [NamedBarrier::sync - 在指定编号屏障同步](cutlass/pipeline/named_barrier_sync.cu) [ ]
- [cutlass::detail::SyncwarpSync - 使用 warp 同步策略](cutlass/pipeline/syncwarp_sync.cu) [ ]
- [SyncwarpSync::sync - 同步同一 warp 的线程](cutlass/pipeline/syncwarp_sync_member.cu) [ ]
- [GenericBarrier - 选择 warp 内同步策略传递全局标志](cutlass/pipeline/generic_warp_barrier.cu) [ ]
- [GenericBarrier::arrive_inc - 递增全局计数以发布数据](cutlass/pipeline/generic_barrier_arrive_inc.cu) [ ]
- [GenericBarrier::wait_eq - 等待全局计数等于指定编号](cutlass/pipeline/generic_barrier_wait_eq.cu) [ ]
- [ClusterBarrier::try_wait - 探测共享屏障的相位是否已结束](cutlass/pipeline/cluster_barrier_try_wait.cu) [ ]
- [cutlass::arch::synclog_emit_named_barrier_arrive - 记录命名屏障到达事件](cutlass/pipeline/synclog_named_barrier_arrive.cu) [ ]
- [cutlass::arch::synclog_emit_named_barrier_arrive_and_wait - 记录命名屏障到达并等待事件](cutlass/pipeline/synclog_named_barrier_arrive_and_wait.cu) [ ]
- [PipelineTransactionAsync - 验证生产者到达与事务字节计数](cutlass/pipeline/pipeline_transaction_async.cu) [ ]
- [FullBarrier - 识别流水线满槽屏障](cutlass/pipeline/full_barrier.cu) [ ]
- [EmptyBarrier - 识别流水线空槽屏障](cutlass/pipeline/empty_barrier.cu) [ ]
- [NamedBarrier::arrive_and_wait - 在同一命名屏障到达并等待其他 warp](cutlass/pipeline/named_barrier_arrive_and_wait.cu) [ ]
- [NumWarpsPerWarpGroup - 读取 warpgroup 的 warp 数量](cutlass/pipeline/warps_per_warpgroup.cpp) [ ]
- [initialize_barrier_array_pair_aligned - 批量初始化每个流水线槽的成对屏障](cutlass/pipeline/initialize_barrier_array_pair_aligned.cu) [ ]
- [PipelineAsync::Params::producer_arv_count - 配置 full 屏障的生产到达次数](cutlass/pipeline/pipeline_async_producer_arv_count.cu) [ ]
- [PipelineAsync::Params::consumer_arv_count - 配置 empty 屏障的消费到达次数](cutlass/pipeline/pipeline_async_consumer_arv_count.cu) [ ]
- [elect_one_leader_sync - 取得 warp 中被选中的线程及其 lane 编号](cutlass/pipeline/elect_one_leader_sync.cu) [ ]
- [ClusterBarrier::test_wait - 非阻塞查询屏障相位完成状态](cutlass/pipeline/cluster_barrier_test_wait.cu) [ ]

</details>

<details><summary>cute/gmma - 共享内存操作数与异步乘加 - 0/28</summary>

[主题说明](cute/gmma/README.md)

- [GMMA::Major - 选择输入连续方向](cute/gmma/major.cpp) [ ]
- [ss_op_selector - 根据静态块形状选择指令](cute/gmma/ss_op_selector.cpp) [ ]
- [SM90_U32x4_STSM_N - 非转置写入共享内存](cute/gmma/stsm.cu) [ ]
- [SM90_U32x2_STSM_N - 非转置写入共享内存](cute/gmma/stsm_x2.cu) [ ]
- [SM90_U16x4_STSM_T - 转置写入共享内存](cute/gmma/stsm_transpose_x2.cu) [ ]
- [SM90_U16x8_STSM_T - 转置写入共享内存](cute/gmma/stsm_transpose_x4.cu) [ ]
- [make_fragment_A - 从已分片的 A 构造操作数](cute/gmma/make_fragment_a.cu) [ ]
- [make_fragment_B - 从已分片的 B 构造操作数](cute/gmma/make_fragment_b.cu) [ ]
- [warpgroup_arrive - 为异步矩阵乘建立寄存器顺序](cute/gmma/warpgroup_arrive.cu) [ ]
- [warpgroup_commit_batch - 提交当前异步乘加组](cute/gmma/warpgroup_commit_batch.cu) [ ]
- [warpgroup_wait - 等到只剩指定数量的未完成组](cute/gmma/warpgroup_wait.cu) [ ]
- [组合 - 让整个 warpgroup 检查同一个内积](cute/gmma/shared_operands.cu) [ ]
- [ss_smem_selector - 选择能整除块形状的重排布局](cute/gmma/smem_selector.cu) [ ]
- [warpgroup_reg_dealloc - 减少每线程的寄存器预算](cute/gmma/warpgroup_reg_dealloc.cu) [ ]
- [warpgroup_reg_alloc - 增加每线程的寄存器预算](cute/gmma/warpgroup_reg_alloc.cu) [ ]
- [warpgroup_fence_operand - 约束编译器对累加值的排序](cute/gmma/warpgroup_fence_operand.cu) [ ]
- [fma - 直接提交 WGMMA 寄存器乘加](cute/gmma/fma.cu) [ ]
- [MMA_64x8x8_F32TF32TF32_RS_TN - WGMMA 寄存器 A, 共享内存 B指令家族](cute/gmma/rs_tf32.cpp) [ ]
- [as_position_independent_swizzle_tensor - 把共享指针的重排移到张量布局](cute/gmma/as_position_independent_swizzle_tensor.cu) [ ]
- [MMA_64x8x32_F32E4M3E4M3_SS_TN - WGMMA 共享内存 A, B设备验证](cute/gmma/mma_64x8x16_f32bf16bf16_ss.cu) [ ]
- [MMA_64x8x8_F32TF32TF32_RS_TN - WGMMA 寄存器 A, 共享内存 B设备验证](cute/gmma/mma_64x8x32_f32e4m3e4m3_rs_tn.cu) [ ]
- [rs_op_selector - 选择寄存器 A 与共享内存 B 的 GMMA](cute/gmma/rs_op_selector.cpp) [ ]
- [TiledMMA::FrgTypeA - 检查 A 片段的存储形式](cute/gmma/tiled_mma_frg_type_a.cpp) [ ]
- [TiledMMA::accumulate_ - 控制 WGMMA 是否保留累加片段](cute/gmma/tiled_mma_accumulate.cu) [ ]
- [Layout_SW128_Atom - 按主序选择 128 字节 swizzle 原子](cute/gmma/layout_sw128_atom.cpp) [ ]
- [Layout_INTER_Atom - 按主序选择无 swizzle 的交错原子](cute/gmma/layout_inter_atom.cpp) [ ]
- [iter_adaptor::get - 逐层取得被包装的指针](cute/gmma/iter_adaptor_get.cu) [ ]
- [as_position_independent_swizzle_layout - 将地址 swizzle 转成元素布局](cute/gmma/as_position_independent_swizzle_layout.cu) [ ]

</details>

<details><summary>cutlass/epilogue - 尾处理表达式 - 0/2</summary>

[主题说明](cutlass/epilogue/README.md)

- [cute::tuple - 组合不同类型的参数](cutlass/epilogue/tuple.cu) [ ]
- [sm90_get_smem_store_op_for_accumulator - 根据输出主序和 tile 选择 STSM 写回类型](cutlass/epilogue/sm90_get_smem_store_op_for_accumulator.cpp) [ ]

</details>

<details><summary>cutlass/gemm - 设备接口参数 - 0/3</summary>

[主题说明](cutlass/gemm/README.md)

- [Status - 区分成功和失败](cutlass/gemm/status.cpp) [ ]
- [Sm90 - 目标架构标签](cutlass/gemm/sm90.cpp) [ ]
- [cutlassGetStatusString - 把 CUTLASS 状态转换成诊断文本](cutlass/gemm/status_string.cpp) [ ]

</details>

<details><summary>cute/cluster - 集群启动与同步 - 0/13</summary>

[主题说明](cute/cluster/README.md)

- [ClusterLaunchParams - 描述线程块怎样组成集群](cute/cluster/cluster_launch_params.cu) [ ]
- [launch_kernel_on_cluster - 按集群配置提交 kernel](cute/cluster/cluster_launch.cu) [ ]
- [block_rank_in_cluster - 读取当前块在集群内的编号](cute/cluster/cluster_rank.cu) [ ]
- [cluster_sync - 同步集群内的块](cute/cluster/cluster_sync.cu) [ ]
- [cluster_wait - 等到已到达的集群屏障完成](cute/cluster/cluster_wait.cu) [ ]
- [cluster_arrive_relaxed - 把集群到达与等待拆成两步](cute/cluster/cluster_arrive_relaxed.cu) [ ]
- [SM90_TMA_LOAD_MULTICAST_2D - 把 2 维 tile 送到两个线程块](cute/cluster/tma_multicast_2d.cu) [ ]
- [SM90_TMA_LOAD_MULTICAST_3D - 把 3 维 tile 送到两个线程块](cute/cluster/tma_multicast_3d.cu) [ ]
- [block_id_in_cluster - 读取集群内的三维块坐标](cute/cluster/block_id_in_cluster.cu) [ ]
- [cutlass::ClusterLauncher::launch - 显式提交集群 kernel 参数](cute/cluster/cluster_launcher_launch.cu) [ ]
- [SM90_TMA_LOAD_MULTICAST_4D - 向两个块多播 4 维张量的一块](cute/cluster/tma_multicast_4d.cu) [ ]
- [SM90_TMA_LOAD_MULTICAST_5D - 向两个块多播 5 维张量的一块](cute/cluster/tma_multicast_5d.cu) [ ]
- [cluster_id_in_grid - 读取网格中的集群坐标](cute/cluster/cluster_id_in_grid.cu) [ ]

</details>

<details><summary>cute/util - CuTe 转发与调试工具 - 0/9</summary>

[主题说明](cute/util/README.md)

- [thread0 - 只让整个网格的首线程执行](cute/util/thread0.cu) [ ]
- [cute::for_each - 将同一操作应用到元组的各轴](cute/util/for_each.cu) [ ]
- [cute::int_sequence - 用类型携带编译期 int 序列](cute/util/int_sequence.cpp) [ ]
- [make_int_sequence - 核对长度 3 的 int 序列从 0 开始, 长度 0 产生空序列](cute/util/make_int_sequence.cpp) [ ]
- [bool_constant - 把布尔值保留在类型中](cute/util/bool_constant.cpp) [ ]
- [cute::gcd - 计算公约数选择共用分块粒度](cute/util/gcd.cu) [ ]
- [cute::abs - 取得标量的绝对值](cute/util/abs.cu) [ ]
- [is_std_integral - 辨别标准整数类型](cute/util/is_std_integral.cpp) [ ]
- [thread - 筛选指定 block 中的 lane](cute/util/thread.cu) [ ]

</details>
