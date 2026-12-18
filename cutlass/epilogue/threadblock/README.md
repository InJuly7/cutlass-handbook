# 经典 epilogue 的线程和指针参数

从输出线程映射生成迭代器的多级读写步距。

- [ ] [make_OutputTileThreadMapDesc · 把 epilogue 的线程映射实例化为可传递的描述](make_output_tile_thread_map_desc.cu)
  - `make_OutputTileThreadMapDesc` 把 epilogue 的线程映射实例化为可传递的描述
  - 从 CTA 输出线程图取得总线程数、每次访问的元素数和行方向步距。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [output_tile_thread_layout.cu](../../gemm/v2/output_tile_thread_layout.cu)

- [ ] [OutputTileOptimalThreadMap::Iterations · 读出尾处理每线程的分轴访问次数](output_tile_optimal_thread_map_iterations.cu)
  - `OutputTileOptimalThreadMap::Iterations` 读出尾处理每线程的分轴访问次数
  - 通过已学的 OutputTileThreadLayout 读取继承的输出线程图。对一个 64×64 的 warp tile，核对每线程访问 8 个行位置，每个行位置访问 1 个列向量。
  - CUDA 目标架构 `sm_90a`
  - 先修 [output_tile_thread_layout.cu](../../gemm/v2/output_tile_thread_layout.cu)

- [ ] [OutputTileOptimalThreadMap::Delta · 读取尾处理向量访问的坐标步距](output_tile_optimal_thread_map_delta.cu)
  - `OutputTileOptimalThreadMap::Delta` 读取尾处理向量访问的坐标步距
  - 一个 warp 覆盖 128 列。每个 lane 访问两个相隔 64 列的双元素向量，核对第 0 和第 31 个 lane 的第二个向量起点。
  - CUDA 目标架构 `sm_90a`
  - 先修 [output_tile_optimal_thread_map_iterations.cu](output_tile_optimal_thread_map_iterations.cu)

- [ ] [OutputTileOptimalThreadMap::kThreads · 读取尾处理输出线程图的参与线程数](output_tile_optimal_thread_map_threads.cu)
  - `OutputTileOptimalThreadMap::kThreads` 读取尾处理输出线程图的参与线程数
  - 固定 32×32 warp tile，分别用 32×32 和 64×64 的 CTA tile，核对输出线程图为每个 warp 分配 32 个线程。
  - CUDA 目标架构 `sm_90a`
  - 先修 [output_tile_optimal_thread_map_delta.cu](output_tile_optimal_thread_map_delta.cu)

- [ ] [PredicatedTileIteratorParams · 由 epilogue 输出线程图计算字节推进量](predicated_tile_iterator_params.cu)
  - `PredicatedTileIteratorParams` 由 epilogue 输出线程图计算字节推进量
  - 用 640 字节 pitch 对照行、组和整 tile 推进量，确认组增量扣除已完成的行访问。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [output_tile_thread_layout.cu](../../gemm/v2/output_tile_thread_layout.cu), [make_output_tile_thread_map_desc.cu](make_output_tile_thread_map_desc.cu), [stride.cpp](../../../cute/layout/stride.cpp)

- [ ] [cutlass::epilogue::threadblock::PredicatedTileIterator · 按 epilogue 线程图只写有效的输出矩阵区域](output_predicated_tile_iterator.cu)
  - `cutlass::epilogue::threadblock::PredicatedTileIterator` 按 epilogue 线程图只写有效的输出矩阵区域
  - 用一个 warp 写入 32×32 输出 tile 的 29×30 区域，核对保留边缘的哨兵值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [output_tile_thread_layout.cu](../../gemm/v2/output_tile_thread_layout.cu)

- [ ] [OutputTileIterator::ThreadMap · 取回尾处理输出迭代器的线程图](output_predicated_tile_iterator_thread_map.cu)
  - `OutputTileIterator::ThreadMap` 取回尾处理输出迭代器的线程图
  - 从输出迭代器读取公开类型 ThreadMap，核对它与构造时传入的线程图类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [output_predicated_tile_iterator.cu](output_predicated_tile_iterator.cu)

- [ ] [OutputTileIterator::kElementsPerAccess · 读取尾处理输出的向量长度](output_predicated_tile_iterator_elements_per_access.cu)
  - `OutputTileIterator::kElementsPerAccess` 读取尾处理输出迭代器每次向量访问覆盖的元素数
  - 向输出迭代器传入每次访问 4 个 FP32 元素的线程图，核对迭代器公开的元素数和对应的 16 字节对齐粒度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [output_predicated_tile_iterator_thread_map.cu](output_predicated_tile_iterator_thread_map.cu)

- [ ] [OutputTileIterator::TensorCoord · 读取输出迭代器接收的矩阵坐标](output_predicated_tile_iterator_tensor_coord.cu)
  - `OutputTileIterator::TensorCoord` 读取输出迭代器接收的矩阵坐标
  - 用静态断言核对构造后的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_coord.cpp](../../layout/matrix_coord.cpp), [output_predicated_tile_iterator.cu](output_predicated_tile_iterator.cu)

- [ ] [OutputTileIterator::Fragment · 读取尾处理线程图决定的输出片段类型](output_iterator_fragment.cu)
  - `OutputTileIterator::Fragment` 读取尾处理线程图决定的输出片段类型
  - 每个线程的输出片段包含列、行、组和簇迭代的全部元素。逐项核对片段容量与线程图一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [output_predicated_tile_iterator.cu](output_predicated_tile_iterator.cu)

- [ ] [SharedLoadIterator · 依输出线程映射读取 epilogue 的共享内存片段](shared_load_iterator.cu)
  - `SharedLoadIterator` 依输出线程映射读取 epilogue 的共享内存片段
  - 将紧凑输出映射所需的共享 tile 写入已知值，逐 lane 比较片段在共享内存中的坐标和值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [output_tile_thread_layout.cu](../../gemm/v2/output_tile_thread_layout.cu)

- [ ] [SharedLoadIterator::Fragment · 尾处理共享内存读取的片段类型](shared_load_iterator_fragment.cu)
  - `SharedLoadIterator::Fragment` 尾处理共享内存读取的片段类型。
  - 以 32×32 tile 的紧凑线程图核对 FP32 片段容量，由列、行、组、簇四级迭代次数与向量宽度共同确定。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_load_iterator.cu](shared_load_iterator.cu), [array.cpp](../../numeric/array.cpp)

- [ ] [EpilogueBase::WarpCount · 读取尾处理的输出 warp 网格与 K 分片数](epilogue_base_warp_count.cu)
  - `EpilogueBase::WarpCount` 读取尾处理的输出 warp 网格与 K 分片数
  - 核对尾处理从输出分块推导 M/N 两轴，并将两个 K 部分累加分片计入总 warp 数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_kernel.cu](../../gemm/v2/default_gemm_kernel.cu)

- [ ] [Epilogue::kElementsPerAccess · 读取默认尾处理的向量宽度](epilogue_elements_per_access.cu)
  - `Epilogue::kElementsPerAccess` 读取默认尾处理的向量宽度
  - 用 SM80 默认 TensorOp 尾处理核对 Epilogue 与 OutputTileIterator 公开的向量宽度均为 4。
  - CUDA 目标架构 `sm_90a`
  - 先修 [epilogue_base_warp_count.cu](epilogue_base_warp_count.cu), [output_predicated_tile_iterator_elements_per_access.cu](output_predicated_tile_iterator_elements_per_access.cu)

- [ ] [EpilogueVisitorSoftmax · 在 epilogue 中同时写出 GEMM 值及行最大值和指数和](epilogue_visitor_softmax.cu)
  - `EpilogueVisitorSoftmax` 在 epilogue 中同时写出 GEMM 值及行最大值和指数和
  - 单个 warp 调用 visitor 的行、步与片段回调，逐项验证 4×32 GEMM 片段，并独立核对每行最大值和指数和。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_kernel.cu](../../gemm/v2/default_gemm_kernel.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../../gemm/gemm_shape.cu), [linear_combination.cu](../../gemm/linear_combination.cu), [tensor_op.cu](../../gemm/tensor_op.cu), [op_multiply_add.cu](../../gemm/op_multiply_add.cu), [scale_type.cu](../../gemm/scale_type.cu), [sm80.cpp](../../gemm/sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp), [ev_visit.cu](../ev_visit.cu)

- [ ] [EpilogueVisitorSoftmax::kElementsPerAccess · 读取 Softmax visitor 的输出向量长度](epilogue_visitor_softmax_elements_per_access.cu)
  - `EpilogueVisitorSoftmax::kElementsPerAccess` 读取 Softmax visitor 的输出向量长度
  - Softmax visitor 从原尾处理输出迭代器读取向量宽度，核对两者均为 4 个 FP32 元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [epilogue_visitor_softmax.cu](epilogue_visitor_softmax.cu), [output_predicated_tile_iterator_elements_per_access.cu](output_predicated_tile_iterator_elements_per_access.cu)

- [ ] [EpilogueWithVisitorFromExistingEpilogue · 把旧式 GEMM 的尾处理改接到 visitor](epilogue_with_visitor_from_existing_epilogue.cu)
  - `EpilogueWithVisitorFromExistingEpilogue` 把旧式 GEMM 的尾处理改接到 visitor
  - 从现有 SM80 epilogue 继承累加器、共享内存迭代器及线程交换方式，并确认生成类型接受 Softmax visitor。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_kernel.cu](../../gemm/v2/default_gemm_kernel.cu), [epilogue_visitor_softmax.cu](epilogue_visitor_softmax.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../../gemm/gemm_shape.cu), [linear_combination.cu](../../gemm/linear_combination.cu), [tensor_op.cu](../../gemm/tensor_op.cu), [op_multiply_add.cu](../../gemm/op_multiply_add.cu), [scale_type.cu](../../gemm/scale_type.cu), [shared_load_iterator.cu](shared_load_iterator.cu), [sm80.cpp](../../gemm/sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [EpilogueWithVisitorCallbacks · 将 SM80 输出的 epilogue 数据交换接到回调树](epilogue_with_visitor_callbacks.cu)
  - `EpilogueWithVisitorCallbacks` 将 SM80 输出的 epilogue 数据交换接到回调树
  - 复用默认 TensorOp epilogue 的 warp 交换并挂接累加器到辅助输出回调，核对两级缓冲的类型与参数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_kernel.cu](../../gemm/v2/default_gemm_kernel.cu), [round_style.cu](../round_style.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../../gemm/gemm_shape.cu), [linear_combination.cu](../../gemm/linear_combination.cu), [tensor_op.cu](../../gemm/tensor_op.cu), [op_multiply_add.cu](../../gemm/op_multiply_add.cu), [output_tile_thread_layout.cu](../../gemm/v2/output_tile_thread_layout.cu), [sm80.cpp](../../gemm/sm80.cpp), [sm80_evt_tree.cu](../../gemm/v2/sm80_evt_tree.cu), [stride_type.cpp](../../../cute/layout/stride_type.cpp), [sm80_visitor_acc_fetch.cu](../../gemm/v2/sm80_visitor_acc_fetch.cu), [sm80_visitor_aux_store.cu](../../gemm/v2/sm80_visitor_aux_store.cu), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [GemvEpilogueWithScalingFactor · 为 FP4 输出配置逐组缩放](gemv_epilogue_with_scaling_factor.cu)
  - `GemvEpilogueWithScalingFactor` 为 FP4 输出配置逐组缩放
  - 16 个输出元素共享一个缩放因子。尾处理固定使用 16 行 × 8 列的线程布局，为每行保留一个 FP32 中间值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [column_major.cpp](../../layout/column_major.cpp), [float_e2m1_t.cpp](../../numeric/float_e2m1_t.cpp), [float_e4m3.cpp](../../../cute/arch/float_e4m3.cpp)

- [ ] [GemvEpilogueWithScalingFactor::Params · 绑定 FP4 输出、缩放和批次步距](gemv_epilogue_scaling_params.cu)
  - `GemvEpilogueWithScalingFactor::Params` 绑定 FP4 输出、缩放和批次步距
  - 对两个批次分别写回 16 个 FP4。两批的输出尺度分别为 4 和 8，量化值都交替为 3 和 6。
  - 库尾处理固定要求 8 × 16 个线程。四个 warp 必须经过同一个线程块屏障，交换 16 行的累加值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemv_epilogue_with_scaling_factor.cu](gemv_epilogue_with_scaling_factor.cu)

- [ ] [GemvEpilogueWithScalingFactor::LayoutOutput · 读取 FP4 输出视图的布局](gemv_epilogue_layoutoutput.cu)
  - `GemvEpilogueWithScalingFactor::LayoutOutput` 读取 FP4 输出视图的布局
  - 输出是 M×1 的列向量。检查该别名保留传入的列主序布局。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemv_epilogue_with_scaling_factor.cu](gemv_epilogue_with_scaling_factor.cu)

- [ ] [GemvEpilogueWithScalingFactor::LayoutSFD · 读取输出缩放视图的布局](gemv_epilogue_layoutsfd.cu)
  - `GemvEpilogueWithScalingFactor::LayoutSFD` 读取输出缩放视图的布局
  - 当前特化要求 D 和输出缩放均为列主序。核对输出缩放布局与模板实参一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemv_epilogue_with_scaling_factor.cu](gemv_epilogue_with_scaling_factor.cu)

- [ ] [GemvEpilogueWithScalingFactor::ElementSFD · 读取输出缩放的存储元素](gemv_epilogue_elementsfd.cu)
  - `GemvEpilogueWithScalingFactor::ElementSFD` 读取输出缩放的存储元素
  - FP4 结果的缩放因子采用 FP8 E4M3。检查尺度类型与配置一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemv_epilogue_with_scaling_factor.cu](gemv_epilogue_with_scaling_factor.cu)

- [ ] [GemvEpilogueWithScalingFactor::ElementCompute · 读取输出缩放的计算精度](gemv_epilogue_elementcompute.cu)
  - `GemvEpilogueWithScalingFactor::ElementCompute` 读取输出缩放的计算精度
  - 输出倍率以及最大值相关计算在 FP32 中进行，检查计算类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemv_epilogue_with_scaling_factor.cu](gemv_epilogue_with_scaling_factor.cu)

- [ ] [GemvEpilogueWithScalingFactor::ElementD · 读取量化结果的元素类型](gemv_epilogue_elementd.cu)
  - `GemvEpilogueWithScalingFactor::ElementD` 读取量化结果的元素类型
  - D 用 FP4 E2M1 写回。核对输出别名保留模板传入的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemv_epilogue_with_scaling_factor.cu](gemv_epilogue_with_scaling_factor.cu)

- [ ] [GemvEpilogueWithScalingFactor::kVectorSize · 读取每个输出尺度覆盖的元素数](gemv_epilogue_vector_size.cu)
  - `GemvEpilogueWithScalingFactor::kVectorSize` 读取每个输出尺度覆盖的元素数
  - 每个尺度对应 16 个 FP4 输出，等于协作计算的行数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemv_epilogue_with_scaling_factor.cu](gemv_epilogue_with_scaling_factor.cu)

- [ ] [SharedLoadIterator::add_pointer_offset · 按元素移动共享内存读取位置](shared_load_iterator_add_pointer_offset.cu)
  - `SharedLoadIterator::add_pointer_offset` 在保持输出线程映射的前提下偏移共享内存读取指针。
  - 同一 warp 从两个连续 tile 读取相同的逻辑坐标，核对第二 tile 每元素相对第一 tile 增加 1024，并验证倒退复位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [shared_load_iterator.cu](shared_load_iterator.cu)

- [ ] [PredicatedTileIterator::add_pointer_offset · 偏移尾处理输出与读取的基址](output_predicated_tile_iterator_add_pointer_offset.cu)
  - `PredicatedTileIterator::add_pointer_offset` 同步移动受谓词保护的读写基址，偏移单位为元素。
  - 把相同边界掩码应用于第二批 32×32 数据，核对所有有效元素读取、写回和边界哨兵，再复位验证首批数据。
  - CUDA 目标架构 `sm_90a`
  - 先修 [output_predicated_tile_iterator.cu](output_predicated_tile_iterator.cu)

- [ ] [InterleavedConvOutputTileThreadMap · 为交错卷积输出分配 lane 坐标](interleaved_conv_output_tile_thread_map.cu)
  - `InterleavedConvOutputTileThreadMap` 以八行、四个向量访问为单位组织 warp 的输出映射。
  - 核对 32×32 中的每个元素恰好被一个 lane 覆盖。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_shape.cpp](../../layout/matrix_shape.cpp)

- [ ] [DefaultInterleavedConvThreadMapTensorOp · 由卷积输出形状选择线程映射](default_interleaved_conv_thread_map_tensor_op.cu)
  - `DefaultInterleavedConvThreadMapTensorOp` 由 CTA 与 warp 形状、交错通道数计算输出线程映射。
  - 核对单 warp 的实际类型具有四次行迭代和一次列迭代。
  - CUDA 目标架构 `sm_90a`
  - 先修 [interleaved_conv_output_tile_thread_map.cu](interleaved_conv_output_tile_thread_map.cu), [gemm_shape.cu](../../gemm/gemm_shape.cu)

- [ ] [InterleavedConvPredicatedTileIterator · 写回交错卷积输出](interleaved_conv_predicated_tile_iterator.cu)
  - `InterleavedConvPredicatedTileIterator` 根据 TensorNCxHWx 输出布局和线程映射读写带边界保护的片段。
  - 单 warp 写入完整 32×32 输出并逐元素读回。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_interleaved_conv_thread_map_tensor_op.cu](default_interleaved_conv_thread_map_tensor_op.cu), [tensor_ncxhwx.cpp](../../conv/tensor_ncxhwx.cpp)

- [ ] [InterleavedConvPredicatedTileIterator::add_pointer_offset · 调整交错卷积输出的基址](interleaved_conv_predicated_tile_iterator_add_pointer_offset.cu)
  - `InterleavedConvPredicatedTileIterator::add_pointer_offset` 以 Element 为单位向前或向后移动底层输出指针。
  - 分别向相邻两个完整输出 tile 写入不同值，核对所有元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [interleaved_conv_predicated_tile_iterator.cu](interleaved_conv_predicated_tile_iterator.cu)
