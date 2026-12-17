# 经典 epilogue 的线程和指针参数

从输出线程映射生成迭代器的多级读写步距。

- [ ] [make_OutputTileThreadMapDesc · 把 epilogue 的线程映射实例化为可传递的描述](make_output_tile_thread_map_desc.cu)
  - `make_OutputTileThreadMapDesc` 把 epilogue 的线程映射实例化为可传递的描述
  - 从 CTA 输出线程图取得总线程数、每次访问的元素数和行方向步距。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [output_tile_thread_layout.cu](../../gemm/v2/output_tile_thread_layout.cu)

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

- [ ] [EpilogueVisitorSoftmax · 在 epilogue 中同时写出 GEMM 值及行最大值和指数和](epilogue_visitor_softmax.cu)
  - `EpilogueVisitorSoftmax` 在 epilogue 中同时写出 GEMM 值及行最大值和指数和
  - 单个 warp 调用 visitor 的行、步与片段回调，逐项验证 4×32 GEMM 片段，并独立核对每行最大值和指数和。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_gemm_kernel.cu](../../gemm/v2/default_gemm_kernel.cu), [identity_swizzle.cu](../../conv/identity_swizzle.cu), [gemm_shape.cu](../../gemm/gemm_shape.cu), [linear_combination.cu](../../gemm/linear_combination.cu), [tensor_op.cu](../../gemm/tensor_op.cu), [op_multiply_add.cu](../../gemm/op_multiply_add.cu), [scale_type.cu](../../gemm/scale_type.cu), [sm80.cpp](../../gemm/sm80.cpp), [half_t.cpp](../../numeric/half_t.cpp), [ev_visit.cu](../ev_visit.cu)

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
