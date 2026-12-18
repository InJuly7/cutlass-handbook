# CTA 尾处理

将线程算子和数据搬运组合成 CTA 尾处理, 并检查公开类型.

- [ ] [collective::Epilogue · 构造逐线程向量化尾处理](vectorized_epilogue.cu)
  - `collective::Epilogue` 把逐线程融合算子和共享内存搬运配置组合成 CTA 尾处理
  - 用一个 warp 的复制布局实例化尾处理, 检查它可以构造主机参数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](../../gemm/linear_combination.cu), [half_t.cpp](../../numeric/half_t.cpp), [copy_atom.cpp](../../../cute/atom/copy_atom.cpp), [tiled_copy_type.cpp](../../../cute/atom/tiled_copy_type.cpp), [default_copy.cpp](../../../cute/atom/default_copy.cpp), [shape.cpp](../../../cute/layout/shape.cpp), [stride_type.cpp](../../../cute/layout/stride_type.cpp)

- [ ] [collective::CollectiveEpilogue · 从调度策略和布局组成 CTA 尾处理](collective_epilogue.cu)
  - `collective::CollectiveEpilogue` 按调度策略及其类型参数选择 CTA 尾处理特化.
  - 取回 Hopper TMA 构建器生成的模板参数，用 CollectiveEpilogue 重新实例化，核对两个类型一致.
  - CUDA 目标架构 `sm_90a`
  - 先修 [kernel_collective_epilogue.cu](../../gemm/kernel_collective_epilogue.cu), [epi_tma.cu](../../gemm/epi_tma.cu)

- [ ] [Sm90TmaWarpSpecializedAdapter · 把普通尾处理接入 Hopper TMA 内核](sm90_tma_adapter.cu)
  - `Sm90TmaWarpSpecializedAdapter` 继承普通尾处理并补齐 TMA 内核要求的类型和接口，复用原来的共享存储类型。
  - 在编译期核对继承关系、TensorStorage 类型以及无需登记事务字节数的标志。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_epilogue.cu](collective_epilogue.cu)

- [ ] [CollectiveEpilogue::get_load_pipe_increment · 按尾处理子块数推进读入 C流水线](epilogue_get_load_pipe_increment.cu)
  - `CollectiveEpilogue::get_load_pipe_increment` 返回一个 CTA 的 M、N 面分成的尾处理子块数，供读入 C流水线按块推进。
  - 用 64×32 的尾处理子块，对照 128×64 和 64×64 两个 CTA 形状。普通与指针数组尾处理分别得到 4 和 2。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_epilogue.cu](collective_epilogue.cu), [ptr_array_tma_warp_specialized_pingpong.cu](../../gemm/ptr_array_tma_warp_specialized_pingpong.cu)

- [ ] [CollectiveEpilogue::get_store_pipe_increment · 按尾处理子块数推进写回 D流水线](epilogue_get_store_pipe_increment.cu)
  - `CollectiveEpilogue::get_store_pipe_increment` 返回一个 CTA 的 M、N 面分成的尾处理子块数，供写回 D流水线按块推进。
  - 用 64×32 的尾处理子块，对照 128×64 和 64×64 两个 CTA 形状。普通与指针数组尾处理分别得到 4 和 2。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_epilogue.cu](collective_epilogue.cu), [ptr_array_tma_warp_specialized_pingpong.cu](../../gemm/ptr_array_tma_warp_specialized_pingpong.cu)

- [ ] [Sm90TmaWarpSpecializedAdapter::get_load_pipe_increment · 读取 Hopper 适配器的读入步进](adapter_get_load_pipe_increment.cu)
  - `Sm90TmaWarpSpecializedAdapter::get_load_pipe_increment` 适配器的占位流水线接口对任意 CTA 形状返回固定步进 1。
  - 在编译期核对两个不同 CTA 形状的返回值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm90_tma_adapter.cu](sm90_tma_adapter.cu), [shape.cpp](../../../cute/layout/shape.cpp)

- [ ] [Sm90TmaWarpSpecializedAdapter::get_store_pipe_increment · 读取 Hopper 适配器的写回步进](adapter_get_store_pipe_increment.cu)
  - `Sm90TmaWarpSpecializedAdapter::get_store_pipe_increment` 适配器的占位流水线接口对任意 CTA 形状返回固定步进 1。
  - 在编译期核对两个不同 CTA 形状的返回值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm90_tma_adapter.cu](sm90_tma_adapter.cu), [shape.cpp](../../../cute/layout/shape.cpp)

- [ ] [CollectiveEpilogue::load_tail · 等待 C 侧流水线槽释放](epilogue_load_tail.cu)
  - `CollectiveEpilogue::load_tail` 结束 C 侧加载前，由选出的 lane 等待读流水线的槽归还，返回原生产者状态。
  - 一个 warp 归还已使用的槽，调用收尾接口后核对生产者位置和相位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [epilogue_get_load_pipe_increment.cu](epilogue_get_load_pipe_increment.cu), [pipeline_transaction_async.cu](../../pipeline/pipeline_transaction_async.cu), [producer_tail.cu](../../pipeline/producer_tail.cu)

- [ ] [CollectiveEpilogue::store_tail · 等待最后一批 TMA 写回](epilogue_store_tail.cu)
  - `CollectiveEpilogue::store_tail` 等待尾处理流水线中尚未完成的 TMA 写回，并返回读写流水线状态。
  - 用一个 warp 写回四个整数。关闭 C/D 共享槽复用，核对收尾返回的槽编号和写回结果。
  - CUDA 目标架构 `sm_90a`
  - 先修 [epilogue_load_tail.cu](epilogue_load_tail.cu), [pipeline_tma_store.cu](../../pipeline/pipeline_tma_store.cu)

- [ ] [Sm90TmaWarpSpecializedAdapter::load_tail · 保留占位读流水线状态](adapter_load_tail.cu)
  - `Sm90TmaWarpSpecializedAdapter::load_tail` 适配器通过无共享槽的读流水线接口接入内核，收尾时按值返回传入状态。
  - 核对一个 warp 的每个 lane 收尾前后的状态计数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [sm90_tma_adapter.cu](sm90_tma_adapter.cu), [pipeline_transaction_async.cu](../../pipeline/pipeline_transaction_async.cu)

- [ ] [Sm90TmaWarpSpecializedAdapter::store_tail · 保留占位读写流水线状态](adapter_store_tail.cu)
  - `Sm90TmaWarpSpecializedAdapter::store_tail` 无共享槽适配器的写回收尾接口直接传回读写状态。
  - 推进两个状态再收尾，核对返回元组的读写计数。
  - CUDA 目标架构 `sm_90a`
  - 先修 [adapter_load_tail.cu](adapter_load_tail.cu), [pipeline_tma_store.cu](../../pipeline/pipeline_tma_store.cu)

- [ ] [epilogue::collective::make_dependency_tracking · 为依赖消费者启用正零尾处理](epilogue_make_dependency_tracking.cu)
  - `epilogue::collective::make_dependency_tracking` 当下游按数据有效位同步时，将融合尾处理改为带正零规整的舍入方式。
  - 编译期核对关闭时保留原类型，开启时与显式配置 PZO 的尾处理类型相同。
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_epilogue.cu](collective_epilogue.cu), [round_to_nearest_pzo.cu](../round_to_nearest_pzo.cu), [fusion_linear_combination.cu](../fusion_linear_combination.cu), [epilogue_tile.cu](../../gemm/epilogue_tile.cu)

- [ ] [CollectiveEpilogue::StrideC · 读取尾处理 C 的步长类型](collective_epilogue_stride_c.cu)
  - `CollectiveEpilogue::StrideC` 公开尾处理访问 C 时所用的坐标步长类型.
  - 配置 C 为行主序、D 为列主序，核对尾处理公开的 C 步长保留自身布局.
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_epilogue.cu](collective_epilogue.cu), [tag_stride_c.cpp](../../layout/tag_stride_c.cpp)

- [ ] [CollectiveEpilogue::StrideD · 读取尾处理 D 的步长类型](collective_epilogue_stride_d.cu)
  - `CollectiveEpilogue::StrideD` 公开尾处理访问 D 时所用的坐标步长类型.
  - 配置 C 为行主序、D 为列主序，核对尾处理公开的 D 步长保留自身布局.
  - CUDA 目标架构 `sm_90a`
  - 先修 [collective_epilogue.cu](collective_epilogue.cu), [tag_stride_c.cpp](../../layout/tag_stride_c.cpp)

- [ ] [Epilogue::ElementOutput · 取得向量化尾处理的输出类型](vectorized_epilogue_element_output.cu)
  - `Epilogue::ElementOutput` 公开逐线程算子的输出类型
  - 用 half 输出、float 累加和 double 计算的线程算子, 验证向量化尾处理转发正确的类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [vectorized_epilogue.cu](vectorized_epilogue.cu)

- [ ] [Epilogue::ElementCompute · 取得向量化尾处理的计算类型](vectorized_epilogue_element_compute.cu)
  - `Epilogue::ElementCompute` 公开逐线程算子的计算类型
  - 用 half 输出、float 累加和 double 计算的线程算子, 验证向量化尾处理转发正确的类型.
  - CUDA 目标架构 `sm_90a`
  - 先修 [vectorized_epilogue.cu](vectorized_epilogue.cu)
