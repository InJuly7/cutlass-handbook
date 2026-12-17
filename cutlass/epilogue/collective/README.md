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
