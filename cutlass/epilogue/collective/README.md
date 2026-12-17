# CTA 尾处理

将线程算子和数据搬运组合成 CTA 尾处理, 并检查公开类型.

- [ ] [collective::Epilogue · 构造逐线程向量化尾处理](vectorized_epilogue.cu)
  - `collective::Epilogue` 把逐线程融合算子和共享内存搬运配置组合成 CTA 尾处理
  - 用一个 warp 的复制布局实例化尾处理, 检查它可以构造主机参数.
  - CUDA 目标架构 `sm_90a`
  - 先修 [linear_combination.cu](../../gemm/linear_combination.cu), [half_t.cpp](../../numeric/half_t.cpp), [copy_atom.cpp](../../../cute/atom/copy_atom.cpp), [tiled_copy_type.cpp](../../../cute/atom/tiled_copy_type.cpp), [default_copy.cpp](../../../cute/atom/default_copy.cpp), [shape.cpp](../../../cute/layout/shape.cpp), [stride_type.cpp](../../../cute/layout/stride_type.cpp)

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
