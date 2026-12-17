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
