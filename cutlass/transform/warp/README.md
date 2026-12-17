# Warp 向量片段

从线程块级向量中读取 warp 使用的片段。

- [ ] [VectorFragmentIterator · 从线程块向量片段中切出连续的 warp 输入切片](vector_fragment_iterator.cu)
  - `VectorFragmentIterator` 从线程块向量片段中切出连续的 warp 输入切片
  - 核对 16 个值依次以 4 个元素一组读出，并验证最后一组后回到首组。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [pitch_linear_layout.cpp](../../layout/pitch_linear_layout.cpp), [pitch_linear_shape.cpp](../../layout/pitch_linear_shape.cpp)

- [ ] [VectorFragmentIterator::Fragment · warp 尺度向量的一次读取片段](vector_fragment_iterator_fragment.cu)
  - `VectorFragmentIterator::Fragment` warp 尺度向量的一次读取片段。
  - 核对 FP32 尺度向量的单次片段有四个元素，完整输入有十六个。
  - CUDA 目标架构 `sm_90a`
  - 先修 [vector_fragment_iterator.cu](vector_fragment_iterator.cu), [array.cpp](../../numeric/array.cpp)
