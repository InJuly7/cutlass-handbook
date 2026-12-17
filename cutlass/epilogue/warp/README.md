# 经典 epilogue 的 warp 片段与存储

把寄存器中的累加片段映射回标准矩阵。

- [ ] [FragmentIteratorSimt · 按 epilogue 访问顺序从 SIMT 累加器读出切片](fragment_iterator_simt.cu)
  - `FragmentIteratorSimt` 按 epilogue 访问顺序从 SIMT 累加器读出切片
  - 以唯一值初始化一个 lane 的完整累加器，逐次比较切片，并核对所有元素都被覆盖。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [mma_simt.cu](../../gemm/warp/mma_simt.cu), [mma_simt_policy.cpp](../../gemm/warp/mma_simt_policy.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp)

- [ ] [FragmentIteratorTensorOp · 把 TensorOp 累加器切成逐次写回的行片段](fragment_iterator_tensor_op.cu)
  - `FragmentIteratorTensorOp` 把 TensorOp 累加器切成逐次写回的行片段
  - 用一条 16×8×16 指令的四个累加元素检查两次读取分别取前两个和后两个值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [gemm_shape.cu](../../gemm/gemm_shape.cu)

- [ ] [TileIteratorTensorOpCanonical · 用 warp 将 TensorOp 的行片段写回普通行主序矩阵](tile_iterator_tensor_op_canonical.cu)
  - `TileIteratorTensorOpCanonical` 用 warp 将 TensorOp 的行片段写回普通行主序矩阵
  - 逐 lane 写出两组各两个元素。比较前八行和后八行的精确归属及值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu)

- [ ] [TileIteratorSimtCanonical · 把 SIMT 累加片段逐组写回标准矩阵](tile_iterator_simt_canonical.cu)
  - `TileIteratorSimtCanonical` 把 SIMT 累加片段逐组写回标准矩阵
  - 一个 warp 从四个相邻行位置依次写入片段，对 16×32 行主序输出逐元素核对。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [mma_simt.cu](../../gemm/warp/mma_simt.cu), [mma_simt_policy.cpp](../../gemm/warp/mma_simt_policy.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp)
