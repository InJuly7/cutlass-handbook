# 经典 epilogue 的 warp 片段与存储

把寄存器中的累加片段映射回标准矩阵。

- [ ] [FragmentIteratorSimt · 按 epilogue 访问顺序从 SIMT 累加器读出切片](fragment_iterator_simt.cu)
  - `FragmentIteratorSimt` 按 epilogue 访问顺序从 SIMT 累加器读出切片
  - 以唯一值初始化一个 lane 的完整累加器，逐次比较切片，并核对所有元素都被覆盖。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [mma_simt.cu](../../gemm/warp/mma_simt.cu), [mma_simt_policy.cpp](../../gemm/warp/mma_simt_policy.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp)

- [ ] [FragmentIteratorSimt::Fragment · 取得一次 SIMT 尾处理读取的片段类型](fragment_iterator_simt_fragment.cu)
  - `FragmentIteratorSimt::Fragment` 取得一次 SIMT 尾处理读取的片段类型。
  - 在 16×32 的 SIMT warp tile 中，单次读取返回 4 个 FP32 元素，每 lane 的完整累加器有 16 个元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fragment_iterator_simt.cu](fragment_iterator_simt.cu), [array.cpp](../../numeric/array.cpp)

- [ ] [FragmentIteratorTensorOp · 把 TensorOp 累加器切成逐次写回的行片段](fragment_iterator_tensor_op.cu)
  - `FragmentIteratorTensorOp` 把 TensorOp 累加器切成逐次写回的行片段
  - 用一条 16×8×16 指令的四个累加元素检查两次读取分别取前两个和后两个值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [gemm_shape.cu](../../gemm/gemm_shape.cu)

- [ ] [FragmentIteratorTensorOp::Fragment · 取得一次 TensorOp 尾处理读取的片段类型](fragment_iterator_tensor_op_fragment.cu)
  - `FragmentIteratorTensorOp::Fragment` 取得一次 TensorOp 尾处理读取的片段类型。
  - 采用 8×8×4 FP64 指令时，32×32 warp tile 的单次读取返回 8 个 double，每 lane 的完整累加器有 32 个 double。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fragment_iterator_tensor_op.cu](fragment_iterator_tensor_op.cu), [default_mma_tensor_op.cu](../../gemm/v2/default_mma_tensor_op.cu)

- [ ] [FragmentIteratorVoltaTensorOp · 构造 Volta 尾处理的累加片段迭代器](fragment_iterator_volta_tensor_op.cu)
  - `FragmentIteratorVoltaTensorOp` 构造 Volta 尾处理的累加片段迭代器。
  - 以一个 32×32×4 的交错 tile 构造行主序 FP32 迭代器，确认迭代器接收完整累加器并分两次读取。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fragment_iterator_tensor_op.cu](fragment_iterator_tensor_op.cu)

- [ ] [FragmentIteratorVoltaTensorOp::Fragment · 取得 Volta 尾处理一次读取的类型](fragment_iterator_volta_tensor_op_fragment.cu)
  - `FragmentIteratorVoltaTensorOp::Fragment` 取得 Volta 尾处理一次读取的类型。
  - 32×32 的 FP32 累加 tile 每 lane 保存 32 个元素，尾处理一次读取的片段有 16 个元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [fragment_iterator_volta_tensor_op.cu](fragment_iterator_volta_tensor_op.cu), [array.cpp](../../numeric/array.cpp)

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

- [ ] [FragmentIteratorComplexTensorOp · 把独立累加的实部和虚部重新组成复数片段](fragment_iterator_complex_tensor_op.cu)
  - `FragmentIteratorComplexTensorOp` 把独立累加的实部和虚部重新组成复数片段
  - 在两次读取中分别核对两个输出的实部和虚部，覆盖全部四个复数累加值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [array.cpp](../../numeric/array.cpp), [gemm_shape.cu](../../gemm/gemm_shape.cu)

- [ ] [TileIteratorTensorOp · 按 TensorOp 的线程分工读写带填充的共享内存 tile](tile_iterator_tensor_op.cu)
  - `TileIteratorTensorOp` 按 TensorOp 的线程分工读写带填充的共享内存 tile
  - 用一个 warp 写入间距为 16 的 8×8 逻辑 tile，再由不同 lane 读回。核对物理填充和读取值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu)

- [ ] [TileIteratorTensorOp::add_tile_offset · 按行列 tile 移动累加片段](tile_iterator_tensor_op_add_tile_offset.cu)
  - `TileIteratorTensorOp::add_tile_offset` 按行列 tile 移动累加片段
  - 一个 warp 在行距为 24 的共享内存中移动到第 8 行第 8 列，写入 8×8 tile，再倒退一步读回原点。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tile_iterator_tensor_op.cu](tile_iterator_tensor_op.cu), [row_major.cpp](../../layout/row_major.cpp)

- [ ] [TileIteratorSimt · 将 warp 累加片段写入共享内存](tile_iterator_simt.cu)
  - `TileIteratorSimt` 按 warp 线程映射把本次迭代的累加片段写入共享 tile。
  - 用一个 warp 将 4×32 的共享 tile 全部写入并逐元素检查。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt.cu](../../gemm/warp/mma_simt.cu), [mma_simt_policy.cpp](../../gemm/warp/mma_simt_policy.cpp)

- [ ] [TileIteratorVoltaTensorOp · 将 warp 累加片段写入共享内存](tile_iterator_volta_tensor_op.cu)
  - `TileIteratorVoltaTensorOp` 按 warp 线程映射把本次迭代的累加片段写入共享 tile。
  - 用一个 warp 将 16×32 的共享 tile 全部写入并逐元素检查。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../../gemm/gemm_shape.cu), [row_major.cpp](../../layout/row_major.cpp)

- [ ] [TileIteratorSimt::add_pointer_offset · 按元素调整 warp 共享内存写回基址](tile_iterator_simt_add_pointer_offset.cu)
  - `TileIteratorSimt::add_pointer_offset` 移动底层共享内存访问指针，保持 lane 布局。
  - 用两个 4×32 的连续共享 tile 核对正向偏移及负向复位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tile_iterator_simt.cu](tile_iterator_simt.cu)

- [ ] [TileIteratorVoltaTensorOp::add_pointer_offset · 按元素调整 warp 共享内存写回基址](tile_iterator_volta_add_pointer_offset.cu)
  - `TileIteratorVoltaTensorOp::add_pointer_offset` 移动底层共享内存访问指针，保持 lane 布局。
  - 用两个 16×32 的连续共享 tile 核对正向偏移及负向复位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tile_iterator_volta_tensor_op.cu](tile_iterator_volta_tensor_op.cu)

- [ ] [TileIteratorTensorOp::add_pointer_offset · 按元素调整 warp 共享内存写回基址](tile_iterator_tensor_op_add_pointer_offset.cu)
  - `TileIteratorTensorOp::add_pointer_offset` 移动底层共享内存访问指针，保持 lane 布局。
  - 用两个 8×8 的连续共享 tile 核对正向偏移及负向复位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tile_iterator_tensor_op.cu](tile_iterator_tensor_op.cu)
