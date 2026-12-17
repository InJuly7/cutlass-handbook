# 经典 GEMM 的 warp 迭代器

用经典 SIMT 和 TensorOp 访问乘数、累加器与片段。

- [ ] [MmaTensorOpMultiplicandTileIterator · 从乘数角色和指令 tile 确定 warp 的输入迭代器](mma_tensor_op_multiplicand_tile_iterator.cu)
  - `MmaTensorOpMultiplicandTileIterator` 从乘数角色和指令 tile 确定 warp 的输入迭代器
  - 显式构造 A 的迭代器类型并与 FP16 warp MMA 的 IteratorA 对照，同时核对参与线程数和片段长度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_tensor_op.cu](../v2/default_mma_tensor_op.cu), [gemm_shape.cu](../gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [operand.cpp](../operand.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [MmaTensorOpMultiplicandTileIterator::add_tile_offset · 移动 warp 的乘数 tile](mma_tensor_op_multiplicand_tile_iterator_add_tile_offset.cu)
  - `MmaTensorOpMultiplicandTileIterator::add_tile_offset` 移动 warp 的乘数 tile
  - 一个 warp 从 2×2 个 16×16 tile 中读取带不同标记的片段，验证列移动、行移动和逆向复位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_multiplicand_tile_iterator.cu](mma_tensor_op_multiplicand_tile_iterator.cu), [row_major.cpp](../../layout/row_major.cpp)

- [ ] [MmaTensorOpMultiplicandTileAccessIterator · 按 warp 线程分工装入 A 的访问片段](mma_tensor_op_multiplicand_tile_access_iterator.cu)
  - `MmaTensorOpMultiplicandTileAccessIterator` 按 warp 线程分工装入 A 的访问片段
  - 一个 warp 加载行主序 16×16 FP16 tile，对照每个 lane 的 8 个元素坐标。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_shape.cpp](../../layout/matrix_shape.cpp), [operand.cpp](../operand.cpp), [half_t.cpp](../../numeric/half_t.cpp), [row_major.cpp](../../layout/row_major.cpp)

- [ ] [MmaTensorOpMultiplicandTileAccessIterator::add_tile_offset · 移动 warp 的乘数 tile](mma_tensor_op_multiplicand_tile_access_iterator_add_tile_offset.cu)
  - `MmaTensorOpMultiplicandTileAccessIterator::add_tile_offset` 移动 warp 的乘数 tile
  - 一个 warp 从 2×2 个 16×16 tile 中读取带不同标记的片段，验证列移动、行移动和逆向复位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_multiplicand_tile_access_iterator.cu](mma_tensor_op_multiplicand_tile_access_iterator.cu), [row_major.cpp](../../layout/row_major.cpp)

- [ ] [MmaTensorOpAccumulatorTileIterator · 按 warp 累加器的 lane 归属写回矩阵](mma_tensor_op_accumulator_tile_iterator.cu)
  - `MmaTensorOpAccumulatorTileIterator` 按 warp 累加器的 lane 归属写回矩阵
  - 用 16×8 指令 tile 验证每 lane 负责上下两个各含两个元素的区块，对输出逐元素核对。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp)

- [ ] [MmaSimtPolicy · 给 warp 内的 SIMT 运算配置 lane 网格](mma_simt_policy.cpp)
  - `MmaSimtPolicy` 给 warp 内的 SIMT 运算配置 lane 网格
  - 把 32 个 lane 安排成 4×8 并采用两行交错，核对代表坐标的 lane 编号。
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp)

- [ ] [MmaSimt · 用 SIMT 的线程级矩阵乘组成 warp 运算](mma_simt.cu)
  - `MmaSimt` 用 SIMT 的线程级矩阵乘组成 warp 运算
  - 一个 warp 对每个 lane 检查四乘四的局部乘加结果，逐元素核对独立的乘积加初值。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [mma_simt_policy.cpp](mma_simt_policy.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp)

- [ ] [MmaTensorOpMultiplicandTileIteratorCanonical · 从标准行主序矩阵装入 TensorOp 的 A 片段](mma_tensor_op_multiplicand_tile_iterator_canonical.cu)
  - `MmaTensorOpMultiplicandTileIteratorCanonical` 从标准行主序矩阵装入 TensorOp 的 A 片段
  - 一个 warp 从 16×16 的 A tile 装入 FP16 片段，按 lane 与行八元组的关系逐项核对。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_shape.cpp](../../layout/matrix_shape.cpp), [operand.cpp](../operand.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [MmaTensorOpMultiplicandTileIteratorCanonical::add_tile_offset · 移动 warp 的乘数 tile](mma_tensor_op_multiplicand_tile_iterator_canonical_add_tile_offset.cu)
  - `MmaTensorOpMultiplicandTileIteratorCanonical::add_tile_offset` 移动 warp 的乘数 tile
  - 一个 warp 从 2×2 个 16×16 tile 中读取带不同标记的片段，验证列移动、行移动和逆向复位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_multiplicand_tile_iterator_canonical.cu](mma_tensor_op_multiplicand_tile_iterator_canonical.cu), [row_major.cpp](../../layout/row_major.cpp)

- [ ] [MmaSimtTileIterator · 按 SIMT lane 布局读取每个线程的矩阵块](mma_simt_tile_iterator.cu)
  - `MmaSimtTileIterator` 按 SIMT lane 布局读取每个线程的矩阵块
  - 在 16×32 输入上逐项核对每 lane 的 4×4 累加块，列轴 lane 按两行交错。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [mma_simt_policy.cpp](mma_simt_policy.cpp), [operand.cpp](../operand.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp)

- [ ] [MmaTensorOpFragmentIterator · 将第一个 GEMM 的累加片段分段变换为后续计算输入](mma_tensor_op_fragment_iterator.cu)
  - `MmaTensorOpFragmentIterator` 将第一个 GEMM 的累加片段分段变换为后续计算输入
  - 把 16×16 warp 累加器分成两个 16×8 片段，核对每段的值乘 alpha 后按顺序读出。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp)
