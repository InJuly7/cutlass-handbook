# 经典 GEMM 的 warp 迭代器

用经典 SIMT 和 TensorOp 访问乘数、累加器与片段。

- [ ] [MmaTensorOpMultiplicandTileIterator · 从乘数角色和指令 tile 确定 warp 的输入迭代器](mma_tensor_op_multiplicand_tile_iterator.cu)
  - `MmaTensorOpMultiplicandTileIterator` 从乘数角色和指令 tile 确定 warp 的输入迭代器
  - 显式构造 A 的迭代器类型并与 FP16 warp MMA 的 IteratorA 对照，同时核对参与线程数和片段长度。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_tensor_op.cu](../v2/default_mma_tensor_op.cu), [gemm_shape.cu](../gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [operand.cpp](../operand.cpp), [half_t.cpp](../../numeric/half_t.cpp)

- [ ] [MmaTensorOpMultiplicandTileIterator::Fragment · 取得 TensorOp 输入迭代器的片段类型](mma_tensor_op_multiplicand_tile_iterator_fragment.cu)
  - `MmaTensorOpMultiplicandTileIterator::Fragment` 取得 TensorOp 输入迭代器的片段类型。
  - 对同一 FP16 warp MMA 核对 A、B 迭代器的片段类型，每 lane 的两个片段均有 16 个半精度元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_multiplicand_tile_iterator.cu](mma_tensor_op_multiplicand_tile_iterator.cu), [array.cpp](../../numeric/array.cpp)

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

- [ ] [MmaTensorOpAccumulatorTileIterator::Fragment · 取得 TensorOp 累加迭代器的片段类型](mma_tensor_op_accumulator_tile_iterator_fragment.cu)
  - `MmaTensorOpAccumulatorTileIterator::Fragment` 取得 TensorOp 累加迭代器的片段类型。
  - 核对 16×8 与 16×16 累加 tile 的片段容量。N 轴加宽一倍时，每 lane 从 4 个 FP32 累加元素增加到 8 个。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_accumulator_tile_iterator.cu](mma_tensor_op_accumulator_tile_iterator.cu), [array.cpp](../../numeric/array.cpp)

- [ ] [MmaTensorOpAccumulatorTileIterator::TensorCoord · 读取 Tensor Core 累加片段的矩阵坐标](mma_tensor_op_accumulator_tensor_coord.cu)
  - `MmaTensorOpAccumulatorTileIterator::TensorCoord` 读取 Tensor Core 累加片段的矩阵坐标
  - 用静态断言核对构造后的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_coord.cpp](../../layout/matrix_coord.cpp), [mma_tensor_op_accumulator_tile_iterator.cu](mma_tensor_op_accumulator_tile_iterator.cu)

- [ ] [MmaVoltaTensorOpAccumulatorTileIterator · 构造 Volta 累加片段迭代器](mma_volta_accumulator_tile_iterator.cu)
  - `MmaVoltaTensorOpAccumulatorTileIterator` 构造 Volta 累加片段迭代器
  - 用静态断言核对构造后的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_shape.cpp](../../layout/matrix_shape.cpp), [row_major.cpp](../../layout/row_major.cpp)

- [ ] [MmaVoltaTensorOpAccumulatorTileIterator::Fragment · 取得 Volta warp 累加器的片段类型](mma_volta_accumulator_tile_iterator_fragment.cu)
  - `MmaVoltaTensorOpAccumulatorTileIterator::Fragment` 取得 Volta warp 累加器的片段类型。
  - 32×32 的 FP32 累加 tile 分给 32 个线程，每线程的完整片段是 32 个 FP32 元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_volta_accumulator_tile_iterator.cu](mma_volta_accumulator_tile_iterator.cu), [gemm_shape.cu](../gemm_shape.cu), [array.cpp](../../numeric/array.cpp)

- [ ] [MmaVoltaTensorOpAccumulatorTileIterator::TensorCoord · 读取 Volta 累加片段的矩阵坐标](mma_volta_accumulator_tensor_coord.cu)
  - `MmaVoltaTensorOpAccumulatorTileIterator::TensorCoord` 读取 Volta 累加片段的矩阵坐标
  - 用静态断言核对构造后的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_coord.cpp](../../layout/matrix_coord.cpp), [mma_volta_accumulator_tile_iterator.cu](mma_volta_accumulator_tile_iterator.cu)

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

- [ ] [MmaVoltaTensorOpMultiplicandTileIterator · 从 Volta 布局装入 warp 乘数片段](mma_volta_tensor_op_multiplicand_tile_iterator.cu)
  - `MmaVoltaTensorOpMultiplicandTileIterator` 从 Volta 布局装入 warp 乘数片段
  - 将 32×32 的 A tile 按 Volta 地址写入共享内存，对每个 lane 验证读取的列标记。
  - CUDA 目标架构 `sm_90a`
  - 先修 [row_major_volta_tensor_op_multiplicand_crosswise.cpp](../../layout/row_major_volta_tensor_op_multiplicand_crosswise.cpp), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [half_t.cpp](../../numeric/half_t.cpp), [operand.cpp](../operand.cpp)

- [ ] [MmaVoltaTensorOpMultiplicandTileIterator::add_tile_offset · 移动 Volta 乘数的交错 tile](mma_volta_tensor_op_multiplicand_tile_iterator_add_tile_offset.cu)
  - `MmaVoltaTensorOpMultiplicandTileIterator::add_tile_offset` 移动 Volta 乘数的交错 tile
  - 一个 warp 在 2×2 个 32×32 tile 间向右移动一个指令列组，再向下移动 32 行，再使用负偏移返回原点。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_volta_tensor_op_multiplicand_tile_iterator.cu](mma_volta_tensor_op_multiplicand_tile_iterator.cu)

- [ ] [MmaSimtTileIterator · 按 SIMT lane 布局读取每个线程的矩阵块](mma_simt_tile_iterator.cu)
  - `MmaSimtTileIterator` 按 SIMT lane 布局读取每个线程的矩阵块
  - 在 16×32 输入上逐项核对每 lane 的 4×4 累加块，列轴 lane 按两行交错。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp), [mma_simt_policy.cpp](mma_simt_policy.cpp), [operand.cpp](../operand.cpp), [rowmajorinterleaved.cpp](../../layout/rowmajorinterleaved.cpp)

- [ ] [MmaSimtTileIterator::Fragment · 取得 SIMT warp 的累加片段类型](mma_simt_tile_iterator_fragment.cu)
  - `MmaSimtTileIterator::Fragment` 取得 SIMT warp 的累加片段类型。
  - 在同一 4×8 lane 布局下比较两种 warp tile。16×32 和 32×32 的 tile 每 lane 分别保存 16 和 32 个 FP32 累加元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt_tile_iterator.cu](mma_simt_tile_iterator.cu), [array.cpp](../../numeric/array.cpp)

- [ ] [MmaSimtTileIterator::Iterations · 读出一个 lane 的累加块访问网格](mma_simt_tile_iterator_iterations.cu)
  - `MmaSimtTileIterator::Iterations` 读出一个 lane 的累加块访问网格
  - 将 32×64 的矩阵块分到 4×8 个 lane，每个 lane 对应 8×8 的子块。以 4×4 为一次访问的子块，得到两个行位置与两个列位置。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt_tile_iterator.cu](mma_simt_tile_iterator.cu)

- [ ] [MmaSimtTileIterator::Delta · 读取 SIMT 累加块之间的坐标步距](mma_simt_tile_iterator_delta.cu)
  - `MmaSimtTileIterator::Delta` 读取 SIMT 累加块之间的坐标步距
  - 4×8 个 lane 各处理 4×4 子块。核对同一 lane 的下一组子块分别跨 16 行或 32 列。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt_tile_iterator_iterations.cu](mma_simt_tile_iterator_iterations.cu)

- [ ] [TensorOpPolicy::kElementsPerAccess · 读取 warp 尾处理的片段宽度](tensor_op_policy_elements_per_access.cu)
  - `TensorOpPolicy::kElementsPerAccess` 读取 TensorOp warp 尾处理策略规定的片段访问元素数
  - 对相同的 32×32 warp tile 和 16×8 MMA 指令 tile，核对行主序策略每次取两个累加元素，列主序策略每次取一个。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [row_major.cpp](../../layout/row_major.cpp), [column_major.cpp](../../layout/column_major.cpp)

- [ ] [MmaSimtTileIterator::TensorCoord · 读取 SIMT 累加片段的矩阵坐标](mma_simt_tile_iterator_tensor_coord.cu)
  - `MmaSimtTileIterator::TensorCoord` 读取 SIMT 累加片段的矩阵坐标
  - 用静态断言核对构造后的类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [matrix_coord.cpp](../../layout/matrix_coord.cpp), [mma_simt_tile_iterator.cu](mma_simt_tile_iterator.cu)

- [ ] [MmaSimtTileIterator::add_tile_offset · 以逻辑 tile 坐标移动 SIMT 乘数](mma_simt_tile_iterator_add_tile_offset.cu)
  - `MmaSimtTileIterator::add_tile_offset` 以逻辑 tile 坐标移动 SIMT 乘数
  - 一个 warp 按行列 tile 移动 B 乘数，比较移动后由各 lane 取得的片段并验证复位。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt_tile_iterator.cu](mma_simt_tile_iterator.cu), [row_major.cpp](../../layout/row_major.cpp)

- [ ] [MmaTensorOpFragmentIterator · 将第一个 GEMM 的累加片段分段变换为后续计算输入](mma_tensor_op_fragment_iterator.cu)
  - `MmaTensorOpFragmentIterator` 将第一个 GEMM 的累加片段分段变换为后续计算输入
  - 把 16×16 warp 累加器分成两个 16×8 片段，核对每段的值乘 alpha 后按顺序读出。
  - CUDA 目标架构 `sm_90a`
  - 先修 [gemm_shape.cu](../gemm_shape.cu), [linear_combination.cu](../linear_combination.cu), [matrix_shape.cpp](../../layout/matrix_shape.cpp)

- [ ] [MmaTensorOpFragmentIterator::Fragment · 双 GEMM 累加切片的输出片段](mma_tensor_op_fragment_iterator_fragment.cu)
  - `MmaTensorOpFragmentIterator::Fragment` 双 GEMM 累加切片的输出片段。
  - 用 16×8 切片核对每线程取得四个元素，原 16×16 累加 tile 每线程保存八个元素。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_fragment_iterator.cu](mma_tensor_op_fragment_iterator.cu), [array.cpp](../../numeric/array.cpp)

- [ ] [MmaTensorOp::Policy · 取得 TensorOp warp 指令策略](mma_tensor_op_policy.cu)
  - `MmaTensorOp::Policy` 取得 TensorOp warp 指令策略
  - 对 FP64 8×8×4 指令，核对 warp 公开策略的 Operator 与底层指令类型一致，并用 OpDelta 检查相邻指令间距。
  - CUDA 目标架构 `sm_90a`
  - 先修 [default_mma_tensor_op.cu](../v2/default_mma_tensor_op.cu)

- [ ] [MmaSimt::Policy · 读取实际分派给每个 lane 的策略](mma_simt_policy_member.cu)
  - `MmaSimt::Policy` 读取实际分派给每个 lane 的策略
  - 校验 SIMT warp 保留传入的 4×8 线程排列，每个 lane 的乘加 tile 为 4×4×1。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt.cu](mma_simt.cu)

- [ ] [MmaTensorOp::IteratorB · 读取 TensorOp warp 的 B 输入迭代器](mma_tensor_op_iterator_b.cu)
  - `MmaTensorOp::IteratorB` 读取 TensorOp warp 的 B 输入迭代器
  - FP64 的 4×32 B tile 均分给 32 个 lane，迭代器片段与 warp MMA 的 B 片段相同，并核对元素类型。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_policy.cu](mma_tensor_op_policy.cu), [mma_tensor_op_multiplicand_tile_iterator_fragment.cu](mma_tensor_op_multiplicand_tile_iterator_fragment.cu)

- [ ] [MmaSimt::IteratorB · 读取 SIMT warp 的 B 输入迭代器](mma_simt_iterator_b.cu)
  - `MmaSimt::IteratorB` 读取 SIMT warp 的 B 输入迭代器
  - 用 16×32×8 的 warp tile 核对每 lane 一次取得四个 FP32 输入，与 ThreadPlan 的列分片一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt_policy_member.cu](mma_simt_policy_member.cu), [mma_simt_tile_iterator.cu](mma_simt_tile_iterator.cu)

- [ ] [MmaVoltaTensorOp::IteratorB · 取得 Volta warp 的 B 乘数迭代器](mma_volta_tensor_op_iterator_b.cu)
  - `MmaVoltaTensorOp::IteratorB` 从 Volta warp 乘加类型取得 B 共享内存乘数迭代器。
  - SM70 的 32×32×32 warp tile 使用 FP16 B 迭代器，片段类型和 warp 的 FragmentB 一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_pipelined_policy.cu](../v2/mma_pipelined_policy.cu), [sm70_arch_tag.cpp](../../arch/sm70_arch_tag.cpp), [mma_volta_tensor_op_multiplicand_tile_iterator.cu](mma_volta_tensor_op_multiplicand_tile_iterator.cu)

- [ ] [MmaTensorOpAccumulatorTileIterator::Policy · 取得 TensorOp 累加 tile 的指令划分](mma_tensor_op_accumulator_policy.cu)
  - `MmaTensorOpAccumulatorTileIterator::Policy` 取得 TensorOp 累加 tile 的指令划分
  - 对 32×32 FP32 累加 tile 和 16×8×16 指令，验证 M、N 分别有 2 和 4 个指令 tile。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_accumulator_tile_iterator_fragment.cu](mma_tensor_op_accumulator_tile_iterator_fragment.cu)

- [ ] [MmaVoltaTensorOpAccumulatorTileIterator::Policy · 取得 Volta 累加 tile 的交错分块](mma_volta_accumulator_policy.cu)
  - `MmaVoltaTensorOpAccumulatorTileIterator::Policy` 取得 Volta 累加 tile 的交错分块
  - 对 64×32 FP32 累加 tile，核对两个 32×32 的交错 tile 及每个交错 tile 中 2×2 个 16×16 指令位置。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_volta_accumulator_tile_iterator_fragment.cu](mma_volta_accumulator_tile_iterator_fragment.cu)

- [ ] [MmaSimtTileIterator::Policy · 从 SIMT 累加器迭代器取得 lane 策略](mma_simt_tile_iterator_policy.cu)
  - `MmaSimtTileIterator::Policy` 从 SIMT 累加器迭代器取得 lane 策略
  - 核对 C 迭代器保存构造时传入的 4×8 线程布局和 4×4 lane 分块。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt_tile_iterator_fragment.cu](mma_simt_tile_iterator_fragment.cu)

- [ ] [MmaTensorOpFragmentIterator::Policy · 读取前一个 GEMM 累加片段的分段次数](mma_tensor_op_fragment_iterator_policy.cu)
  - `MmaTensorOpFragmentIterator::Policy` 读取前一个 GEMM 累加片段的分段次数
  - 把 16×32 累加 tile 划成四个 16×8 片段，对照 16×16 累加 tile 只有两段。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_fragment_iterator.cu](mma_tensor_op_fragment_iterator.cu)

- [ ] [MmaVoltaTensorOp::Policy · 取得 Volta warp 的指令策略](mma_volta_tensor_op_policy.cu)
  - `MmaVoltaTensorOp::Policy` 从 Volta warp 乘加类型读取底层指令策略。
  - SM70 使用 FP16 8×8×4 指令，将 warp 公开的 Policy 与其 ArchMmaOperator 对照并核对 OpDelta。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_volta_tensor_op_iterator_b.cu](mma_volta_tensor_op_iterator_b.cu)

- [ ] [MmaSimtPolicy::WarpShape · 读取 SIMT 的 lane 排布](mma_simt_policy_warp_shape.cu)
  - `MmaSimtPolicy::WarpShape` 读取 SIMT 的 lane 排布
  - 对比两种共 32 个 lane 的二维分工，WarpShape 是 lane 网格而不是 MNK tile。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt_policy_member.cu](mma_simt_policy_member.cu)

- [ ] [MmaTensorOp::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状](mma_tensor_op_instruction_shape.cu)
  - `MmaTensorOp::InstructionShape` 读取 warp 乘加或累加迭代器的指令形状
  - 核对公开指令形状与构造的指令 tile 一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_policy.cu](mma_tensor_op_policy.cu)

- [ ] [MmaSimt::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状](mma_simt_instruction_shape.cu)
  - `MmaSimt::InstructionShape` 读取 warp 乘加或累加迭代器的指令形状
  - 核对公开指令形状与构造的指令 tile 一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_simt_policy_member.cu](mma_simt_policy_member.cu)

- [ ] [MmaVoltaTensorOp::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状](mma_volta_tensor_op_instruction_shape.cu)
  - `MmaVoltaTensorOp::InstructionShape` 读取 warp 乘加或累加迭代器的指令形状
  - Volta 架构配置输入 8×8×4，warp 运算的 InstructionShape 公开内部组合指令 16×16×4。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_volta_tensor_op_policy.cu](mma_volta_tensor_op_policy.cu)

- [ ] [MmaTensorOpAccumulatorTileIterator::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状](mma_tensor_op_accumulator_instruction_shape.cu)
  - `MmaTensorOpAccumulatorTileIterator::InstructionShape` 读取 warp 乘加或累加迭代器的指令形状
  - 核对公开指令形状与构造的指令 tile 一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_accumulator_policy.cu](mma_tensor_op_accumulator_policy.cu)

- [ ] [MmaVoltaTensorOpAccumulatorTileIterator::InstructionShape · 读取 warp 乘加或累加迭代器的指令形状](mma_volta_accumulator_instruction_shape.cu)
  - `MmaVoltaTensorOpAccumulatorTileIterator::InstructionShape` 读取 warp 乘加或累加迭代器的指令形状
  - 核对公开指令形状与构造的指令 tile 一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_volta_accumulator_policy.cu](mma_volta_accumulator_policy.cu)

- [ ] [MmaTensorOpFastF32 · 使用 TF32 TensorOp 实现 FP32 warp 运算](mma_tensor_op_fast_f32.cu)
  - `MmaTensorOpFastF32` 使用 TF32 TensorOp 实现 FP32 warp 运算
  - 核对 fast FP32 构建器的实际类型与显式 warp 类实例化一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [op_multiply_add_fast_f32.cu](../v2/op_multiply_add_fast_f32.cu)

- [ ] [MmaTensorOpFastF32::InstructionShape · 读取 fast FP32 warp 的内部 TF32 指令分块](mma_tensor_op_fast_f32_instruction_shape.cu)
  - `MmaTensorOpFastF32::InstructionShape` 读取 fast FP32 warp 的内部 TF32 指令分块
  - 核对 FP32 输入使用 16×8×8 TF32 指令，公开类型与硬件运算一致。
  - CUDA 目标架构 `sm_90a`
  - 先修 [mma_tensor_op_fast_f32.cu](mma_tensor_op_fast_f32.cu)
