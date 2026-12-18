# 矩阵布局与维度

先看紧凑布局沿连续轴前进的规则, 再检查主维步长和地址对齐.

- [ ] [GemmCoord · 读取三个维度](gemm_coord.cpp)
  - `GemmCoord` 保存 M, N, K 三个整数, 通过 m(), n(), k() 分别读取
  - 构造 (4,3,2) 后, m() 为 4, n() 为 3, k() 为 2. 同一类型也可表示块坐标.
  - 先修 无

- [ ] [BatchedGemmCoord · 给 GEMM 坐标附加批次维](batched_gemm_coord.cpp)
  - `BatchedGemmCoord` 以一个四维坐标保存 M、N、K 和批次，mnk() 提取前三个分量。
  - 用不同的数值验证四个访问器和 mnk() 返回的维度顺序。
  - 先修 [gemm_coord.cpp](gemm_coord.cpp)

- [ ] [RowMajor::packed · 行主序的行距](row_major.cpp)
  - `RowMajor::packed` 由矩阵形状构造连续行主序布局, 行步长等于列数
  - 3×4 矩阵的主维步长为 4.
  - 显式传入带填充的行距 6，核对坐标 (2, 3) 的偏移。
  - 先修 [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [ColumnMajor::packed · 列主序的列距](column_major.cpp)
  - `ColumnMajor::packed` 构造连续列主序布局, 列步长等于行数
  - 3×4 矩阵的主维步长为 3.
  - 显式传入带填充的列距 6，核对坐标 (2, 3) 的偏移。
  - 先修 [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [组合 · 比较两种布局的对齐条件](packed.cpp)
  - RowMajor::packed 和 ColumnMajor::packed 从物理形状计算步长
  - 半精度每次访问 8 个元素, 区分 K 和 N 各自的对齐限制
  - 先修 [gemm_coord.cpp](gemm_coord.cpp), [row_major.cpp](row_major.cpp), [column_major.cpp](column_major.cpp)

- [ ] [make_cute_packed_stride · 连续存储和零步长广播](make_cute_packed_stride.cpp)
  - `make_cute_packed_stride` 根据形状和步长类型补齐连续存储所需的动态步长
  - make_cute_packed_stride 生成连续的 D(M,N,L) 步长
  - C 的 M 和 L 步长为零, 所有行共享长度为 N 的偏置
  - 先修 [cosize.cpp](../../cute/layout/cosize.cpp), [row_major.cpp](row_major.cpp), [stride_type.cpp](../../cute/layout/stride_type.cpp)

- [ ] [FastDivmod · 把线性编号拆成商和余数](fast_divmod.cpp)
  - `FastDivmod` 为固定正除数预计算参数, 之后可重复使用同一个对象求商和余数.
  - 以 5 为一组, 编号 13 对应第 2 组的第 3 项. divmod 返回商并写回余数.
  - 先修 无

- [ ] [TensorRef · 把指针与矩阵布局一起传递](tensor_ref.cpp)
  - `TensorRef` 引用外部存储并用布局解释坐标. 主维步长以元素为单位, 引用不保存矩阵边界.
  - 行距为 5 时 (1,2) 引用偏移 7, 写入可从原数组读到.
  - 先修 [row_major.cpp](row_major.cpp)

- [ ] [MatrixCoord · 保存矩阵的行列坐标](matrix_coord.cpp)
  - `MatrixCoord` 按行、列顺序保存两个整数, 用命名访问器区分轴.
  - 行号为 2, 列号为 5. 坐标本身不表示线性偏移.
  - 先修 无

- [ ] [RowMajorVoltaTensorOpMultiplicandCrosswise · 将行列坐标映射到 Volta 乘数的交错地址](row_major_volta_tensor_op_multiplicand_crosswise.cpp)
  - `RowMajorVoltaTensorOpMultiplicandCrosswise` 将行列坐标映射到 Volta 乘数的交错地址
  - 验证 64×64 的 FP16 逻辑坐标在 packed 缓冲区内一一映射，同时保留每个四元素向量的连续性。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [RowMajor::LongIndex · 用宽整数保存行主序线性偏移](row_major_long_index.cpp)
  - `RowMajor::LongIndex` 用宽整数保存行主序线性偏移
  - 行和列可以各用 32 位整数，线性元素偏移可超过 32 位。验证带填充行距下的偏移计算。
  - 先修 [row_major.cpp](row_major.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [Coord::LongIndex · 从 stride 坐标取得宽偏移类型](coord_long_index.cpp)
  - `Coord::LongIndex` 从 stride 坐标取得宽偏移类型
  - RowMajor 的 Stride 是 Coord。以超过 32 位范围的行距验证 Stride 元素和 LongIndex 均可保留原值。
  - 先修 [row_major_long_index.cpp](row_major_long_index.cpp), [stride_type.cpp](../../cute/layout/stride_type.cpp)

- [ ] [TensorRef::LongIndex · 从张量引用读取布局的宽偏移类型](tensor_ref_long_index.cpp)
  - `TensorRef::LongIndex` 从张量引用读取布局的宽偏移类型
  - TensorRef 的 LongIndex 由行主序布局传入。只计算逻辑偏移，用极大行距验证类型传递。
  - 先修 [tensor_ref.cpp](tensor_ref.cpp), [row_major_long_index.cpp](row_major_long_index.cpp)

- [ ] [product · 元素数与批间步长](coord_product.cpp)
  - `product` 相乘 CUTLASS 坐标对象的分量。可用于尺寸坐标，也可沿用到 GemmCoord 返回的二维视图。
  - 核对 GEMM 的三个尺寸分量的乘积，并用 m、n 两轴求一个紧凑矩阵的批间步长。
  - 先修 [gemm_coord.cpp](gemm_coord.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [MatrixShape · 在类型中保存行列维度](matrix_shape.cpp)
  - `MatrixShape` 将行数和列数编码为编译期常量, 常用于分块参数.
  - 3×5 的形状有 15 个逻辑元素.
  - 先修 [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [TensorView · 为矩阵引用加上逻辑范围](tensor_view.cpp)
  - `TensorView` 在指针和布局之外保存 extent, 可对坐标执行包含判断.
  - 两行三列的视图用行距 5, (1,2) 有效且写入偏移 7, (0,3) 越界.
  - 先修 [tensor_ref.cpp](tensor_ref.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [RowMajorInterleaved · 每两行交错存储](rowmajorinterleaved.cpp)
  - `RowMajorInterleaved` 按固定组宽将相邻行交错, 以组为单位推进主维步长.
  - 组宽为 2, (1,1) 的偏移为 3, 沿未交错轴推进 1 会跨 2 个元素.
  - 先修 [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [ColumnMajorInterleaved · 每两列交错存储](columnmajorinterleaved.cpp)
  - `ColumnMajorInterleaved` 按固定组宽将相邻列交错, 以组为单位推进主维步长.
  - 组宽为 2, (1,1) 的偏移为 3, 沿未交错轴推进 1 会跨 2 个元素.
  - 先修 [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [LayoutTranspose · 在类型层面切换行列布局](layout_transpose.cpp)
  - `LayoutTranspose` 这是布局类型映射. 行主序与列主序互为转置类型.
  - 交换行列观察口径后, 相同元素仍落在原偏移.
  - 先修 [column_major.cpp](column_major.cpp), [row_major.cpp](row_major.cpp)

- [ ] [TagToStrideA_t · A 的行主序步长](tag_stride_a.cpp)
  - `TagToStrideA_t` 把布局标签转换为 A 在 CuTe 的 (M,K,L) 步长类型.
  - 使用同一个 3×4 形状, 第 1 轴连续, 另一轴取连续轴的长度作为步长.
  - 先修 [make_cute_packed_stride.cpp](make_cute_packed_stride.cpp), [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [TagToStrideB_t · B 的行主序步长](tag_stride_b.cpp)
  - `TagToStrideB_t` 把布局标签转换为 B 在 CuTe 的 (N,K,L) 步长类型.
  - 使用同一个 3×4 形状, 第 0 轴连续, 另一轴取连续轴的长度作为步长.
  - 先修 [make_cute_packed_stride.cpp](make_cute_packed_stride.cpp), [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [TagToStrideC_t · C 的行主序步长](tag_stride_c.cpp)
  - `TagToStrideC_t` 把布局标签转换为 C 在 CuTe 的 (M,N,L) 步长类型.
  - 使用同一个 3×4 形状, 第 1 轴连续, 另一轴取连续轴的长度作为步长.
  - 先修 [make_cute_packed_stride.cpp](make_cute_packed_stride.cpp), [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [round_nearest · 向上补齐到指定倍数](round_nearest.cpp)
  - `round_nearest` 给定非负值和正的对齐单位, 返回不小于输入的最小倍数.
  - 以 16 为单位核对零、整倍数和刚超出边界的输入.
  - 先修 无

- [ ] [cutlass::make_TensorRef · 推导指针和布局对应的 TensorRef](make_tensor_ref.cpp)
  - `cutlass::make_TensorRef` 根据带元素类型的指针和布局值构造非拥有的 TensorRef.
  - 同一指针绑定行主序和列主序布局. 验证同一逻辑坐标落在两个不同的地址上.
  - 先修 [tensor_ref.cpp](tensor_ref.cpp), [row_major.cpp](row_major.cpp), [column_major.cpp](column_major.cpp)

- [ ] [cutlass::reorder_column · 重排交错 GEMM 的 B 矩阵列](reorder_column.cu)
  - `cutlass::reorder_column` 用交错宽度分组重排列坐标, 保留每个元素原来的归约行.
  - 核对交错宽度 16 的整组固定置换, 并证明两行独立采用同一置换.
  - 先修 [tensor_ref.cpp](tensor_ref.cpp), [gemm_coord.cpp](gemm_coord.cpp), [row_major.cpp](row_major.cpp)

- [ ] [cutlass::FillMode · 选择矩阵覆盖的三角区](fill_mode.cpp)
  - `cutlass::FillMode` 在 BLAS 参数中声明覆盖完整矩阵、上三角、下三角或对角线.
  - 用库的三角边界比较器核对下三角接受行号大于列号的坐标, 上三角接受相反坐标, 两者都包含对角线.
  - 先修 无

- [ ] [cutlass::SideMode · 指定三角矩阵位于乘积哪一侧](side_mode.cpp)
  - `cutlass::SideMode` 为 TRMM/SYMM 这类运算区分左侧或右侧的特殊矩阵.
  - 核对 CUTLASS 翻转操作数次序时将左右标签互换.
  - 先修 无

- [ ] [cutlass::BlasMode · 声明 BLAS 的矩阵结构](blas_mode.cpp)
  - `cutlass::BlasMode` 为对称、Hermitian 或三角运算提供各自的结构标签。
  - 用编译期分派识别对称与 Hermitian 结构，普通 GEMM 不提供该结构保证。
  - 先修 无

- [ ] [cutlass::DiagType · 声明三角矩阵的对角线语义](diag_type.cpp)
  - `cutlass::DiagType` 区分存储中的普通对角元素、隐式为 1 的单位对角线和内部零对角线。
  - 单位对角线直接取 1；普通对角线保留存储值。
  - 先修 无

- [ ] [TensorOpMultiplicandCongruous · 为 Tensor Core 操作数构造共享内存布局](tensorop_multiplicand_congruous.cpp)
  - `TensorOpMultiplicandCongruous` 通过元素位宽和 Crosswise 参数选择适合 Tensor Core 加载的地址排列。
  - 核对一次 128 位访问包含 4 个元素，并检查 packed 保留连续维的长度 32 作为步长。
  - 先修 [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [TensorOpMultiplicandCrosswise · 为 Tensor Core 操作数构造共享内存布局](tensorop_multiplicand_crosswise.cpp)
  - `TensorOpMultiplicandCrosswise` 通过元素位宽和 Crosswise 参数选择适合 Tensor Core 加载的地址排列。
  - 核对一次 128 位访问包含 1 个元素，并检查 packed 保留连续维的长度 8 作为步长。
  - 先修 [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [PackedVectorLayout · 表示紧凑的一维向量](packed_vector_layout.cpp)
  - `PackedVectorLayout` 一维坐标直接映射为元素偏移，跨度固定为 1。
  - 用长度 7 的向量核对元素偏移、跨度和所需元素数。
  - 先修 [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [cutlass::TensorViewWrite · 按逻辑坐标导出张量](tensor_view_write.cpp)
  - `cutlass::TensorViewWrite` 将 TensorView 的逻辑元素按各轴分隔写入流, 可配合宿主机张量导出调试数据.
  - 两行的实际跨度为 3, 验证输出只包含每行的两个有效元素.
  - 先修 [tensor_view.cpp](tensor_view.cpp), [row_major.cpp](row_major.cpp)

- [ ] [FastDivmodU64 · 预计算任意正除数的 64 位商和余数](fast_divmod_u64.cu)
  - `FastDivmodU64` 预计算任意正除数的 64 位商和余数
  - 在主机以除数 7 构造对象，一个 warp 按线程处理不同的 64 位整数，逐项与除法和取模对照。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [FastDivmodU64Pow2 · 以移位和掩码计算 2 的幂除法](fast_divmod_u64_pow2.cu)
  - `FastDivmodU64Pow2` 以移位和掩码计算 2 的幂除法
  - 在主机以除数 16 构造对象，一个 warp 按线程处理不同的 64 位整数，逐项与除法和取模对照。
  - CUDA 目标架构 `sm_90a`
  - 先修 无

- [ ] [PitchLinearCoord · 用连续轴和跨步轴表示二维位置](pitch_linear_coord.cpp)
  - `PitchLinearCoord` 用连续轴和跨步轴表示二维位置
  - 构造 (5, 2) 的位置，核对两轴的读写不会互相影响。
  - 先修 无

- [ ] [TensorOpMultiplicand · 用异或重排共享内存的向量槽](tensor_op_multiplicand.cpp)
  - `TensorOpMultiplicand` 在一个 64×8 FP16 共享内存分块内，以所在行对连续方向的 128 位向量编号做异或。
  - 核对 512 个元素的偏移和一一映射。一个向量内的 8 个半精度元素保持相邻。
  - 先修 [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [NoPermute · 用标记保留基础矩阵寻址](no_permute.cu)
  - `NoPermute` 用标记保留基础矩阵寻址
  - 模板收到 NoPermute 时直接使用行主序步长。两处坐标按原始行距得到不同偏移。
  - 先修 [row_major.cpp](row_major.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [Tensor4DPermute0213RowMajor · 交换四维分解的两个中间轴](tensor_4d_permute_0213_row_major.cu)
  - `Tensor4DPermute0213RowMajor` 交换四维分解的两个中间轴
  - 将 4×6 矩阵分解成 2×2×3×2，重排后按 6×4 行主序寻址。核对每个坐标及两种坐标接口。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp), [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [Tensor4DPermute0213ColumnMajor · 按列主序交换四维张量的中间轴](tensor_4d_permute_0213_column_major.cu)
  - `Tensor4DPermute0213ColumnMajor` 把矩阵坐标拆成四轴，交换轴 1 和轴 2，再以列主序计算目标偏移。
  - 核对 4×12 源矩阵到 6×8 目标矩阵的每个坐标。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp), [pitch_linear_coord.cpp](pitch_linear_coord.cpp), [tensor_4d_permute_0213_row_major.cu](tensor_4d_permute_0213_row_major.cu)

- [ ] [Tensor4DPermute0213ColumnMajorInverse · 恢复四维中间轴置换前的列主序地址](tensor_4d_permute_0213_column_major_inverse.cu)
  - `Tensor4DPermute0213ColumnMajorInverse` 用交换后的维长构造逆布局，将坐标映射回原矩阵的列主序地址。
  - 逐个核对 6×8 坐标到原 4×12 的偏移。
  - 先修 [tensor_4d_permute_0213_column_major.cu](tensor_4d_permute_0213_column_major.cu)

- [ ] [Tensor4DPermuteBMM0213RowMajor · 把批次内组号合并到列坐标](tensor_4d_permute_bmm_0213_row_major.cu)
  - `Tensor4DPermuteBMM0213RowMajor` 从 blockIdx.z 拆出外层批次和组内批次，将组内批次合并到目标矩阵的列维。
  - 每批一个 warp，核对四批 4×5 到两批 4×10 的行主序偏移。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp), [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [Tensor4DPermuteBMM0213RowMajorInverse · 从列坐标恢复组内批次](tensor_4d_permute_bmm_0213_row_major_inverse.cu)
  - `Tensor4DPermuteBMM0213RowMajorInverse` 由列坐标拆出组内批次并与 blockIdx.z 合成原始批次号。
  - 每批一个 warp，核对两批 4×10 坐标回到四批 4×5 的行主序偏移。
  - 先修 [tensor_4d_permute_bmm_0213_row_major.cu](tensor_4d_permute_bmm_0213_row_major.cu)

- [ ] [Tensor4DPermuteBMM0321ColumnMajor · 把批次内组号合并到行坐标](tensor_4d_permute_bmm_0321_column_major.cu)
  - `Tensor4DPermuteBMM0321ColumnMajor` 从 blockIdx.z 拆出外层批次和组内批次，将组内批次合并到目标矩阵的行维。
  - 每批一个 warp，核对四批 4×5 到两批 8×5 的列主序偏移。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp), [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [Tensor4DPermuteBMM0321ColumnMajorInverse · 从行坐标恢复组内批次](tensor_4d_permute_bmm_0321_column_major_inverse.cu)
  - `Tensor4DPermuteBMM0321ColumnMajorInverse` 由行坐标拆出组内批次并与 blockIdx.z 合成原始批次号。
  - 每批一个 warp，核对两批 8×5 坐标回到四批 4×5 的列主序偏移。
  - 先修 [tensor_4d_permute_bmm_0321_column_major.cu](tensor_4d_permute_bmm_0321_column_major.cu)

- [ ] [Tensor5DPermute02413ColumnMajor · 按 0、2、4、1、3 重排五维列主序地址](tensor_5d_permute_02413_column_major.cu)
  - `Tensor5DPermute02413ColumnMajor` 先从矩阵行列拆出五轴。目标行合并轴 0、2，列合并轴 4、1、3。
  - 遍历非等长五轴，核对 6×120 到 8×90 列主序的每个偏移。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp), [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [Tensor5DPermute02413ColumnMajorInverse · 恢复五维置换前的列主序地址](tensor_5d_permute_02413_column_major_inverse.cu)
  - `Tensor5DPermute02413ColumnMajorInverse` 从置换后的矩阵恢复五轴位置，并按原布局合并成行列偏移。
  - 逐个核对 8×90 目标坐标回到 6×120 源矩阵的位置。
  - 先修 [tensor_5d_permute_02413_column_major.cu](tensor_5d_permute_02413_column_major.cu)

- [ ] [Tensor5DPermute20314RowMajor · 按 2、0、3、1、4 重排五维行主序地址](tensor_5d_permute_20314_row_major.cu)
  - `Tensor5DPermute20314RowMajor` 先从矩阵行列拆出五轴。目标行合并轴 2、0，列合并轴 3、1、4。
  - 遍历非等长五轴，核对 6×120 到 8×90 行主序的每个偏移。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp), [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [Tensor5DPermute20314RowMajorInverse · 恢复五维置换前的行主序地址](tensor_5d_permute_20314_row_major_inverse.cu)
  - `Tensor5DPermute20314RowMajorInverse` 从置换后的矩阵恢复五轴位置，并按原布局合并成行列偏移。
  - 逐个核对 8×90 目标坐标回到 6×120 源矩阵的位置。
  - 先修 [tensor_5d_permute_20314_row_major.cu](tensor_5d_permute_20314_row_major.cu)

- [ ] [InversePermute · 由正向重排取得逆映射类型](inverse_permute.cu)
  - `InversePermute` 由正向重排取得逆映射类型
  - 对 NoPermute，逆类型仍为原类型。对 0213 行主序重排，按重排后的 6×4 形状构造逆映射并逐坐标往返。
  - 先修 [no_permute.cu](no_permute.cu), [tensor_4d_permute_0213_row_major.cu](tensor_4d_permute_0213_row_major.cu)

- [ ] [cutlass::layout::is_trivial_permute · 识别占位的无重排类型](is_trivial_permute.cu)
  - `cutlass::layout::is_trivial_permute` 在编译期识别 NoPermute, 可据此跳过重排地址计算.
  - 核对 NoPermute 为真，实际四维重排类型为假.
  - 先修 [no_permute.cu](no_permute.cu), [tensor_4d_permute_0213_row_major.cu](tensor_4d_permute_0213_row_major.cu)

- [ ] [PitchLinearShape · 在类型中固定连续宽度和跨步高度](pitch_linear_shape.cpp)
  - `PitchLinearShape` 在类型中固定连续宽度和跨步高度
  - 构造 32×3 的静态矩形，核对两个轴的大小和 96 个逻辑位置。
  - 先修 无

- [ ] [PitchLinear · 把连续坐标映射到带行间填充的地址](pitch_linear_layout.cpp)
  - `PitchLinear` 把连续坐标映射到带行间填充的地址
  - 对照 pitch=16 和紧密 pitch=10 的布局，验证同一坐标的偏移和反向映射。
  - 先修 [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [ColumnMajorTensorOpMultiplicandCongruous · 为 Tensor Core 的列主序输入建立共享内存地址映射](column_major_tensor_op_congruous.cpp)
  - `ColumnMajorTensorOpMultiplicandCongruous` 为 Tensor Core 的列主序输入建立共享内存地址映射
  - 在 64×8 tile 上核对地址一一对应，并确认映射会在 tile 内重排部分坐标。
  - 先修 无

- [ ] [TensorRef::add_pointer_offset · 按元素调整引用的基地址](tensor_ref_add_pointer_offset.cpp)
  - `TensorRef::add_pointer_offset` 按元素调整引用的基地址
  - 正负偏移都以元素计数，原行距保持有效。修改引用中的坐标会写入调整后对应的数组位置。
  - 先修 [tensor_ref.cpp](tensor_ref.cpp)

- [ ] [TensorRef::reset · 重新绑定指针和布局](tensor_ref_reset.cu)
  - `TensorRef::reset` 重绑定已有张量引用的地址，可同时替换布局
  - 一个 warp 核对两个重载。仅传指针时保持原行距 4，再传显式布局时以行距 6 访问第二个缓冲区。
  - CUDA 目标架构 `sm_90a`
  - 先修 [tensor_ref.cpp](tensor_ref.cpp), [row_major.cpp](row_major.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [Coord::Index · 读取坐标每个分量的整数类型](coord_index.cpp)
  - `Coord::Index` 读取坐标每个分量的整数类型
  - 用默认坐标和列主序的步长坐标对照 32 位索引与 64 位步长，包括大于 32 位上限的行距。
  - 先修 [column_major.cpp](column_major.cpp), [coord_long_index.cpp](coord_long_index.cpp)

- [ ] [MatrixCoord::Index · 构造有符号的行列坐标](matrix_coord_index.cpp)
  - `MatrixCoord::Index` 构造有符号的行列坐标
  - 用两个有符号 Index 构造矩阵坐标，验证负行坐标可用于表达相对位移。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [MatrixCoord::column · 读取或修改列坐标](matrix_coord_column.cpp)
  - `MatrixCoord::column` 通过列坐标访问器取得对应分量的引用
  - 用列坐标表示卷积的宽度步长。通过可写引用更新列步长，再用只读视图核对列步长已更新且行步长保持原值。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp), [matrix_coord_index.cpp](matrix_coord_index.cpp)

- [ ] [GemmCoord::Index · 以构造参数的类型传入 MNK](gemm_coord_index.cpp)
  - `GemmCoord::Index` 以构造参数的类型传入 MNK
  - 将三个整数分别转成 Index，并核对 M、N、K 的构造顺序。
  - 先修 [gemm_coord.cpp](gemm_coord.cpp)

- [ ] [TensorRef::Index · 从张量引用取得布局的逻辑索引类型](tensor_ref_index.cpp)
  - `TensorRef::Index` 从张量引用取得布局的逻辑索引类型
  - TensorRef 保留布局的逻辑行列类型。用宽行距验证元素偏移同时可以超过 32 位。
  - 先修 [tensor_ref.cpp](tensor_ref.cpp), [row_major_long_index.cpp](row_major_long_index.cpp)

- [ ] [AffineRankN · 用独立的轴步长映射坐标](affine_rank_n.cpp)
  - `AffineRankN` 用独立的轴步长映射坐标
  - 用带填充的布局核对坐标 (2, 3) 的元素偏移。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [AffineRank2ColumnMajor · 以列主序默认值建立二维仿射布局](affine_rank_2_column_major.cpp)
  - `AffineRank2ColumnMajor` 以列主序默认值建立二维仿射布局
  - 用带填充的布局核对坐标 (2, 3) 的元素偏移。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [AffineRank2RowMajor · 以行主序默认值建立二维仿射布局](affine_rank_2_row_major.cpp)
  - `AffineRank2RowMajor` 以行主序默认值建立二维仿射布局
  - 用带填充的布局核对坐标 (2, 3) 的元素偏移。
  - 先修 [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [Affine2Layout_Factory · 由轴间隔生成二维仿射布局](affine_2_layout_factory.cpp)
  - `Affine2Layout_Factory` 根据行主序或列主序公式，把两个轴的间隔和矩阵尺寸转换成布局步长。
  - 固定 3×5 矩阵和间隔 (2,3)，核对行主序 (30,3)、列主序 (2,18) 和所有坐标的偏移。
  - 先修 [affine_rank_2_row_major.cpp](affine_rank_2_row_major.cpp), [affine_rank_2_column_major.cpp](affine_rank_2_column_major.cpp)

- [ ] [RowMajor::Index · 读取布局的逻辑坐标类型](row_major_index.cpp)
  - `RowMajor::Index` 读取布局的逻辑坐标类型
  - 两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。
  - 先修 [row_major_long_index.cpp](row_major_long_index.cpp)

- [ ] [ColumnMajor::Index · 读取布局的逻辑坐标类型](column_major_index.cpp)
  - `ColumnMajor::Index` 读取布局的逻辑坐标类型
  - 两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。
  - 先修 [column_major.cpp](column_major.cpp)

- [ ] [ColumnMajor::LongIndex · 读取布局线性元素偏移的宽整数类型](column_major_long_index.cpp)
  - `ColumnMajor::LongIndex` 读取布局线性元素偏移的宽整数类型
  - 用 64 位步长 2³² 验证线性偏移等于3 × 列距 + 2，并检查布局调用返回 LongIndex。
  - 先修 [column_major_index.cpp](column_major_index.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [PitchLinear::Index · 读取布局的逻辑坐标类型](pitch_linear_index.cpp)
  - `PitchLinear::Index` 读取布局的逻辑坐标类型
  - 两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。
  - 先修 [pitch_linear_layout.cpp](pitch_linear_layout.cpp)

- [ ] [PitchLinear::LongIndex · 读取布局线性元素偏移的宽整数类型](pitch_linear_long_index.cpp)
  - `PitchLinear::LongIndex` 读取布局线性元素偏移的宽整数类型
  - 用 64 位步长 2³² 验证线性偏移等于3 × pitch + 2，并检查布局调用返回 LongIndex。
  - 先修 [pitch_linear_index.cpp](pitch_linear_index.cpp), [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [AffineRank2ColumnMajor::Index · 读取布局的逻辑坐标类型](affine_rank_2_column_major_index.cpp)
  - `AffineRank2ColumnMajor::Index` 读取布局的逻辑坐标类型
  - 两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。
  - 先修 [affine_rank_2_column_major.cpp](affine_rank_2_column_major.cpp)

- [ ] [AffineRank2ColumnMajor::LongIndex · 读取布局线性元素偏移的宽整数类型](affine_rank_2_column_major_long_index.cpp)
  - `AffineRank2ColumnMajor::LongIndex` 读取布局线性元素偏移的宽整数类型
  - 用 64 位步长 2³² 验证线性偏移等于3 × 列步长 + 2，并检查布局调用返回 LongIndex。
  - 先修 [affine_rank_2_column_major_index.cpp](affine_rank_2_column_major_index.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [AffineRank2RowMajor::Index · 读取布局的逻辑坐标类型](affine_rank_2_row_major_index.cpp)
  - `AffineRank2RowMajor::Index` 读取布局的逻辑坐标类型
  - 两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。
  - 先修 [affine_rank_2_row_major.cpp](affine_rank_2_row_major.cpp)

- [ ] [AffineRank2RowMajor::LongIndex · 读取布局线性元素偏移的宽整数类型](affine_rank_2_row_major_long_index.cpp)
  - `AffineRank2RowMajor::LongIndex` 读取布局线性元素偏移的宽整数类型
  - 用 64 位步长 2³² 验证线性偏移等于2 × 行步长 + 3，并检查布局调用返回 LongIndex。
  - 先修 [affine_rank_2_row_major_index.cpp](affine_rank_2_row_major_index.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [RowMajorInterleaved::Index · 读取布局的逻辑坐标类型](row_major_interleaved_index.cpp)
  - `RowMajorInterleaved::Index` 读取布局的逻辑坐标类型
  - 两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。
  - 先修 [rowmajorinterleaved.cpp](rowmajorinterleaved.cpp)

- [ ] [RowMajorInterleaved::LongIndex · 读取布局线性元素偏移的宽整数类型](row_major_interleaved_long_index.cpp)
  - `RowMajorInterleaved::LongIndex` 读取布局线性元素偏移的宽整数类型
  - 用 64 位步长 2³² 验证线性偏移等于交错组的步长加组内偏移 13，并检查布局调用返回 LongIndex。
  - 先修 [row_major_interleaved_index.cpp](row_major_interleaved_index.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [ColumnMajorInterleaved::Index · 读取布局的逻辑坐标类型](column_major_interleaved_index.cpp)
  - `ColumnMajorInterleaved::Index` 读取布局的逻辑坐标类型
  - 两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。
  - 先修 [columnmajorinterleaved.cpp](columnmajorinterleaved.cpp)

- [ ] [ColumnMajorInterleaved::LongIndex · 读取布局线性元素偏移的宽整数类型](column_major_interleaved_long_index.cpp)
  - `ColumnMajorInterleaved::LongIndex` 读取布局线性元素偏移的宽整数类型
  - 用 64 位步长 2³² 验证线性偏移等于交错组的步长加组内偏移 13，并检查布局调用返回 LongIndex。
  - 先修 [column_major_interleaved_index.cpp](column_major_interleaved_index.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [RowMajor::TensorCoord · 读取逻辑坐标类型](row_major_tensor_coord.cpp)
  - `RowMajor::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 RowMajor 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [row_major.cpp](row_major.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [ColumnMajor::TensorCoord · 读取逻辑坐标类型](column_major_tensor_coord.cpp)
  - `ColumnMajor::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 ColumnMajor 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [column_major.cpp](column_major.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [PitchLinear::TensorCoord · 读取逻辑坐标类型](pitch_linear_tensor_coord.cpp)
  - `PitchLinear::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 PitchLinear 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [pitch_linear_layout.cpp](pitch_linear_layout.cpp), [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [AffineRankN::TensorCoord · 读取逻辑坐标类型](affine_rank_n_tensor_coord.cpp)
  - `AffineRankN::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 AffineRankN<2> 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [affine_rank_n.cpp](affine_rank_n.cpp)

- [ ] [AffineRankN::Index · 读取布局的逻辑坐标类型](affine_rank_n_index.cpp)
  - `AffineRankN::Index` 读取布局的逻辑坐标类型
  - 两个坐标分量采用 32 位索引。用 64 位步长检查所得线性地址。
  - 先修 [affine_rank_n.cpp](affine_rank_n.cpp), [affine_rank_n_tensor_coord.cpp](affine_rank_n_tensor_coord.cpp)

- [ ] [AffineRankN::LongIndex · 读取布局线性元素偏移的宽整数类型](affine_rank_n_long_index.cpp)
  - `AffineRankN::LongIndex` 读取布局线性元素偏移的宽整数类型
  - 用 64 位步长 2³² 验证线性偏移等于2 × 第一轴步长 + 9，并检查布局调用返回 LongIndex。
  - 先修 [affine_rank_n_index.cpp](affine_rank_n_index.cpp)

- [ ] [AffineRank2ColumnMajor::TensorCoord · 读取逻辑坐标类型](affine_rank_2_column_major_tensor_coord.cpp)
  - `AffineRank2ColumnMajor::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 AffineRank2ColumnMajor 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [affine_rank_2_column_major.cpp](affine_rank_2_column_major.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [AffineRank2RowMajor::TensorCoord · 读取逻辑坐标类型](affine_rank_2_row_major_tensor_coord.cpp)
  - `AffineRank2RowMajor::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 AffineRank2RowMajor 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [affine_rank_2_row_major.cpp](affine_rank_2_row_major.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [RowMajorInterleaved::TensorCoord · 读取逻辑坐标类型](row_major_interleaved_tensor_coord.cpp)
  - `RowMajorInterleaved::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 RowMajorInterleaved<2> 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [rowmajorinterleaved.cpp](rowmajorinterleaved.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [ColumnMajorInterleaved::TensorCoord · 读取逻辑坐标类型](column_major_interleaved_tensor_coord.cpp)
  - `ColumnMajorInterleaved::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 ColumnMajorInterleaved<2> 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [columnmajorinterleaved.cpp](columnmajorinterleaved.cpp), [matrix_coord.cpp](matrix_coord.cpp)

- [ ] [PackedVectorLayout::TensorCoord · 读取逻辑坐标类型](packed_vector_layout_tensor_coord.cpp)
  - `PackedVectorLayout::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 静态核对 PackedVectorLayout 的 TensorCoord 与其公开的坐标类型一致。
  - 先修 [packed_vector_layout.cpp](packed_vector_layout.cpp)

- [ ] [TensorRef::TensorCoord · 读取逻辑坐标类型](tensor_ref_tensor_coord.cpp)
  - `TensorRef::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 以行主序和 PitchLinear 分别构造引用，验证坐标类型由布局决定。
  - 先修 [tensor_ref.cpp](tensor_ref.cpp), [row_major_tensor_coord.cpp](row_major_tensor_coord.cpp), [pitch_linear_tensor_coord.cpp](pitch_linear_tensor_coord.cpp)

- [ ] [TensorView::TensorCoord · 读取逻辑坐标类型](tensor_view_tensor_coord.cpp)
  - `TensorView::TensorCoord` 取得该布局或张量视图使用的逻辑坐标类型。
  - 按列主序构造 2×3 视图，用 TensorCoord 指定范围和位置，核对 (1, 2) 写入偏移 5。
  - 先修 [tensor_view.cpp](tensor_view.cpp), [tensor_ref_tensor_coord.cpp](tensor_ref_tensor_coord.cpp), [column_major_tensor_coord.cpp](column_major_tensor_coord.cpp)

- [ ] [VoltaTensorOpMultiplicandCongruous · 把乘数坐标映射到交错共享内存](volta_tensor_op_multiplicand_congruous.cpp)
  - `VoltaTensorOpMultiplicandCongruous` 将 pitch-linear 的连续轴、跨距轴映射到物理元素偏移。
  - 对 64×64 的坐标检查完整双射及连续 8 元素的向量访问，核对代表坐标的偏移。
  - 先修 [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [VoltaTensorOpMultiplicandCrosswise · 把乘数坐标映射到交错共享内存](volta_tensor_op_multiplicand_crosswise.cpp)
  - `VoltaTensorOpMultiplicandCrosswise` 将 pitch-linear 的连续轴、跨距轴映射到物理元素偏移。
  - 对 64×64 的坐标检查完整双射及连续 4 元素的向量访问，核对代表坐标的偏移。
  - 先修 [pitch_linear_coord.cpp](pitch_linear_coord.cpp)

- [ ] [TensorOpMultiplicand64bCrosswise · 把乘数坐标映射到交错共享内存](tensor_op_multiplicand_64b_crosswise.cpp)
  - `TensorOpMultiplicand64bCrosswise` 将 pitch-linear 的连续轴、跨距轴映射到物理元素偏移。
  - 对 64×64 的坐标检查完整双射及连续 1 元素的向量访问，核对代表坐标的偏移。
  - 先修 [pitch_linear_coord.cpp](pitch_linear_coord.cpp)
