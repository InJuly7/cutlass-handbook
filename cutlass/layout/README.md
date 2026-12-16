# 矩阵布局与维度

先看紧凑布局沿连续轴前进的规则, 再检查主维步长和地址对齐.

- [ ] [GemmCoord · 读取三个维度](gemm_coord.cpp)
  - `GemmCoord` 保存 M, N, K 三个整数, 通过 m(), n(), k() 分别读取
  - 构造 (4,3,2) 后, m() 为 4, n() 为 3, k() 为 2. 同一类型也可表示块坐标.
  - 先修 无

- [ ] [RowMajor::packed · 行主序的行距](row_major.cpp)
  - `RowMajor::packed` 由矩阵形状构造连续行主序布局, 行步长等于列数
  - 3×4 矩阵的主维步长为 4.
  - 先修 [stride.cpp](../../cute/layout/stride.cpp)

- [ ] [ColumnMajor::packed · 列主序的列距](column_major.cpp)
  - `ColumnMajor::packed` 构造连续列主序布局, 列步长等于行数
  - 3×4 矩阵的主维步长为 3.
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
