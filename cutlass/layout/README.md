# 矩阵布局和参数类型

矩阵坐标是逻辑位置. 步长负责把它换算成存储偏移. 先区分行列顺序, 再看批次跨度.

- [ ] [GemmCoord · 读取三个维度](gemm_coord.cpp)
  - `GemmCoord` 保存 M, N, K 三个整数, 通过 m(), n(), k() 分别读取
  - 构造 (4,3,2) 后, m() 为 4, n() 为 3, k() 为 2. 同一类型也可表示块坐标.
  - 先修 无

- [ ] [RowMajor::packed / ColumnMajor::packed · 推导行列跨度](packed.cpp)
  - `RowMajor::packed` 由矩阵形状构造连续行主序布局, 行步长等于列数
  - `ColumnMajor::packed` 构造连续列主序布局, 列步长等于行数
  - RowMajor::packed 和 ColumnMajor::packed 从物理形状计算步长
  - 半精度每次访问 8 个元素, 区分 K 和 N 各自的对齐限制
  - 先修 [gemm_coord.cpp](gemm_coord.cpp), [major.cpp](../../cute/layout/major.cpp)

- [ ] [make_cute_packed_stride · 连续存储和零步长广播](make_cute_packed_stride.cpp)
  - `make_cute_packed_stride` 根据形状和步长类型补齐连续存储所需的动态步长
  - make_cute_packed_stride 生成连续的 D(M,N,L) 步长
  - C 的 M 和 L 步长为零, 所有行共享长度为 N 的偏置
  - 先修 [packed.cpp](packed.cpp), [cosize.cpp](../../cute/layout/cosize.cpp)
