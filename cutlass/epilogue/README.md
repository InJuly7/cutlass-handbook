# 尾处理表达式

先区分输入来源和计算节点, 再把节点装配成参数树.

- [ ] [cute::tuple · 组合不同类型的参数](tuple.cpp)
  - `cute::tuple` 按位置存放异构数据, 可以用 get 访问某一项.
  - 元组中的两项分别是整数和浮点数.
  - 先修 [get.cpp](../../cute/layout/get.cpp)

- [ ] [sm90_get_smem_store_op_for_accumulator · 根据输出主序和 tile 选择 STSM 写回类型](sm90_get_smem_store_op_for_accumulator.cpp)
  - `sm90_get_smem_store_op_for_accumulator` 根据输出主序和 tile 选择 STSM 写回类型
  - 16 位元素根据连续轴和 tile 列数选择普通或转置 STSM，32 位元素选择自动向量化写回。
  - 先修 [stsm.cu](../../cute/gmma/stsm.cu), [stsm_x2.cu](../../cute/gmma/stsm_x2.cu), [stsm_transpose_x4.cu](../../cute/gmma/stsm_transpose_x4.cu), [stsm_transpose_x2.cu](../../cute/gmma/stsm_transpose_x2.cu), [auto_vector.cpp](../../cute/algorithm/auto_vector.cpp), [shape.cpp](../../cute/layout/shape.cpp), [stride_type.cpp](../../cute/layout/stride_type.cpp), [half_t.cpp](../numeric/half_t.cpp)
