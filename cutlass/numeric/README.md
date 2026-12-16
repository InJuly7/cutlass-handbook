# 固定长度数组和类型转换

先区分元素的数值转换和地址空间标记. 后者不会搬运数据.

- [ ] [Array / NumericArrayConverter / make_rmem_ptr · 批量转换元素类型](numeric_array_converter.cu)
  - `Array` 固定长度的同类型元素容器
  - `NumericArrayConverter` 将固定数量的源元素转换为指定目标类型
  - `make_rmem_ptr` 为已有指针附加寄存器空间标记
  - NumericArrayConverter 成批转换 cutlass::Array
  - make_rmem_ptr 给转换后的数组加寄存器标签, 视图不能超过数组寿命
  - 先修 [make_gmem_ptr.cpp](../../cute/tensor/make_gmem_ptr.cpp)
