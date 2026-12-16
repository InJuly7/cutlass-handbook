# 从逻辑坐标到物理地址

先学 shape (各轴长度) 和 stride (沿该轴走一步的元素偏移). 转置交换步长, padding 留空位, swizzle 重排地址.

- [ ] [交换步长得到转置视图](transpose.cpp)
  - make_shape 给出各轴长度, make_layout 用 GenRowMajor 或 GenColMajor 确定连续轴
  - make_tensor 复用同一块内存, 验证写入别名
  - 先修 无 · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L708-L713)

- [ ] [行尾补一格要分配多少空间?](padding.cpp)
  - make_stride(5,1) 让 3x4 矩阵每行起点相隔 5 个元素
  - size 为 12, cosize 为 14, 最后一行末尾无需再留空位
  - 先修 [transpose.cpp](transpose.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_swizzle_preview/cute_swizzle_preview.cu#L176-L178) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L494-L499) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L112-L113)

- [ ] [用 XOR 重排共享内存地址](swizzle.cpp)
  - composition 先算布局再变换偏移
  - Swizzle<2,0,2> 把行号异或到列号, 验证映射无碰撞
  - 先修 [padding.cpp](padding.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L715-L718)
