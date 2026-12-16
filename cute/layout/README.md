# 从逻辑坐标到物理地址

Lei Mao 的转置让两个视图共享存储. 先算地址, 再看线程如何分工.

- [ ] [交换步长得到转置视图](transpose.cpp)
  - make_layout 指定行和列各走多少元素
  - make_tensor 复用同一块内存, 验证写入别名
  - 先修 无 · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L704-L717)

- [ ] [用 XOR 重排共享内存地址](swizzle.cpp)
  - composition 先算布局再变换偏移
  - Swizzle<2,0,2> 把行号异或到列号, 验证映射无碰撞
  - 先修 [transpose.cpp](transpose.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L708-L721)
