# 分块与尾部保护

把向量复制的线程块缩成 4 个元素, 在 CPU 上依次模拟两个线程.

- [ ] [只复制最后一个 tile 的有效元素](tail.cpp)
  - tiled_divide 和 local_partition 让线程 t 负责 t 与 t+2
  - 坐标张量生成谓词, copy_if 保持越界位置的哨兵值
  - 先修 [transpose.cpp](../layout/transpose.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy.cu#L12-L43) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy.cu#L54-L70)
