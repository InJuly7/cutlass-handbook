# 分块与尾部保护

先用两个线程模拟一维尾块, 再把同一套坐标检查扩展到转置的行和列. 两个实验都在 CPU 上运行.

- [ ] [只复制最后一个 tile 的有效元素](tail.cpp)
  - tiled_divide 和 local_partition 让线程 t 负责 t 与 t+2
  - make_identity_tensor 提供元素坐标, get<0> 取出下标生成谓词, copy_if 保持越界位置的哨兵值
  - 先修 [transpose.cpp](../layout/transpose.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy.cu#L60-L63) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy.cu#L13-L19) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy.cu#L33-L42)

- [ ] [转置时如何保护右下角的残块?](transpose_tile.cpp)
  - 同一输出缓冲区用列主序 (M,N) 写入, 再按行主序 (N,M) 读出
  - local_partition 对齐数据和坐标, 两次 copy_if 用相同的行列谓词保护读写
  - 先修 [transpose.cpp](../layout/transpose.cpp), [tail.cpp](tail.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L82-L89) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L21-L26) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L48-L55) [源码 4](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L59-L60)
