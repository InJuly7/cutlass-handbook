# 把 tile 搬进寄存器再计算

先分清线程数和值数, 再沿 K 累加并控制边界写回. 最后一例在设备上用两组 cp.async 演示提交与等待.

- [ ] [每个线程复制两个元素](tiled_copy.cpp)
  - make_tiled_copy 分别描述线程网格和每线程的值布局
  - partition_S 与 partition_D 配对, make_fragment_like 分配临时片段
  - 先修 [tail.cpp](../copy/tail.cpp) · [源码 1](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/tiled_copy.cu#L101-L120) [源码 2](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/tiled_copy.cu#L196-L210) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L17-L22)

- [ ] [一次搬 4 个 float 时怎样检查尾部?](vector_mask.cpp)
  - Copy_Atom 用 AlignedArray 和 UniversalCopy 把连续 4 个 float 组成对齐的 128 位访问
  - partition_S 同步切分坐标和数据. 长度须为 4 的倍数, copy_if 每组只检查首坐标
  - 先修 [tiled_copy.cpp](tiled_copy.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L56-L64) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L93-L98) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L38-L46)

- [ ] [验证 CuTe 的 B(N,K) 和写回公式](sgemm.cpp)
  - gemm 对 A 与 B 的第二维做内积, 累加到已清零的片段
  - axpby 计算 alpha * acc + beta * C, 用非零 beta 检查旧值
  - 先修 [k_tiles.cpp](../atom/k_tiles.cpp), [tiled_copy.cpp](tiled_copy.cpp) · [源码 1](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/sgemm_1.cu#L210-L244) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L292-L294) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L306-L307)

- [ ] [用一个 CTA 坐标同时切出 A, B, C](project.cpp)
  - make_coord 固定块号, select 从 (M,N,K) 提取矩阵形状. Step 用 X 跳过与矩阵无关的轴
  - local_tile 固定输出块, 保留两个 K 块. clear 只做一次, 两次 gemm 累加到同一片段
  - 先修 [sgemm.cpp](sgemm.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L63-L72) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L99-L101) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L107-L109)

- [ ] [输入越界补零, 输出越界保留原值](bounds.cpp)
  - 步长 (1,0) 让同一行共享谓词. clear 后用 copy_if 跳过无效行, K 尾部另做判断
  - axpby 的第五个参数控制写回, 无效的 C 坐标保持哨兵值
  - 先修 [project.cpp](project.cpp), [tail.cpp](../copy/tail.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L182-L189) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L242-L243) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L256-L261) [源码 4](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L309-L311)

- [ ] [SM80 提交两组复制, 先消费第一组](async_copy.cu)
  - SM80_CP_ASYNC_CACHEALWAYS 从全局内存异步搬到共享内存, cp_async_fence 按线程提交一组
  - cp_async_wait<1> 允许最近一组未完成, cp_async_wait<0> 排空. 读取相邻线程的数据前还要块同步
  - 先修 [vector_mask.cpp](vector_mask.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma_sm80_pipeline.cu#L278-L281) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L1391-L1391) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L1435-L1436)
