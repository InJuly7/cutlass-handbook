# 把 GEMM 分到线程

先用 local_tile 找到当前 K 块. 再对照 Lei Mao 的 MMA 预览与基准, 从一个 warp 的输出位置推到每个 lane 持有的寄存器.

- [ ] [沿 K 保留归约循环](k_tiles.cpp)
  - local_tile 固定 M 块并用 _ 保留 K 块
  - 区分块内 k 和块编号, 检查两块交界
  - 先修 [transpose.cpp](../layout/transpose.cpp) · [源码 1](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-simple.cu#L15-L32) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L89-L91)

- [ ] [从 SM80 指令推导每个 lane 的输出](mma.cpp)
  - MMA_Traits 取得 M,N,K, make_tiled_mma 用一个 warp 覆盖 16x8
  - partition_C 和 partition_fragment_C 分别给出共享视图和私有存储
  - 先修 [k_tiles.cpp](k_tiles.cpp) · [源码 1](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L244-L263) [源码 2](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-simple.cu#L25-L39) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L74-L76) [源码 4](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L99-L104) [源码 5](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L141-L148)

- [ ] [用 LDSM 的复制视图解释 A 片段](retile.cpp)
  - make_tiled_copy_A 从 MMA 反推加载分工
  - retile_D 只改变索引方式, 不发起共享内存加载
  - 先修 [mma.cpp](mma.cpp) · [源码 1](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L70-L88) [源码 2](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L275-L282) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma_sm80_pipeline.cu#L211-L214) [源码 4](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L450-L455)

- [ ] [为什么每个 lane 输出 4 个 half 却只传 2 个寄存器?](registers.cpp)
  - SM80 的 16x8x16 FP16 MMA 用 ARegisters 和 BRegisters 表示每个 lane 打包的输入
  - CRegisters 与 DRegisters 各用两个 32 位字, 对照 fma 参数顺序核算整个 warp 的元素数
  - 先修 [mma.cpp](mma.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_mma_benchmark/cute_mma_benchmark_sm80.cu#L24-L27) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_mma_benchmark/cute_mma_benchmark_sm80.cu#L54-L60)
