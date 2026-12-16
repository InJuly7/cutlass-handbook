# DeepGEMM 的 SM90 FP8 路径

从 FP8MMASelector 跟到 wgmma. 先看指令要几个输出寄存器, 再看共享内存描述符如何记录输入位置. 不执行异步指令.

- [ ] [从 N 推导每线程的 FP32 累加器](fp8.cpp)
  - MMA 的 CRegisters 是每线程的输出数组, 64*N 个元素分给 128 个线程
  - make_index_sequence 把数组下标展开成 fma 所需的独立引用
  - 先修 [mma.cpp](../atom/mma.cpp) · [源码 1](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/mma/sm90.cuh#L13-L45) [源码 2](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh#L297-L311)

- [ ] [解读 K 连续的共享内存描述符](descriptor.cpp)
  - GmmaDescriptor 的起点和步长以 16 字节为单位
  - B128 布局下 8 行 FP8 数据共 1024 字节, 编码步长为 64
  - 先修 [fp8.cpp](fp8.cpp), [bytes.cpp](../../cutlass/pipeline/bytes.cpp) · [源码 1](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/mma/sm90.cuh#L194-L209) [源码 2](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/mma/sm90.cuh#L245-L259)
