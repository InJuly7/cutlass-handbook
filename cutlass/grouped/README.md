# TensorRT-LLM 的变长矩阵组

groupGemm.cu 把每组形状、指针和步长整理成数组, 一次提交多组矩阵乘. 先检查对齐要求, 再运行两个不同尺寸的任务.

- [ ] [检查每组的主维步长](strides.cpp)
  - RowMajor::packed 和 ColumnMajor::packed 从物理形状计算步长
  - 半精度每次访问 8 个元素, 区分 K 和 N 各自的对齐限制
  - 先修 [segment.cpp](../scatter/segment.cpp) · [源码 1](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/groupGemm.cu#L189-L205)

- [ ] [一次启动两个不同尺寸的 GEMM](grouped.cu)
  - DefaultGemmGrouped 指定 SM80 TensorOp 和设备端调度
  - sufficient 按组估算 CTA 数量, Arguments 绑定每组的设备指针和步长数组
  - initialize 后调用 run, 分组检查结果
  - 先修 [strides.cpp](strides.cpp), [basic.cu](../gemm/basic.cu) · [源码 1](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/groupGemm.cu#L146-L172) [源码 2](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/groupGemm.cu#L187-L205) [源码 3](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/groupGemm.cu#L223-L247)
