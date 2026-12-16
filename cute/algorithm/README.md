# 把 tile 搬进寄存器再计算

NVIDIA 教程先拆线程和值布局, 再用 gemm 完成归约, 最后把累加器写回输出. 这里用普通标量验证同一坐标约定.

- [ ] [每个线程复制两个元素](tiled_copy.cpp)
  - make_tiled_copy 分别描述线程网格和每线程的值布局
  - partition_S 与 partition_D 配对, make_fragment_like 分配临时片段
  - 先修 [tail.cpp](../copy/tail.cpp), [retile.cpp](../atom/retile.cpp) · [源码 1](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/tiled_copy.cu#L101-L120) [源码 2](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/tiled_copy.cu#L196-L210)

- [ ] [验证 CuTe 的 B(N,K) 和写回公式](sgemm.cpp)
  - gemm 对 A 与 B 的第二维做内积, 累加到已清零的片段
  - axpby 计算 alpha * acc + beta * C, 用非零 beta 检查旧值
  - 先修 [k_tiles.cpp](../atom/k_tiles.cpp), [tiled_copy.cpp](tiled_copy.cpp) · [源码 1](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/cute/tutorial/sgemm_1.cu#L210-L244)
