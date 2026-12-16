# 把 GEMM 分到线程

cute-gemm 的 simple 版本直接划分矩阵, multi-stage 版本还要让搬运指令和 MMA 共用寄存器片段.

- [ ] [沿 K 保留归约循环](k_tiles.cpp)
  - local_tile 固定 M 块并用 _ 保留 K 块
  - 区分块内 k 和块编号, 检查两块交界
  - 先修 [transpose.cpp](../layout/transpose.cpp) · [源码 1](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-simple.cu#L15-L32)

- [ ] [从 SM80 指令推导每个 lane 的输出](mma.cpp)
  - MMA_Traits 取得 M,N,K, make_tiled_mma 用一个 warp 覆盖 16x8
  - partition_C 和 partition_fragment_C 分别给出共享视图和私有存储
  - 先修 [k_tiles.cpp](k_tiles.cpp) · [源码 1](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L244-L263) [源码 2](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-simple.cu#L25-L39)

- [ ] [用 LDSM 的复制视图解释 A 片段](retile.cpp)
  - make_tiled_copy_A 从 MMA 反推加载分工
  - retile_D 只改变索引方式, 不发起共享内存加载
  - 先修 [mma.cpp](mma.cpp) · [源码 1](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L70-L88) [源码 2](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L275-L282)
