# Flux 的 GEMM 与 ReduceScatter

Flux 在尾处理里广播偏置, 再调整输出 tile 的处理顺序以配合通信. 以下只复现单进程的地址和调度, 不启动跨卡通信.

- [ ] [C 广播而 D 不广播](bias.cpp)
  - make_cute_packed_stride 生成连续的 D(M,N,L) 步长
  - C 的 M 和 L 步长为零, 所有行共享长度为 N 的偏置
  - 先修 [transpose.cpp](../../cute/layout/transpose.cpp), [builder.cu](../gemm/builder.cu) · [源码 1](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/gemm_v3_reduce_scatter.hpp#L300-L341)

- [ ] [按通信分段重排 CTA 的访问顺序](segment.cpp)
  - GemmCoord 区分 tile 网格和实际矩阵形状
  - 段内先沿 M 再沿 N 遍历, 交换两个等长段后验证覆盖性
  - 先修 [bias.cpp](bias.cpp) · [源码 1](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/gemm_rs/tile_scheduler/threadblock_swizzle_pcie.hpp#L83-L111)
