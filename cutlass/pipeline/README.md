# Hopper 的生产者与消费者

先算每个槽的字节数, 再看环形游标与事务完成条件. TMA 示例把 Lei Mao 的单播缩成一个线程和一块矩阵, 无需选举发起线程.

- [ ] [TMA 一次到达应登记多少字节](bytes.cpp)
  - tile_to_shape 扩展 GMMA 的 K 连续布局, 第三维是 stage
  - cosize 预留全部槽位, 单次事务只统计当前槽 A 和 B
  - 先修 [swizzle.cpp](../../cute/layout/swizzle.cpp) · [源码 1](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/sm90_gemm_multistage.cu#L365-L377) [源码 2](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/sm90_gemm_multistage.cu#L157-L162) [源码 3](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/sm90_gemm_multistage.cu#L192-L202)

- [ ] [环形缓冲的槽位和相位](state.cu)
  - PipelineState 的 index 循环复用, phase 每圈翻转
  - 读写游标独立递增, 改变游标本身不会等待 barrier
  - 先修 [bytes.cpp](bytes.cpp) · [源码 1](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/sm90_gemm_multistage.cu#L241-L271)

- [ ] [把线性组合写成嵌套 EVT](evt.cu)
  - Sm90AccFetch 与标量广播组成乘法子树
  - Sm90SrcFetch 读取 C, 根节点按 beta,C,子树,操作参数的顺序初始化
  - 先修 [state.cu](state.cu) · [源码 1](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L547-L578)

- [ ] [SM90 用 TMA 往返复制一块矩阵](tma.cu)
  - 用 int 表示列步长, 避免 CuTe 把 32x8 合并成一维. SW128 下连续轴是 32 个 float (128 字节)
  - make_tma_copy 绑定 make_gmem_ptr 标记的全局地址与 tile_to_shape 生成的共享布局. get_tma_tensor 提供坐标, get_slice(0) 负责单播分片
  - ClusterTransactionBarrier 按字节等待 load. store 用 tma_store_arrive 提交并用 tma_store_wait<0> 等待读完共享内存
  - 先修 [bytes.cpp](bytes.cpp), [tiled_copy.cpp](../../cute/algorithm/tiled_copy.cpp) · [源码 1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L182-L191) [源码 2](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L209-L212) [源码 3](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L221-L226) [源码 4](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L92-L96) [源码 5](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L108-L113) [源码 6](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L128-L137) [源码 7](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L148-L152) [源码 8](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L160-L164)
