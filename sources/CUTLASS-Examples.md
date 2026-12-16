# [CUTLASS-Examples](https://github.com/leimao/CUTLASS-Examples/tree/359b33ac07a80697e2fafada3b0e06ad54f681aa)

扫描 71 个源码文件, 其中 41 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

## [源码摘录与许可](notices/CUTLASS-Examples.txt)

按学习顺序列出手册里的对应实验. 点击标题打开独立 demo, 展开查看原始调用. 同一接口的多个用法分别列出.

### [交换步长得到转置视图](../cute/layout/transpose.cpp)

先修 无 · [主题](../cute/layout/README.md)

- make_shape 给出各轴长度, make_layout 用 GenRowMajor 或 GenColMajor 确定连续轴
- make_tensor 复用同一块内存, 验证写入别名

<details><summary>查看 1 段上游代码</summary>

[cute_matrix_transpose_shared_memory.cu:L708-L713](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L708-L713)

```cpp
auto const shared_memory_layout_src{cute::make_layout(
    block_shape, cute::GenRowMajor{})}; // (bM, bN) : (bN, 1)
auto const shared_memory_layout_dst{cute::make_layout(
    block_shape_transposed, cute::GenRowMajor{})}; // (bN, bM) : (bM, 1)
auto const shared_memory_layout_dst_transposed{cute::make_layout(
    block_shape, cute::GenColMajor{})}; // (bM, bN) : (1, bM)
```

</details>

### [行尾补一格要分配多少空间?](../cute/layout/padding.cpp)

先修 [cute.layout.transpose](../cute/layout/transpose.cpp) · [主题](../cute/layout/README.md)

- make_stride(5,1) 让 3x4 矩阵每行起点相隔 5 个元素
- size 为 12, cosize 为 14, 最后一行末尾无需再留空位

<details><summary>查看 3 段上游代码</summary>

[cute_swizzle_preview.cu:L176-L178](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_swizzle_preview/cute_swizzle_preview.cu#L176-L178)

```cpp
auto shape{cute::make_shape(m, n)};
auto stride{cute::make_stride(stride_m, stride_n)};
auto layout{cute::make_layout(shape, stride)};
```

[cute_matrix_transpose_shared_memory.cu:L494-L499](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L494-L499)

```cpp
auto const shared_memory_layout_src{cute::make_layout(
    block_shape, cute::GenRowMajor{})}; // (bM, bN) : (bN, 1)
auto const shared_memory_layout_src_padded{cute::make_layout(
    block_shape,
    cute::make_stride(TILE_SIZE_X_PADDED{},
                      cute::Int<1>{}))}; // (bM, bN) : (bN + 1, 1)
```

[cute_general_matrix_multiplication.cuh:L112-L113](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L112-L113)

```cpp
__shared__ TA smem_A[cute::cosize_v<ASmemLayout>];
__shared__ TB smem_B[cute::cosize_v<BSmemLayout>];
```

</details>

### [用 XOR 重排共享内存地址](../cute/layout/swizzle.cpp)

先修 [cute.layout.padding](../cute/layout/padding.cpp) · [主题](../cute/layout/README.md)

- composition 先算布局再变换偏移
- Swizzle<2,0,2> 把行号异或到列号, 验证映射无碰撞

<details><summary>查看 1 段上游代码</summary>

[cute_matrix_transpose_shared_memory.cu:L715-L718](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L715-L718)

```cpp
auto const swizzle_src{
    cute::Swizzle<NUM_MASK_BITS, NUM_BASE_BITS, NUM_SHIFT_BITS>{}};
auto const shared_memory_layout_swizzled_src{
    cute::composition(swizzle_src, shared_memory_layout_src)};
```

</details>

### [只复制最后一个 tile 的有效元素](../cute/copy/tail.cpp)

先修 [cute.layout.transpose](../cute/layout/transpose.cpp) · [主题](../cute/copy/README.md)

- tiled_divide 和 local_partition 让线程 t 负责 t 与 t+2
- make_identity_tensor 提供元素坐标, get<0> 取出下标生成谓词, copy_if 保持越界位置的哨兵值

<details><summary>查看 3 段上游代码</summary>

[cute_vector_copy.cu:L60-L63](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy.cu#L60-L63)

```cpp
constexpr auto block_shape{cute::make_shape(TileSizeX{})};

auto const tiled_tensor_src{cute::tiled_divide(tensor_src, block_shape)};
auto const tiled_tensor_dst{cute::tiled_divide(tensor_dst, block_shape)};
```

[cute_vector_copy.cu:L13-L19](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy.cu#L13-L19)

```cpp
auto global_tile_src{tensor_src(cute::make_coord(cute::_), blockIdx.x)};
auto global_tile_dst{tensor_dst(cute::make_coord(cute::_), blockIdx.x)};

auto thread_global_tile_src{
    cute::local_partition(global_tile_src, ThreadLayout{}, threadIdx.x)};
auto thread_global_tile_dst{
    cute::local_partition(global_tile_dst, ThreadLayout{}, threadIdx.x)};
```

[cute_vector_copy.cu:L33-L42](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy.cu#L33-L42)

```cpp
for (unsigned int i{0}; i < cute::size(predicator); ++i)
{
    auto const thread_identity{thread_identity_tensor(i)};
    bool const is_in_bound{
        cute::get<0>(thread_identity) + blockIdx.x * tile_size < size};
    predicator(i) = is_in_bound;
}

cute::copy_if(predicator, thread_global_tile_src, fragment);
cute::copy_if(predicator, fragment, thread_global_tile_dst);
```

</details>

### [转置时如何保护右下角的残块?](../cute/copy/transpose_tile.cpp)

先修 [cute.layout.transpose](../cute/layout/transpose.cpp), [cute.copy.tail](../cute/copy/tail.cpp) · [主题](../cute/copy/README.md)

- 同一输出缓冲区用列主序 (M,N) 写入, 再按行主序 (N,M) 读出
- local_partition 对齐数据和坐标, 两次 copy_if 用相同的行列谓词保护读写

<details><summary>查看 4 段上游代码</summary>

[cute_matrix_transpose_naive.cu:L82-L89](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L82-L89)

```cpp
auto const global_memory_layout_src{cute::make_layout(
    tensor_shape, cute::GenRowMajor{})}; // (M, N) : (N, 1)
// Output matrix: row-major N x M matrix.
auto const global_memory_layout_dst{cute::make_layout(
    tensor_shape_transposed, cute::GenRowMajor{})}; // (N, M) : (M, 1)
// Same output matrix, but different view: column-major M x N matrix.
auto const global_memory_layout_dst_transposed{cute::make_layout(
    tensor_shape, cute::GenColMajor{})}; // (M, N) : (1, M)
```

[cute_matrix_transpose_naive.cu:L21-L26](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L21-L26)

```cpp
auto thread_global_tile_src{cute::local_partition(
    global_tile_src, ThreadLayout{},
    threadIdx.x)}; // (ThreadValueSizeY, ThreadValueSizeX)
auto thread_global_tile_dst_transposed{cute::local_partition(
    global_tile_dst_transposed, ThreadLayout{},
    threadIdx.x)}; // (ThreadValueSizeY, ThreadValueSizeX)
```

[cute_matrix_transpose_naive.cu:L48-L55](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L48-L55)

```cpp
auto const thread_identity{thread_identity_tensor(i, j)};
bool const is_row_in_bound{cute::get<0>(thread_identity) +
                               blockIdx.y * global_tile_rows <
                           num_max_rows};
bool const is_column_in_bound{cute::get<1>(thread_identity) +
                                  blockIdx.x * global_tile_columns <
                              num_max_columns};
predicator(i, j) = is_row_in_bound && is_column_in_bound;
```

[cute_matrix_transpose_naive.cu:L59-L60](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L59-L60)

```cpp
cute::copy_if(predicator, thread_global_tile_src, fragment);
cute::copy_if(predicator, fragment, thread_global_tile_dst_transposed);
```

</details>

### [沿 K 保留归约循环](../cute/atom/k_tiles.cpp)

先修 [cute.layout.transpose](../cute/layout/transpose.cpp) · [主题](../cute/atom/README.md)

- local_tile 固定 M 块并用 _ 保留 K 块
- 区分块内 k 和块编号, 检查两块交界

<details><summary>查看 1 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L89-L91](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L89-L91)

```cpp
cute::local_tile(global_full_tensor_A, cta_tiler, cta_coord,
                 cute::Step<cute::Int<1>, cute::X,
                            cute::Int<1>>{})}; // (BLK_M, BLK_K, k)
```

</details>

### [从 SM80 指令推导每个 lane 的输出](../cute/atom/mma.cpp)

先修 [cute.atom.k_tiles](../cute/atom/k_tiles.cpp) · [主题](../cute/atom/README.md)

- MMA_Traits 取得 M,N,K, make_tiled_mma 用一个 warp 覆盖 16x8
- partition_C 和 partition_fragment_C 分别给出共享视图和私有存储

<details><summary>查看 3 段上游代码</summary>

[cute_tiled_mma_preview.cu:L74-L76](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L74-L76)

```cpp
using MmaTraits = cute::MMA_Traits<cute::SM80_16x8x16_F16F16F16F16_TN>;
using MmaAtomShape = MmaTraits::Shape_MNK;
auto const mma_atom = cute::MMA_Atom<MmaTraits>{};
```

[cute_tiled_mma_preview.cu:L99-L104](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L99-L104)

```cpp
auto mma_tile{cute::make_tile(cute::Int<MMA_TILE_M>{},
                              cute::Int<MMA_TILE_N>{},
                              cute::Int<MMA_TILE_K>{})};
auto tiled_mma{cute::make_tiled_mma(mma_atom, mma_layout, mma_tile)};

constexpr auto NUM_THREADS{cute::size(tiled_mma)};
```

[cute_tiled_mma_preview.cu:L141-L148](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tiled_mma_preview/cute_tiled_mma_preview.cu#L141-L148)

```cpp
auto thread_mma{tiled_mma.get_slice(THREAD_IDX)};
// Register tensors used for MMA.
auto thread_layout_C_register_tensor_A{
    thread_mma.partition_fragment_A(smem_tensor_A)}; // (MMA, MMA_M, MMA_K)
auto thread_layout_C_register_tensor_B{
    thread_mma.partition_fragment_B(smem_tensor_B)}; // (MMA, MMA_N, MMA_K)
auto thread_layout_C_register_tensor_C{
    thread_mma.partition_fragment_C(smem_tensor_C)}; // (MMA, MMA_M, MMA_N)
```

</details>

### [用 LDSM 的复制视图解释 A 片段](../cute/atom/retile.cpp)

先修 [cute.atom.mma](../cute/atom/mma.cpp) · [主题](../cute/atom/README.md)

- make_tiled_copy_A 从 MMA 反推加载分工
- retile_D 只改变索引方式, 不发起共享内存加载

<details><summary>查看 2 段上游代码</summary>

[cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma_sm80_pipeline.cu:L211-L214](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma_sm80_pipeline.cu#L211-L214)

```cpp
auto smem_tiled_copy_A{cute::make_tiled_copy_A(
    cute::Copy_Atom<cute::SM75_U16x8_LDSM_T, TA>{}, tiled_mma)};
auto smem_tiled_copy_B{cute::make_tiled_copy_B(
    cute::Copy_Atom<cute::SM75_U16x8_LDSM_T, TB>{}, tiled_mma)};
```

[cute_general_matrix_multiplication.cuh:L450-L455](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L450-L455)

```cpp
auto thread_smem_copy_A{smem_tiled_copy_A.get_slice(threadIdx.x)};
auto thread_layout_C_smem_tensor_A{
    thread_smem_copy_A.partition_S(smem_tensor_A)}; // (CPY, CPY_M, CPY_K)
auto thread_layout_C_register_tensor_A_copy_view{
    thread_smem_copy_A.retile_D(
        thread_layout_C_register_tensor_A)}; // (CPY, CPY_M, CPY_K)
```

</details>

### [为什么每个 lane 输出 4 个 half 却只传 2 个寄存器?](../cute/atom/registers.cpp)

先修 [cute.atom.mma](../cute/atom/mma.cpp) · [主题](../cute/atom/README.md)

- SM80 的 16x8x16 FP16 MMA 用 ARegisters 和 BRegisters 表示每个 lane 打包的输入
- CRegisters 与 DRegisters 各用两个 32 位字, 对照 fma 参数顺序核算整个 warp 的元素数

<details><summary>查看 2 段上游代码</summary>

[cute_mma_benchmark_sm80.cu:L24-L27](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_mma_benchmark/cute_mma_benchmark_sm80.cu#L24-L27)

```cpp
typename MMA::DRegisters d{};
typename MMA::ARegisters a{};
typename MMA::BRegisters b{};
typename MMA::CRegisters c{};
```

[cute_mma_benchmark_sm80.cu:L54-L60](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_mma_benchmark/cute_mma_benchmark_sm80.cu#L54-L60)

```cpp
else if constexpr (D_SIZE == 2 && A_SIZE == 4 && B_SIZE == 2 &&
                   C_SIZE == 2)
{
    // Pattern: SM80_16x8x16_F16F16F16F16_TN
    MMA::fma(d[0], d[1], a[0], a[1], a[2], a[3], b[0], b[1], c[0],
             c[1]);
}
```

</details>

### [每个线程复制两个元素](../cute/algorithm/tiled_copy.cpp)

先修 [cute.copy.tail](../cute/copy/tail.cpp) · [主题](../cute/algorithm/README.md)

- make_tiled_copy 分别描述线程网格和每线程的值布局
- partition_S 与 partition_D 配对, make_fragment_like 分配临时片段

<details><summary>查看 1 段上游代码</summary>

[cute_vector_copy_vectorized.cu:L17-L22](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L17-L22)

```cpp
auto thread_copy{tiled_copy.get_thread_slice(threadIdx.x)};

auto thread_tile_src{thread_copy.partition_S(
    global_tile_src)}; // (CopyAtomShape, NumCopyTile)
auto thread_tile_dst{thread_copy.partition_D(
    global_tile_dst)}; // (CopyAtomShape, NumCopyTile)
```

</details>

### [一次搬 4 个 float 时怎样检查尾部?](../cute/algorithm/vector_mask.cpp)

先修 [cute.algorithm.tiled_copy](../cute/algorithm/tiled_copy.cpp) · [主题](../cute/algorithm/README.md)

- Copy_Atom 用 AlignedArray 和 UniversalCopy 把连续 4 个 float 组成对齐的 128 位访问
- partition_S 同步切分坐标和数据. 长度须为 4 的倍数, copy_if 每组只检查首坐标

<details><summary>查看 3 段上游代码</summary>

[cute_vector_copy_vectorized.cu:L56-L64](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L56-L64)

```cpp
using VectorType = cute::uint128_t;
CUTE_STATIC_ASSERT(sizeof(VectorType) % sizeof(T) == 0,
                   "sizeof(VectorType) must be a multiple of sizeof(T)");
constexpr unsigned int NUM_VECTOR_ELEMENTS{sizeof(VectorType) / sizeof(T)};

if (size % NUM_VECTOR_ELEMENTS != 0)
{
    return cudaErrorInvalidValue;
}
```

[cute_vector_copy_vectorized.cu:L93-L98](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L93-L98)

```cpp
using AccessType = cutlass::AlignedArray<T, cute::size(vector_layout)>;
// A copy atom corresponds to one hardware memory access.
using CopyAtom = cute::Copy_Atom<cute::UniversalCopy<AccessType>, T>;
// Construct tiled copy, a tiling of copy atoms.
auto tiled_copy{
    cute::make_tiled_copy(CopyAtom{}, thread_layout, vector_layout)};
```

[cute_vector_copy_vectorized.cu:L38-L46](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_vector_copy/cute_vector_copy_vectorized.cu#L38-L46)

```cpp
    auto const thread_identity{thread_identity_tensor_src(0, i)};
    bool const is_in_bound{cute::get<0>(thread_identity) +
                               blockIdx.x * cute::size(global_tile_src) <
                           size};
    predicator(i) = is_in_bound;
}

cute::copy_if(tiled_copy, predicator, thread_tile_src, fragment);
cute::copy_if(tiled_copy, predicator, fragment, thread_tile_dst);
```

</details>

### [验证 CuTe 的 B(N,K) 和写回公式](../cute/algorithm/sgemm.cpp)

先修 [cute.atom.k_tiles](../cute/atom/k_tiles.cpp), [cute.algorithm.tiled_copy](../cute/algorithm/tiled_copy.cpp) · [主题](../cute/algorithm/README.md)

- gemm 对 A 与 B 的第二维做内积, 累加到已清零的片段
- axpby 计算 alpha * acc + beta * C, 用非零 beta 检查旧值

<details><summary>查看 2 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L292-L294](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L292-L294)

```cpp
cute::gemm(tiled_mma, thread_layout_C_smem_tensor_A,
           thread_layout_C_smem_tensor_B,
           thread_layout_C_register_tensor_C); // (BLK_M / THR_M, BLK_N
```

[cute_general_matrix_multiplication.cuh:L306-L307](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L306-L307)

```cpp
cute::axpby(alpha, thread_layout_C_register_tensor_C, beta,
            thread_layout_C_global_block_tensor_C);
```

</details>

### [用一个 CTA 坐标同时切出 A, B, C](../cute/algorithm/project.cpp)

先修 [cute.algorithm.sgemm](../cute/algorithm/sgemm.cpp) · [主题](../cute/algorithm/README.md)

- make_coord 固定块号, select 从 (M,N,K) 提取矩阵形状. Step 用 X 跳过与矩阵无关的轴
- local_tile 固定输出块, 保留两个 K 块. clear 只做一次, 两次 gemm 累加到同一片段

<details><summary>查看 3 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L63-L72](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L63-L72)

```cpp
auto global_full_tensor_A{cute::make_tensor(cute::make_gmem_ptr(A),
                                            cute::select<0, 2>(shape_MNK),
                                            stride_A)}; // (M, K)
auto global_full_tensor_B{cute::make_tensor(cute::make_gmem_ptr(B),
                                            cute::select<1, 2>(shape_MNK),
                                            stride_B)}; // (N, K)
// C is always (M, N) column-major.
auto global_full_tensor_C{cute::make_tensor(cute::make_gmem_ptr(C),
                                            cute::select<0, 1>(shape_MNK),
                                            stride_C)}; // (M, N)
```

[cute_general_matrix_multiplication.cuh:L99-L101](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L99-L101)

```cpp
cute::local_tile(global_full_tensor_B, cta_tiler, cta_coord,
                 cute::Step<cute::X, cute::Int<1>,
                            cute::Int<1>>{})}; // (BLK_N, BLK_K, k)
```

[cute_general_matrix_multiplication.cuh:L107-L109](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L107-L109)

```cpp
auto global_block_tensor_C{cute::local_tile(
    global_full_tensor_C, cta_tiler, cta_coord,
    cute::Step<cute::Int<1>, cute::Int<1>, cute::X>{})}; // (BLK_M, BLK_N)
```

</details>

### [输入越界补零, 输出越界保留原值](../cute/algorithm/bounds.cpp)

先修 [cute.algorithm.project](../cute/algorithm/project.cpp), [cute.copy.tail](../cute/copy/tail.cpp) · [主题](../cute/algorithm/README.md)

- 步长 (1,0) 让同一行共享谓词. clear 后用 copy_if 跳过无效行, K 尾部另做判断
- axpby 的第五个参数控制写回, 无效的 C 坐标保持哨兵值

<details><summary>查看 4 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L182-L189](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L182-L189)

```cpp
auto thread_layout_A_predicate_tensor_A{cute::make_tensor<bool>(
    cute::make_shape(cute::size<1>(thread_layout_A_identity_tensor_A),
                     cute::size<2>(thread_layout_A_identity_tensor_A)),
    cute::make_stride(cute::Int<1>{}, cute::Int<0>{}))};
auto thread_layout_B_predicate_tensor_B{cute::make_tensor<bool>(
    cute::make_shape(cute::size<1>(thread_layout_B_identity_tensor_B),
                     cute::size<2>(thread_layout_B_identity_tensor_B)),
    cute::make_stride(cute::Int<1>{}, cute::Int<0>{}))};
```

[cute_general_matrix_multiplication.cuh:L242-L243](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L242-L243)

```cpp
cute::clear(thread_layout_A_smem_tensor_A);
cute::clear(thread_layout_B_smem_tensor_B);
```

[cute_general_matrix_multiplication.cuh:L256-L261](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L256-L261)

```cpp
cute::copy_if(gmem_tiled_copy_A,
              thread_layout_A_predicate_tensor_A,
              thread_layout_A_global_block_tensor_A(
                  cute::_, cute::_, copy_k_idx, tile_idx_k),
              thread_layout_A_smem_tensor_A(cute::_, cute::_,
                                            copy_k_idx));
```

[cute_general_matrix_multiplication.cuh:L309-L311](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L309-L311)

```cpp
cute::axpby(alpha, thread_layout_C_register_tensor_C, beta,
            thread_layout_C_global_block_tensor_C,
            thread_layout_C_predicate_tensor_C);
```

</details>

### [SM80 提交两组复制, 先消费第一组](../cute/algorithm/async_copy.cu)

先修 [cute.algorithm.vector_mask](../cute/algorithm/vector_mask.cpp) · [主题](../cute/algorithm/README.md)

- SM80_CP_ASYNC_CACHEALWAYS 从全局内存异步搬到共享内存, cp_async_fence 按线程提交一组
- cp_async_wait<1> 允许最近一组未完成, cp_async_wait<0> 排空. 读取相邻线程的数据前还要块同步

<details><summary>查看 3 段上游代码</summary>

[cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma_sm80_pipeline.cu:L278-L281](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma_sm80_pipeline.cu#L278-L281)

```cpp
using VectorTypeA = cute::uint128_t;
using VectorTypeB = cute::uint128_t;
using CopyOperationA = cute::SM80_CP_ASYNC_CACHEALWAYS<VectorTypeA>;
using CopyOperationB = cute::SM80_CP_ASYNC_CACHEALWAYS<VectorTypeB>;
```

[cute_general_matrix_multiplication.cuh:L1391-L1391](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L1391-L1391)

```cpp
cute::cp_async_fence();
```

[cute_general_matrix_multiplication.cuh:L1435-L1436](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L1435-L1436)

```cpp
cute::cp_async_wait<NUM_SMEM_PIPELINES - 2>();
__syncthreads();
```

</details>

### [SM90 用 TMA 往返复制一块矩阵](../cutlass/pipeline/tma.cu)

先修 [cutlass.pipeline.bytes](../cutlass/pipeline/bytes.cpp), [cute.algorithm.tiled_copy](../cute/algorithm/tiled_copy.cpp) · [主题](../cutlass/pipeline/README.md)

- 用 int 表示列步长, 避免 CuTe 把 32x8 合并成一维. SW128 下连续轴是 32 个 float (128 字节)
- make_tma_copy 绑定 make_gmem_ptr 标记的全局地址与 tile_to_shape 生成的共享布局. get_tma_tensor 提供坐标, get_slice(0) 负责单播分片
- ClusterTransactionBarrier 按字节等待 load. store 用 tma_store_arrive 提交并用 tma_store_wait<0> 等待读完共享内存

<details><summary>查看 8 段上游代码</summary>

[cute_tma_copy.cu:L182-L191](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L182-L191)

```cpp
auto const tensor_shape{
    cute::make_shape(static_cast<int>(m), static_cast<int>(n))};
// Row-major global memory layout
// auto const global_memory_layout{
//     cute::make_layout(tensor_shape, cute::LayoutRight{})};
auto const global_memory_layout{
    cute::make_layout(tensor_shape, cute::LayoutLeft{})};

auto const tensor_src{cute::make_tensor(cute::make_gmem_ptr(input_matrix),
                                        global_memory_layout)};
```

[cute_tma_copy.cu:L209-L212](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L209-L212)

```cpp
constexpr auto swizzled_atom_tile{
    cute::SM90::GMMA::Layout_MN_SW128_Atom<DataType>{}};
constexpr auto shared_memory_layout{
    cute::tile_to_shape(swizzled_atom_tile, tile_shape)};
```

[cute_tma_copy.cu:L221-L226](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L221-L226)

```cpp
auto const tma_load{cute::make_tma_copy(cute::SM90_TMA_LOAD{}, tensor_src,
                                        shared_memory_layout, tile_shape,
                                        cute::Int<1>{})};
auto const tma_store{cute::make_tma_copy(cute::SM90_TMA_STORE{}, tensor_dst,
                                         shared_memory_layout, tile_shape,
                                         cute::Int<1>{})};
```

[cute_tma_copy.cu:L92-L96](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L92-L96)

```cpp
cute::Tensor const global_tma_coord_src_tensor{
    tma_load.get_tma_tensor(cute::shape(gmem_layout))};
auto const block_coord_src{cute::make_coord(blockIdx.x, blockIdx.y)};
auto const block_tma_coord_src_tensor{cute::local_tile(
    global_tma_coord_src_tensor, tile_shape, block_coord_src)};
```

[cute_tma_copy.cu:L108-L113](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L108-L113)

```cpp
auto block_tma_load{tma_load.get_slice(0)};
// Depending on the layouts, multiple TMA instructions might be issued in
// cute::copy to complete the copy of the whole tile.
auto const partitioned_block_tma_coord_src_tensor{
    block_tma_load.partition_S(block_tma_coord_src_tensor)};
auto partitioned_smem_src_tensor{block_tma_load.partition_D(smem_tensor)};
```

[cute_tma_copy.cu:L128-L137](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L128-L137)

```cpp
mbarrier.init(1);
// Set the expected transaction bytes for this barrier.
mbarrier.arrive_and_expect_tx(tma_transaction_bytes);
// TMA load does not support the
// cutlass::arch::ClusterTransactionBarrier type. Need to cast it to its
// underlying integer type.
cute::copy(tma_load.with(reinterpret_cast<BarrierType&>(mbarrier),
                         tma_mcast_mask),
           partitioned_block_tma_coord_src_tensor,
           partitioned_smem_src_tensor);
```

[cute_tma_copy.cu:L148-L152](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L148-L152)

```cpp
mbarrier.wait(0);
// Accessing the same memory location across multiple proxies needs a
// cross-proxy fence. For the async proxy, fence.proxy.async should be used
// to synchronize memory between generic proxy and the async proxy.
cutlass::arch::fence_view_async_shared();
```

[cute_tma_copy.cu:L160-L164](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_tma_copy/cute_tma_copy.cu#L160-L164)

```cpp
    cute::copy(tma_store, partitioned_smem_dst_tensor,
               partitioned_block_tma_coord_dst_tensor);
    cute::tma_store_arrive();
}
cute::tma_store_wait<0>();
```

</details>

### [用 Gemm::Arguments 发起列主序 SGEMM](../cutlass/gemm/basic.cu)

先修 [cute.algorithm.sgemm](../cute/algorithm/sgemm.cpp) · [主题](../cutlass/gemm/README.md)

- Gemm::Arguments 中 TensorRef 的 leading dimension 以元素计, 列主序 A 取 M, B 取 K
- C 与 D 复用存储, 非零 beta 保留旧值贡献

<details><summary>查看 1 段上游代码</summary>

[main.cu:L59-L66](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v2/main.cu#L59-L66)

```cpp
status = gemm_op({
    {M, N, K},
    {ptrA, lda},  // TensorRef to A device tensor
    {ptrB, ldb},  // TensorRef to B device tensor
    {ptrC, ldc},  // TensorRef to C device tensor
    {ptrD, ldd},  // TensorRef to D device tensor - may be the same as C
    {alpha, beta} // epilogue operation arguments
});
```

</details>

### [GemmUniversal 分开指定矩阵跨度与行步长](../cutlass/gemm/universal.cu)

先修 [cutlass.gemm.basic](../cutlass/gemm/basic.cu) · [主题](../cutlass/gemm/README.md)

- kGemm 的第三个参数设为 1, 表示不拆 K. batch_stride 跨矩阵, leading dimension 跨行
- can_implement 后查询工作区, initialize 再运行. C 和 D 分开存放, 检查 C 保持不变

<details><summary>查看 4 段上游代码</summary>

[main.cu:L176-L180](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v3/main.cu#L176-L180)

```cpp
using DeviceGemmBasic = cutlass::gemm::device::GemmUniversal<
    ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, ElementAccumulator,
    OperatorClass, ArchTag, ThreadblockShape, WarpShape, InstructionShape,
    EpilogueOp, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    NumStages, AlignmentA, AlignmentB>;
```

[main.cu:L307-L316](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v3/main.cu#L307-L316)

```cpp
return typename DeviceGemmBasic::Arguments(
    cutlass::gemm::GemmUniversalMode::kGemm, // universal mode
    options.problem_size,                    // problem_size
    options.split_k_factor,                  // batch count / splitk slices
    {                                        // epilogue parameters
     ElementAccumulator(options.alpha), ElementAccumulator(options.beta)},
    tensor_a.device_data(),              // ptr_A
    tensor_b.device_data(),              // ptr_B
    tensor_c.device_data(),              // ptr_C
    tensor_d.device_data(),              // ptr_D
```

[main.cu:L317-L324](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v3/main.cu#L317-L324)

```cpp
options.problem_size.mk().product(), // batch_stride_A
options.problem_size.nk().product(), // batch_stride_B
options.problem_size.mn().product(), // batch_stride_C
options.problem_size.mn().product(), // batch_stride_D
tensor_a.layout().stride(0),         // stride_a
tensor_b.layout().stride(0),         // stride_b
tensor_c.layout().stride(0),         // stride_c
tensor_d.layout().stride(0));        // stride_d
```

[main.cu:L379-L388](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v3/main.cu#L379-L388)

```cpp
size_t workspace_size = DeviceGemmT::get_workspace_size(arguments);

// Allocate workspace memory
cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

// Check the problem size is supported or not
CUTLASS_CHECK(device_gemm.can_implement(arguments));

// Initialize CUTLASS kernel with arguments and workspace pointer
CUTLASS_CHECK(device_gemm.initialize(arguments, workspace.get()));
```

</details>

## 高频候选

| 符号 | 文件数 | 首处 |
|---|---:|---|
| `half_t` | 29 | [main.cu:11](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v2/main.cu#L11) |
| `make_shape` | 16 | [tiled_copy.cu:162](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/cute_tiled_copy/tiled_copy.cu#L162) |
| `Int` | 15 | [cute_general_matrix_multiplication.cuh:22](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L22) |
| `make_layout` | 15 | [tiled_copy.cu:186](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/cute_tiled_copy/tiled_copy.cu#L186) |
| `size` | 15 | [cute_general_matrix_multiplication.cuh:26](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L26) |
| `get` | 12 | [cute_general_matrix_multiplication.cuh:197](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L197) |
| `make_stride` | 11 | [cute_general_matrix_multiplication.cuh:185](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L185) |
| `Copy_Atom` | 10 | [tiled_copy.cu:123](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/cute_tiled_copy/tiled_copy.cu#L123) |
| `gemm` | 10 | [main.cu:1](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/gemm_api_v2/main.cu#L1) |
| `make_tensor` | 9 | [tiled_copy.cu:185](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/cute_tiled_copy/tiled_copy.cu#L185) |
| `make_tiled_copy` | 9 | [tiled_copy.cu:131](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/cute_tiled_copy/tiled_copy.cu#L131) |
| `Swizzle` | 8 | [cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu:165](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu#L165) |
| `UniversalCopy` | 8 | [cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu:123](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu#L123) |
| `ceil_div` | 8 | [cute_general_matrix_multiplication_naive.cu:512](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_naive.cu#L512) |
| `make_coord` | 8 | [tiled_copy.cu:78](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/cute_tiled_copy/tiled_copy.cu#L78) |
| `make_gmem_ptr` | 8 | [tiled_copy.cu:185](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/cute_tiled_copy/tiled_copy.cu#L185) |
| `uint128_t` | 8 | [cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu:210](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu#L210) |
| `composition` | 7 | [cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu:174](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu#L174) |
| `make_tiled_mma` | 7 | [cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu:150](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_naive_gmem_tiled_copy_tiled_mma.cu#L150) |
| `_` | 6 | [cute_general_matrix_multiplication.cuh:79](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L79) |
| `copy_if` | 6 | [cute_general_matrix_multiplication.cuh:256](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L256) |
| `make_identity_tensor` | 6 | [cute_general_matrix_multiplication.cuh:168](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L168) |
| `partition_S` | 6 | [tiled_copy.cu:138](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/backup/cute_tiled_copy/tiled_copy.cu#L138) |
| `MMA_Atom` | 5 | [cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma.cu:182](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma.cu#L182) |
| `MMA_Traits` | 5 | [cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma.cu:180](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication_tensor_core_gmem_tiled_copy_smem_tiled_copy_tiled_mma.cu#L180) |
