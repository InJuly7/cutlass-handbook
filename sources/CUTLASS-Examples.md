# [CUTLASS-Examples](https://github.com/leimao/CUTLASS-Examples/tree/359b33ac07a80697e2fafada3b0e06ad54f681aa)

扫描 71 个源码文件, 其中 41 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

## [源码摘录与许可](notices/CUTLASS-Examples.txt)

按学习顺序列出手册里的对应实验. 点击标题打开独立 demo, 展开查看原始调用. 同一接口的多个用法分别列出.

### [make_shape / rank / get · 每个轴有多长](../cute/layout/make_shape.cpp)

先修 [cute.layout.int](../cute/layout/int.cpp) · [主题](../cute/layout/README.md)

- 约定第一轴为行, 第二轴为列. (3,4) 有 3 行 4 列, 合法坐标从 (0,0) 到 (2,3).

<details><summary>查看 1 段上游代码</summary>

[cute_swizzle_preview.cu:L176-L178](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_swizzle_preview/cute_swizzle_preview.cu#L176-L178)

```cpp
auto shape{cute::make_shape(m, n)};
auto stride{cute::make_stride(stride_m, stride_n)};
auto layout{cute::make_layout(shape, stride)};
```

</details>

### [make_stride · 沿每个轴走一步有多远](../cute/layout/make_stride.cpp)

先修 [cute.layout.make_shape](../cute/layout/make_shape.cpp) · [主题](../cute/layout/README.md)

- (5,1) 表示下一行加 5, 下一列加 1. 步长不决定有几行几列.

<details><summary>查看 1 段上游代码</summary>

[cute_matrix_transpose_shared_memory.cu:L494-L499](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L494-L499)

```cpp
auto const shared_memory_layout_src{cute::make_layout(
    block_shape, cute::GenRowMajor{})}; // (bM, bN) : (bN, 1)
auto const shared_memory_layout_src_padded{cute::make_layout(
    block_shape,
    cute::make_stride(TILE_SIZE_X_PADDED{},
                      cute::Int<1>{}))}; // (bM, bN) : (bN + 1, 1)
```

</details>

### [make_layout · 坐标如何变成偏移](../cute/layout/make_layout.cpp)

先修 [cute.layout.make_stride](../cute/layout/make_stride.cpp) · [主题](../cute/layout/README.md)

- 对这个二维布局, layout(i,j) = i × 5 + j × 1. (2,3) 对应偏移 13, 无需分配数组即可计算.

<details><summary>查看 1 段上游代码</summary>

[cute_swizzle_preview.cu:L178-L178](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_swizzle_preview/cute_swizzle_preview.cu#L178-L178)

```cpp
auto layout{cute::make_layout(shape, stride)};
```

</details>

### [cosize · 偏移覆盖多少格](../cute/layout/cosize.cpp)

先修 [cute.layout.size](../cute/layout/size.cpp) · [主题](../cute/layout/README.md)

- 同为 3×4, 行步长 4 时连续占 12 格. 行步长 5 时跳过偏移 4 和 9, 最后偏移 13, 共需 14 格.
- 行步长 0 时三行共用 4 格. cosize 可以小于、等于或大于 size.

<details><summary>查看 1 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L112-L113](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L112-L113)

```cpp
__shared__ TA smem_A[cute::cosize_v<ASmemLayout>];
__shared__ TB smem_B[cute::cosize_v<BSmemLayout>];
```

</details>

### [Swizzle · 按位重排偏移](../cute/layout/swizzle.cpp)

先修 [cute.layout.composition](../cute/layout/composition.cpp) · [主题](../cute/layout/README.md)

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

### [make_tensor · 两个视图如何共享一次写入](../cute/tensor/make_tensor_alias.cpp)

先修 [cute.tensor.make_tensor](../cute/tensor/make_tensor.cpp), [cute.layout.major](../cute/layout/major.cpp) · [主题](../cute/tensor/README.md)

- 2×3 的行主序视图和 3×2 的列主序视图满足 a(i,j) 与 b(j,i) 引用同一元素.

<details><summary>查看 2 段上游代码</summary>

[cute_matrix_transpose_shared_memory.cu:L708-L713](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_shared_memory.cu#L708-L713)

```cpp
auto const shared_memory_layout_src{cute::make_layout(
    block_shape, cute::GenRowMajor{})}; // (bM, bN) : (bN, 1)
auto const shared_memory_layout_dst{cute::make_layout(
    block_shape_transposed, cute::GenRowMajor{})}; // (bN, bM) : (bM, 1)
auto const shared_memory_layout_dst_transposed{cute::make_layout(
    block_shape, cute::GenColMajor{})}; // (bM, bN) : (1, bM)
```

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

</details>

### [make_identity_tensor · 用坐标追踪元素](../cute/tensor/make_identity_tensor.cpp)

先修 [cute.tensor.make_coord](../cute/tensor/make_coord.cpp) · [主题](../cute/tensor/README.md)

- 切片后的下标 2 对应原坐标 (1,2). 可让坐标张量与数据经历同样的分块来检查边界.

<details><summary>查看 1 段上游代码</summary>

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

</details>

### [local_partition · 按线程编号选取元素](../cute/tensor/local_partition.cpp)

先修 [cute.tensor.make_identity_tensor](../cute/tensor/make_identity_tensor.cpp) · [主题](../cute/tensor/README.md)

- 两个线程交替取值. 编号 0 得到 0,2,4,6, 编号 1 得到 1,3,5,7. 划分不搬运数据.

<details><summary>查看 1 段上游代码</summary>

[cute_matrix_transpose_naive.cu:L21-L26](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L21-L26)

```cpp
auto thread_global_tile_src{cute::local_partition(
    global_tile_src, ThreadLayout{},
    threadIdx.x)}; // (ThreadValueSizeY, ThreadValueSizeX)
auto thread_global_tile_dst_transposed{cute::local_partition(
    global_tile_dst_transposed, ThreadLayout{},
    threadIdx.x)}; // (ThreadValueSizeY, ThreadValueSizeX)
```

</details>

### [local_tile / make_tile · 按块坐标选取元素](../cute/tensor/local_tile.cpp)

先修 [cute.tensor.tiled_divide](../cute/tensor/tiled_divide.cpp) · [主题](../cute/tensor/README.md)

- 对 4×8 的坐标张量取 2×4 的块, 行块固定为 1. 两个列块交界处的原坐标分别为 (2,3) 和 (2,4).

<details><summary>查看 1 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L89-L91](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L89-L91)

```cpp
cute::local_tile(global_full_tensor_A, cta_tiler, cta_coord,
                 cute::Step<cute::Int<1>, cute::X,
                            cute::Int<1>>{})}; // (BLK_M, BLK_K, k)
```

</details>

### [select / Step · 把三轴坐标投影到两轴](../cute/tensor/select.cpp)

先修 [cute.tensor.local_tile](../cute/tensor/local_tile.cpp) · [主题](../cute/tensor/README.md)

- select<0,2> 从 (4,6,8) 取出 (4,8). Step 中间的 X 忽略第 1 轴, 仅改变这个轴的块号不会改变视图.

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

### [fill / clear · 初始化张量](../cute/algorithm/clear.cpp)

先修 [cute.tensor.make_tensor](../cute/tensor/make_tensor.cpp) · [主题](../cute/algorithm/README.md)

- 同一块存储先全部变成 7, 再全部变成 0.

<details><summary>查看 1 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L242-L243](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L242-L243)

```cpp
cute::clear(thread_layout_A_smem_tensor_A);
cute::clear(thread_layout_B_smem_tensor_B);
```

</details>

### [copy_if · 逐元素控制写入](../cute/algorithm/copy_if.cpp)

先修 [cute.algorithm.copy](../cute/algorithm/copy.cpp) · [主题](../cute/algorithm/README.md)

- 目标初值为 -1. 中间的谓词为假, 对应位置仍是 -1, 不会自动补零.

<details><summary>查看 1 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L256-L261](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L256-L261)

```cpp
cute::copy_if(gmem_tiled_copy_A,
              thread_layout_A_predicate_tensor_A,
              thread_layout_A_global_block_tensor_A(
                  cute::_, cute::_, copy_k_idx, tile_idx_k),
              thread_layout_A_smem_tensor_A(cute::_, cute::_,
                                            copy_k_idx));
```

</details>

### [copy_if · 按原坐标过滤分片](../cute/algorithm/copy_if_partition.cpp)

先修 [cute.algorithm.copy_if](../cute/algorithm/copy_if.cpp), [cute.tensor.tiled_divide](../cute/tensor/tiled_divide.cpp), [cute.tensor.local_partition](../cute/tensor/local_partition.cpp) · [主题](../cute/algorithm/README.md)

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

### [make_tensor_like · 为带空位的视图创建紧凑副本](../cute/algorithm/make_tensor_like.cpp)

先修 [cute.algorithm.copy](../cute/algorithm/copy.cpp), [cute.layout.cosize](../cute/layout/cosize.cpp) · [主题](../cute/algorithm/README.md)

- 原视图有 6 个元素但跨度为 7. 新张量有 6 个元素, 跨度也是 6. 复制后清空源不会影响目标.

<details><summary>查看 2 段上游代码</summary>

[cute_matrix_transpose_naive.cu:L29-L35](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L29-L35)

```cpp
auto const identity_tensor{cute::make_identity_tensor(cute::make_shape(
    cute::size<0>(global_tile_src), cute::size<1>(global_tile_src)))};
auto const thread_identity_tensor{
    cute::local_partition(identity_tensor, ThreadLayout{}, threadIdx.x)};
auto fragment{cute::make_tensor_like(thread_global_tile_src)};
auto predicator{cute::make_tensor<bool>(
    cute::make_shape(cute::size<0>(fragment), cute::size<1>(fragment)))};
```

[cute_matrix_transpose_naive.cu:L59-L60](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_matrix_transpose/cute_matrix_transpose_naive.cu#L59-L60)

```cpp
cute::copy_if(predicator, thread_global_tile_src, fragment);
cute::copy_if(predicator, fragment, thread_global_tile_dst_transposed);
```

</details>

### [axpby · 缩放后相加](../cute/algorithm/axpby.cpp)

先修 [cute.algorithm.clear](../cute/algorithm/clear.cpp) · [主题](../cute/algorithm/README.md)

- beta 为 -1 时得到 2×3 - 5 = 1. beta 为 0 时覆盖旧值, 得到 6.

<details><summary>查看 1 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L306-L307](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L306-L307)

```cpp
cute::axpby(alpha, thread_layout_C_register_tensor_C, beta,
            thread_layout_C_global_block_tensor_C);
```

</details>

### [axpby · 有条件地更新旧值](../cute/algorithm/axpby_if.cpp)

先修 [cute.algorithm.axpby](../cute/algorithm/axpby.cpp), [cute.algorithm.copy_if](../cute/algorithm/copy_if.cpp) · [主题](../cute/algorithm/README.md)

- 左右两项得到 2×5 - 1 = 9. 中间一项即使输入非零也保持原值 -1.

<details><summary>查看 1 段上游代码</summary>

[cute_general_matrix_multiplication.cuh:L309-L311](https://github.com/leimao/CUTLASS-Examples/blob/359b33ac07a80697e2fafada3b0e06ad54f681aa/examples/cute_general_matrix_multiplication/cute_general_matrix_multiplication.cuh#L309-L311)

```cpp
cute::axpby(alpha, thread_layout_C_register_tensor_C, beta,
            thread_layout_C_global_block_tensor_C,
            thread_layout_C_predicate_tensor_C);
```

</details>

### [Copy_Atom / UniversalCopy / make_tiled_copy / partition_S / partition_D / get_thread_slice · 把复制分配给线程](../cute/atom/make_tiled_copy.cpp)

先修 [cute.algorithm.copy](../cute/algorithm/copy.cpp), [cute.tensor.local_partition](../cute/tensor/local_partition.cpp) · [主题](../cute/atom/README.md)

- 2×2 的线程网格配合每线程 2×1 个值, 共覆盖 8 个元素. 线程 t 的片段包含 2t+1 和 2t+2.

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

### [AlignedArray / copy_if · 一组元素共用一个谓词](../cute/atom/aligned_array.cpp)

先修 [cute.atom.make_tiled_copy](../cute/atom/make_tiled_copy.cpp), [cute.algorithm.copy_if_partition](../cute/algorithm/copy_if_partition.cpp) · [主题](../cute/atom/README.md)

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

### [MMA_Traits / MMA_Atom / make_tiled_mma / partition_C / partition_fragment_C · 区分输出视图和私有片段](../cute/atom/make_tiled_mma.cpp)

先修 [cute.algorithm.gemm](../cute/algorithm/gemm.cpp), [cute.atom.make_tiled_copy](../cute/atom/make_tiled_copy.cpp) · [主题](../cute/atom/README.md)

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

### [make_tiled_copy_A / partition_fragment_A / retile_D · 重排片段视图](../cute/atom/retile_d.cpp)

先修 [cute.atom.make_tiled_mma](../cute/atom/make_tiled_mma.cpp) · [主题](../cute/atom/README.md)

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

### [ARegisters / BRegisters / CRegisters / DRegisters · 从类型读取每线程寄存器数](../cute/atom/registers.cpp)

先修 [cute.atom.make_tiled_mma](../cute/atom/make_tiled_mma.cpp) · [主题](../cute/atom/README.md)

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

### [SM80_CP_ASYNC_CACHEALWAYS / cp_async_fence / cp_async_wait · 提交和等待复制组](../cute/arch/cp_async.cu)

先修 [cute.atom.aligned_array](../cute/atom/aligned_array.cpp) · [主题](../cute/arch/README.md)

- cp_async_wait<1> 允许最近一组未完成, cp_async_wait<0> 排空. 读取相邻线程的数据前还要块同步.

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

### [make_tma_copy / get_tma_tensor / ClusterTransactionBarrier / tma_store_arrive / tma_store_wait · 按事务字节等待复制](../cute/arch/make_tma_copy.cu)

先修 [cute.arch.tile_to_shape](../cute/arch/tile_to_shape.cpp), [cute.atom.make_tiled_copy](../cute/atom/make_tiled_copy.cpp), [cute.tensor.make_gmem_ptr](../cute/tensor/make_gmem_ptr.cpp) · [主题](../cute/arch/README.md)

- 用 int 表示列步长, 使 32×8 的布局保留两轴. SW128 下连续轴有 32 个 float, 即 128 字节.
- 加载等待 1024 字节到达. 写出提交后等待读完共享内存, 主机同步后逐项核对结果.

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

### [make_cute_packed_stride · 连续存储和零步长广播](../cutlass/layout/make_cute_packed_stride.cpp)

先修 [cutlass.layout.packed](../cutlass/layout/packed.cpp), [cute.layout.cosize](../cute/layout/cosize.cpp) · [主题](../cutlass/layout/README.md)

- make_cute_packed_stride 生成连续的 D(M,N,L) 步长
- C 的 M 和 L 步长为零, 所有行共享长度为 N 的偏置

<details><summary>查看 1 段上游代码</summary>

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

</details>

### [Gemm::Arguments · 绑定指针与主维步长](../cutlass/gemm/gemm_arguments.cu)

先修 [cutlass.layout.packed](../cutlass/layout/packed.cpp), [cute.algorithm.gemm](../cute/algorithm/gemm.cpp) · [主题](../cutlass/gemm/README.md)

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

### [GemmUniversal / can_implement / get_workspace_size / initialize / run · 检查参数和工作区](../cutlass/gemm/gemm_universal.cu)

先修 [cutlass.gemm.gemm_arguments](../cutlass/gemm/gemm_arguments.cu) · [主题](../cutlass/gemm/README.md)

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
