# [flux](https://github.com/bytedance/flux/tree/19831ca2d820e3e782ed1d15d8b52d0898b78b26)

扫描 296 个源码文件, 其中 172 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

| 符号 | 文件数 | 首处 |
|---|---:|---|
| `gemm` | 96 | [cutlass_v3_builder.hpp:61](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/cutlass_v3_builder.hpp#L61) |
| `make_tuple` | 66 | [gemm_grouped_v2_impl.hpp:390](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/gemm_impls/gemm_grouped_v2_impl.hpp#L390) |
| `make_gemm_dtype_config` | 58 | [cutlass_v3_builder.hpp:325](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/cutlass_v3_builder.hpp#L325) |
| `make_shape` | 43 | [gemm_grouped_v3_impl.hpp:257](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/gemm_impls/gemm_grouped_v3_impl.hpp#L257) |
| `make_gemm_meta` | 34 | [gemm_meta.h:387](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/gemm_meta.h#L387) |
| `make_runtime_config` | 34 | [op_registry.h:184](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/op_registry.h#L184) |
| `GemmUniversalMode` | 33 | [gemm_v3_post_attn_a2a_transpose_kernel.hpp:130](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/a2a_transpose_gemm/gemm_v3_post_attn_a2a_transpose_kernel.hpp#L130) |
| `Int` | 27 | [cutlass_v3_builder.hpp:476](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/cutlass_v3_builder.hpp#L476) |
| `make_gemm_v3_meta` | 25 | [gemm_meta.h:200](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/gemm_meta.h#L200) |
| `make_tensor` | 24 | [sm90_mma_array_tma_gmma_ss_warpspecialized_fp8.hpp:181](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/sm90_mma_array_tma_gmma_ss_warpspecialized_fp8.hpp#L181) |
| `conditional_t` | 23 | [cutlass_v3_builder.hpp:222](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/cutlass_v3_builder.hpp#L222) |
| `make_layout` | 23 | [memory_utils.hpp:399](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/memory_utils.hpp#L399) |
| `tuple` | 22 | [comm_none.h:160](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/args/comm_none.h#L160) |
| `Status` | 21 | [cuda_common.h:40](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/cuda_common.h#L40) |
| `make_coord` | 21 | [sm90_mma_array_tma_gmma_ss_warpspecialized_fp8.hpp:371](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/sm90_mma_array_tma_gmma_ss_warpspecialized_fp8.hpp#L371) |
| `make_declval` | 21 | [cuda_common.h:85](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/cuda_common.h#L85) |
| `Shape` | 20 | [gemm_grouped_v3_impl.hpp:42](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/gemm_impls/gemm_grouped_v3_impl.hpp#L42) |
| `is_same_v` | 20 | [gemm_grouped_v2_impl.hpp:131](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/gemm_impls/gemm_grouped_v2_impl.hpp#L131) |
| `make_gmem_ptr` | 20 | [post_attn_a2a_transpose_impls.cu:221](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/src/a2a_transpose_gemm/post_attn_a2a_transpose_impls.cu#L221) |
| `get` | 18 | [flux.h:174](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/flux.h#L174) |
| `make_gemm_v3_hparams` | 17 | [gemm_hparams.h:111](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/gemm_hparams.h#L111) |
| `ceil_div` | 16 | [flux.h:384](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/flux.h#L384) |
| `make_gemm_hparams` | 16 | [gemm_hparams.h:223](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/gemm_hparams.h#L223) |
| `RowMajor` | 15 | [cuda_common.h:145](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/cuda_common.h#L145) |
| `is_void_v` | 15 | [cutlass_v3_builder.hpp:222](https://github.com/bytedance/flux/blob/19831ca2d820e3e782ed1d15d8b52d0898b78b26/include/flux/cuda/cutlass_v3_builder.hpp#L222) |
