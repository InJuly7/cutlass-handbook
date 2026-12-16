# [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf)

扫描 80 个源码文件, 其中 36 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

| 符号 | 文件数 | 首处 |
|---|---:|---|
| `ClusterTransactionBarrier` | 13 | [tma_copy.cuh:46](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/tma_copy.cuh#L46) |
| `TmaDescriptor` | 8 | [sm90_bf16_gemm.cuh:41](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L41) |
| `elect_one_sync` | 7 | [sm90_bf16_gemm.cuh:85](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L85) |
| `fence_barrier_init` | 7 | [sm90_bf16_gemm.cuh:120](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L120) |
| `make_smem_desc` | 7 | [sm90_bmk_bnk_mn.cuh:146](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bmk_bnk_mn.cuh#L146) |
| `prefetch_tma_descriptor` | 7 | [sm90_bf16_gemm.cuh:86](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L86) |
| `warpgroup_arrive` | 7 | [sm90_bf16_gemm.cuh:260](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L260) |
| `warpgroup_commit_batch` | 7 | [sm90_bf16_gemm.cuh:274](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L274) |
| `warpgroup_fence_operand` | 7 | [sm90_bf16_gemm.cuh:259](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L259) |
| `warpgroup_reg_alloc` | 7 | [sm90_bf16_gemm.cuh:212](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L212) |
| `warpgroup_reg_dealloc` | 7 | [sm90_bf16_gemm.cuh:149](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L149) |
| `warpgroup_wait` | 7 | [sm90_bf16_gemm.cuh:278](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L278) |
| `gemm` | 6 | [einsum.hpp:12](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/einsum.hpp#L12) |
| `is_same_v` | 6 | [math.cuh:141](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/math.cuh#L141) |
| `bfloat16_t` | 5 | [runtime_utils.hpp:67](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/runtime_utils.hpp#L67) |
| `make_tma_cd_desc` | 5 | [runtime_utils.hpp:367](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/runtime_utils.hpp#L367) |
| `block_rank_in_cluster` | 4 | [tma_copy.cuh:78](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/tma_copy.cuh#L78) |
| `float_e2m1_t` | 4 | [runtime_utils.hpp:70](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/runtime_utils.hpp#L70) |
| `make_tma_3d_desc` | 4 | [runtime_utils.hpp:161](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/runtime_utils.hpp#L161) |
| `min` | 4 | [sm90_bmk_bnk_mn.cuh:94](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bmk_bnk_mn.cuh#L94) |
| `sync` | 4 | [sm90_bf16_gemm.cuh:300](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L300) |
| `tma_store_arrive` | 4 | [sm90_bf16_gemm.cuh:386](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L386) |
| `tma_store_fence` | 4 | [sm90_bf16_gemm.cuh:365](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_bf16_gemm.cuh#L365) |
| `tuple` | 4 | [ring_pipeline.cuh:21](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/common/ring_pipeline.cuh#L21) |
| `copy` | 3 | [sm90_fp8_gemm_1d1d.cuh:346](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh#L346) |
