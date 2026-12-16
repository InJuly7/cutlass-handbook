# [cute-gemm](https://github.com/reed-lau/cute-gemm/tree/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2)

扫描 8 个源码文件, 其中 3 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

| 符号 | 文件数 | 首处 |
|---|---:|---|
| `MMA_Atom` | 2 | [gemm-multi-stage.cu:247](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L247) |
| `TiledMMA` | 2 | [gemm-multi-stage.cu:22](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L22) |
| `copy` | 2 | [gemm-multi-stage.cu:110](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L110) |
| `gemm` | 2 | [gemm-multi-stage.cu:8](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L8) |
| `half_t` | 2 | [gemm-multi-stage.cu:316](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L316) |
| `local_tile` | 2 | [gemm-multi-stage.cu:55](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L55) |
| `make_coord` | 2 | [gemm-multi-stage.cu:56](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L56) |
| `make_gmem_ptr` | 2 | [gemm-multi-stage.cu:47](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L47) |
| `make_layout` | 2 | [gemm-multi-stage.cu:235](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L235) |
| `make_shape` | 2 | [gemm-multi-stage.cu:47](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L47) |
| `make_stride` | 2 | [gemm-multi-stage.cu:48](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L48) |
| `make_tensor` | 2 | [gemm-multi-stage.cu:47](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L47) |
| `make_tile` | 2 | [gemm-multi-stage.cu:55](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L55) |
| `make_tiled_mma` | 2 | [gemm-multi-stage.cu:262](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L262) |
| `partition_fragment_A` | 2 | [gemm-multi-stage.cu:72](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L72) |
| `partition_fragment_B` | 2 | [gemm-multi-stage.cu:73](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L73) |
| `partition_fragment_C` | 2 | [gemm-multi-stage.cu:74](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L74) |
| `Copy_Atom` | 1 | [gemm-multi-stage.cu:266](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L266) |
| `Swizzle` | 1 | [gemm-multi-stage.cu:234](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L234) |
| `composition` | 1 | [gemm-multi-stage.cu:233](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L233) |
| `cosize` | 1 | [gemm-multi-stage.cu:40](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L40) |
| `cp_async_fence` | 1 | [gemm-multi-stage.cu:114](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L114) |
| `cp_async_wait` | 1 | [gemm-multi-stage.cu:121](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L121) |
| `make_smem_ptr` | 1 | [gemm-multi-stage.cu:63](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L63) |
| `make_tensor_like` | 1 | [gemm-multi-stage.cu:195](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/gemm-multi-stage.cu#L195) |
