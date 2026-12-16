# [flash-attention](https://github.com/Dao-AILab/flash-attention/tree/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd)

扫描 679 个源码文件, 其中 481 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

| 符号 | 文件数 | 首处 |
|---|---:|---|
| `half_t` | 198 | [dropout.h:57](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/dropout.h#L57) |
| `bfloat16_t` | 196 | [dropout.h:57](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/dropout.h#L57) |
| `float_e4m3_t` | 66 | [flash_api.cpp:338](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/hopper/flash_api.cpp#L338) |
| `make_tensor` | 23 | [dropout.h:30](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/dropout.h#L30) |
| `copy` | 20 | [flash_bwd_kernel.h:435](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L435) |
| `ceil_div` | 17 | [flash_bwd_kernel.h:103](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L103) |
| `make_shape` | 17 | [flash_bwd_kernel.h:294](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L294) |
| `Copy_Atom` | 16 | [flash_bwd_kernel.h:34](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L34) |
| `make_fragment_like` | 16 | [flash_bwd_kernel.h:383](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L383) |
| `make_identity_tensor` | 16 | [flash_bwd_kernel.h:294](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L294) |
| `partition_D` | 16 | [flash_bwd_kernel.h:199](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L199) |
| `FastDivmod` | 15 | [block.h:18](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/hopper/block.h#L18) |
| `NumThreadsPerWarp` | 15 | [epilogue_bwd.hpp:199](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/hopper/epilogue_bwd.hpp#L199) |
| `make_coord` | 15 | [alibi.h:48](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/alibi.h#L48) |
| `make_gmem_ptr` | 15 | [flash_bwd_kernel.h:130](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L130) |
| `make_tiled_copy` | 15 | [flash_fwd_kernel.h:1237](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_fwd_kernel.h#L1237) |
| `partition_S` | 15 | [flash_bwd_kernel.h:198](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L198) |
| `Shape` | 14 | [epilogue_bwd.hpp:90](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/hopper/epilogue_bwd.hpp#L90) |
| `uint128_t` | 13 | [kernel_traits.h:111](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/kernel_traits.h#L111) |
| `aligned_struct` | 12 | [epilogue_bwd.hpp:85](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/hopper/epilogue_bwd.hpp#L85) |
| `conditional_return` | 12 | [epilogue_bwd.hpp:190](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/hopper/epilogue_bwd.hpp#L190) |
| `make_layout` | 12 | [flash_bwd_kernel.h:50](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L50) |
| `make_stride` | 12 | [flash_bwd_kernel.h:132](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L132) |
| `partition_fragment_C` | 12 | [flash_bwd_kernel.h:235](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/csrc/flash_attn/src/flash_bwd_kernel.h#L235) |
| `Stride` | 11 | [epilogue_bwd.hpp:91](https://github.com/Dao-AILab/flash-attention/blob/a05e38220c1c16196c5995aae4bb91fe2b7e3bbd/hopper/epilogue_bwd.hpp#L91) |
