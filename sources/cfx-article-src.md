# [cfx-article-src](https://github.com/ColfaxResearch/cfx-article-src/tree/d142df3c69b0fd91bc8152a8191181c30a0987ad)

扫描 43 个源码文件, 其中 41 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

| 符号 | 文件数 | 首处 |
|---|---:|---|
| `make_shape` | 19 | [cutlass_gemm.hpp:164](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/cutlass_gemm/cutlass_gemm/cutlass_gemm.hpp#L164) |
| `make_tensor` | 18 | [evt_gemm_cute.cu:75](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L75) |
| `make_coord` | 16 | [evt_gemm_cute.cu:163](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L163) |
| `make_gmem_ptr` | 16 | [evt_gemm_cute.cu:159](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L159) |
| `make_layout` | 13 | [hopper_gemm_kernel_launch.h:75](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/hopper-gemm-ws/hopper_gemm_kernel_launch.h#L75) |
| `make_smem_ptr` | 13 | [evt_gemm_cute.cu:177](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L177) |
| `elect_one_sync` | 12 | [evt_gemm_cute.cu:212](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L212) |
| `partition_S` | 12 | [evt_gemm_cute.cu:330](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L330) |
| `gemm` | 11 | [cutlass_gemm.hpp:38](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/cutlass_gemm/cutlass_gemm/cutlass_gemm.hpp#L38) |
| `partition_D` | 11 | [epilogue_sm90_tma_ws.hpp:110](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/hopper-gemm-ws/epilogue_sm90_tma_ws.hpp#L110) |
| `canonical_warp_idx_sync` | 10 | [evt_gemm_cute.cu:211](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L211) |
| `half_t` | 10 | [cutlass_gemm.cu:32](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/cutlass_gemm/cutlass_gemm/cutlass_gemm.cu#L32) |
| `local_tile` | 10 | [evt_gemm_cute.cu:164](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L164) |
| `Copy_Atom` | 9 | [evt_gemm_cute.cu:309](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L309) |
| `make_tma_copy` | 9 | [epilogue_sm90_tma_ws.hpp:48](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/hopper-gemm-ws/epilogue_sm90_tma_ws.hpp#L48) |
| `NumThreadsPerWarp` | 8 | [epilogue_sm90_tma_ws.hpp:33](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/hopper-gemm-ws/epilogue_sm90_tma_ws.hpp#L33) |
| `PipelineState` | 8 | [evt_gemm_cute.cu:265](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L265) |
| `Status` | 8 | [cutlass_gemm.hpp:142](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/cutlass_gemm/cutlass_gemm/cutlass_gemm.hpp#L142) |
| `ClusterLaunchParams` | 7 | [evt_gemm_cute.cu:433](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L433) |
| `copy` | 7 | [epilogue_sm90_tma_ws.hpp:111](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/hopper-gemm-ws/epilogue_sm90_tma_ws.hpp#L111) |
| `fence_view_async_shared` | 7 | [epilogue_sm90_tma_ws.hpp:112](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/pipeline-gemm/hopper-gemm-ws/epilogue_sm90_tma_ws.hpp#L112) |
| `launch_kernel_on_cluster` | 7 | [evt_gemm_cute.cu:447](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L447) |
| `sync` | 7 | [evt_gemm_cute.cu:307](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L307) |
| `tiled_divide` | 7 | [copy.h:136](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/transpose-cute/include/copy.h#L136) |
| `tuple` | 7 | [evt_gemm_cute.cu:653](https://github.com/ColfaxResearch/cfx-article-src/blob/d142df3c69b0fd91bc8152a8191181c30a0987ad/evt/evt_gemm_cute.cu#L653) |
