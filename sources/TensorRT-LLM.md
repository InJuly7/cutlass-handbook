# [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/tree/1e926bebadedcec7ca629410799413b0c86d2b6f)

扫描 1803 个源码文件, 其中 181 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

| 符号 | 文件数 | 首处 |
|---|---:|---|
| `gemm` | 87 | [grid_dependency_control.h:27](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/arch/grid_dependency_control.h#L27) |
| `bfloat16_t` | 34 | [sageQuant.cu:817](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sageQuant.cu#L817) |
| `float_e4m3_t` | 31 | [sageQuant.cu:215](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sageQuant.cu#L215) |
| `half_t` | 31 | [sageQuant.cu:813](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sageQuant.cu#L813) |
| `RowMajor` | 29 | [fp8_gemm.cuh:51](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/include/tensorrt_llm/deep_gemm/fp8_gemm.cuh#L51) |
| `uint4b_t` | 28 | [cutlass_preprocessors.cpp:113](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_preprocessors.cpp#L113) |
| `ColumnMajor` | 26 | [default_fpA_intB_traits.h:49](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/gemm/kernel/default_fpA_intB_traits.h#L49) |
| `Array` | 23 | [sageQuant.cu:301](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sageQuant.cu#L301) |
| `make_shape` | 21 | [sageQuant.cu:443](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sageQuant.cu#L443) |
| `make_tensor` | 20 | [sageQuant.cu:269](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sageQuant.cu#L269) |
| `make_tuple` | 20 | [mixed_input_utils.hpp:554](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/detail/collective/mixed_input_utils.hpp#L554) |
| `sizeof_bits` | 20 | [sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp:566](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp#L566) |
| `NumericArrayConverter` | 16 | [sageQuant.cu:355](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sageQuant.cu#L355) |
| `Shape` | 16 | [sagePartition.h:47](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sagePartition.h#L47) |
| `Int` | 14 | [sagePartition.h:47](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sagePartition.h#L47) |
| `kSuccess` | 14 | [sm90_visitor_scatter.hpp:124](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/epilogue/fusion/sm90_visitor_scatter.hpp#L124) |
| `size` | 14 | [sagePartition.h:91](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sagePartition.h#L91) |
| `Copy_Atom` | 13 | [copy_traits_sm90_multimem.hpp:140](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/arch/copy_traits_sm90_multimem.hpp#L140) |
| `_1` | 13 | [sagePartition.h:47](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sagePartition.h#L47) |
| `make_layout` | 13 | [sm90_visitor_scatter.hpp:66](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/epilogue/fusion/sm90_visitor_scatter.hpp#L66) |
| `tuple` | 13 | [mixed_input_utils.hpp:211](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/detail/collective/mixed_input_utils.hpp#L211) |
| `OpClassTensorOp` | 12 | [default_fpA_intB_traits.h:74](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/gemm/kernel/default_fpA_intB_traits.h#L74) |
| `copy` | 12 | [fp8_gemm_impl.cuh:436](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/include/tensorrt_llm/deep_gemm/fp8_gemm_impl.cuh#L436) |
| `is_same_v` | 12 | [sageQuant.cu:217](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/common/sageQuant.cu#L217) |
| `FINEGRAINED_SCALE_ONLY` | 11 | [bf16_int4_gemm_fg_scaleonly.cu:28](https://github.com/NVIDIA/TensorRT-LLM/blob/1e926bebadedcec7ca629410799413b0c86d2b6f/cpp/tensorrt_llm/kernels/cutlass_kernels/fpA_intB_gemm/bf16_int4_gemm_fg_scaleonly.cu#L28) |
