# [cutlass-examples](https://github.com/NVIDIA/cutlass/tree/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples)

扫描 247 个源码文件, 其中 240 个含 CUTLASS 或 CuTe 标识且通过架构筛选. 以下按命中文件数列出前 25 个候选符号, 含声明与同名项. 点击查看首次命中.

| 符号 | 文件数 | 首处 |
|---|---:|---|
| `gemm` | 185 | [basic_gemm.cu:69](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/00_basic_gemm/basic_gemm.cu#L69) |
| `sizeof_bits` | 98 | [splitk_gemm.cu:155](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/06_splitK_gemm/splitk_gemm.cu#L155) |
| `RowMajor` | 96 | [register_layout.cu:59](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/03_visualize_layout/register_layout.cu#L59) |
| `ColumnMajor` | 88 | [basic_gemm.cu:101](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/00_basic_gemm/basic_gemm.cu#L101) |
| `OpClassTensorOp` | 88 | [splitk_gemm.cu:139](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/06_splitK_gemm/splitk_gemm.cu#L139) |
| `Status` | 82 | [basic_gemm.cu:133](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/00_basic_gemm/basic_gemm.cu#L133) |
| `kSuccess` | 66 | [basic_gemm.cu:139](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/00_basic_gemm/basic_gemm.cu#L139) |
| `CommandLine` | 64 | [options.h:65](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/03_visualize_layout/options.h#L65) |
| `half_t` | 63 | [cutlass_utilities.cu:45](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/01_cutlass_utilities/cutlass_utilities.cu#L45) |
| `allocation` | 58 | [splitk_gemm.cu:273](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/06_splitK_gemm/splitk_gemm.cu#L273) |
| `HostTensor` | 53 | [cutlass_utilities.cu:53](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/01_cutlass_utilities/cutlass_utilities.cu#L53) |
| `GemmUniversalMode` | 51 | [113_hopper_gemm_fused_act.cu:362](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/113_hopper_gemm_activation_fusion/113_hopper_gemm_fused_act.cu#L362) |
| `TensorFillRandomUniform` | 47 | [splitk_gemm.cu:222](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/06_splitK_gemm/splitk_gemm.cu#L222) |
| `make_shape` | 47 | [111_hopper_ssd.cu:166](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/111_hopper_ssd/111_hopper_ssd.cu#L166) |
| `LinearCombination` | 46 | [splitk_gemm.cu:153](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/06_splitK_gemm/splitk_gemm.cu#L153) |
| `Sm80` | 43 | [fused_two_convs_f16_sm80_rf.cu:88](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/13_two_tensor_op_fusion/fused_two_convs_f16_sm80_rf.cu#L88) |
| `TensorEquals` | 42 | [cutlass_utilities.cu:75](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/01_cutlass_utilities/cutlass_utilities.cu#L75) |
| `TensorFill` | 42 | [tile_iterator.cu:154](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/04_tile_iterator/tile_iterator.cu#L154) |
| `Sm90` | 37 | [sm90_ssd_gemm_tma_warpspecialized.hpp:75](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/111_hopper_ssd/collective/sm90_ssd_gemm_tma_warpspecialized.hpp#L75) |
| `TensorRef` | 37 | [dump_reg_shmem.cu:75](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/02_dump_reg_shmem/dump_reg_shmem.cu#L75) |
| `make_tensor` | 37 | [111_hopper_ssd.cu:653](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/111_hopper_ssd/111_hopper_ssd.cu#L653) |
| `CollectiveBuilder` | 36 | [sm90_ssd_gemm_tma_warpspecialized.hpp:74](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/111_hopper_ssd/collective/sm90_ssd_gemm_tma_warpspecialized.hpp#L74) |
| `GemmUniversal` | 34 | [113_hopper_gemm_fused_act.cu:163](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/113_hopper_gemm_activation_fusion/113_hopper_gemm_fused_act.cu#L163) |
| `DeviceAllocation` | 31 | [planar_complex.cu:226](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/10_planar_complex/planar_complex.cu#L226) |
| `Array` | 30 | [sm90_ssd_epilogue.hpp:396](https://github.com/NVIDIA/cutlass/blob/2e1c24eaf13927ff97cd991d1fbdd6bf242da36a/examples/111_hopper_ssd/collective/sm90_ssd_epilogue.hpp#L396) |
