# CUTLASS Library 操作发现与运行期描述

运行期类型和布局描述用于选择已注册的操作。编译本组示例需添加 `third-party/cutlass/tools/library/include`。

`manifest.cpp`、`initialize_all.cpp` 和 `handle.cpp` 需要链接 CUDA 运行库及编译后的 CUTLASS Library。下面是在 H20 上用 CUDA 13.0 构建单个 FP32 kernel 的命令。

```bash
handbook_cuda=/usr/local/cuda-13.0
CUDACXX="$handbook_cuda/bin/nvcc" cmake -S third-party/cutlass -B build/cutlass-library -DCUTLASS_NVCC_ARCHS=80 \
  -DCUTLASS_ENABLE_EXAMPLES=OFF -DCUTLASS_ENABLE_TESTS=OFF \
  -DCUTLASS_ENABLE_TOOLS=ON -DCUTLASS_ENABLE_LIBRARY=ON -DCUTLASS_ENABLE_PROFILER=OFF \
  -DCUTLASS_LIBRARY_OPERATIONS=gemm \
  -DCUTLASS_LIBRARY_KERNELS=cutlass_simt_sgemm_128x128_8x2_nn_align1
cmake --build build/cutlass-library --target cutlass_library_static -j 6
```

从仓库根目录编译并运行三个需要链接 Library 的实验。

```bash
(
set -e
for name in manifest initialize_all handle; do
  g++ -std=c++17 -Ithird-party/cutlass/include -Ithird-party/cutlass/tools/library/include \
    -I"$handbook_cuda/include" -I"$handbook_cuda/include/cccl" "cutlass/library/$name.cpp" \
    -Wl,--start-group build/cutlass-library/tools/library/libcutlass*.a -Wl,--end-group \
    -L"$handbook_cuda/lib64" -Wl,-rpath,"$handbook_cuda/lib64" -lcudart \
    -o "build/cutlass-library/$name"
  "build/cutlass-library/$name"
done
)
```

- [ ] [cutlass::library::NumericTypeID · 用运行期值描述元素类型](numeric_type_id.cpp)
  - `cutlass::library::NumericTypeID` 以枚举值标记 Library 操作中各输入、输出和累加元素的类型.
  - 让 A 与 B 共享 FP16 描述, 并核对 FP32 累加类型拥有独立枚举值.
  - 先修 无

- [ ] [cutlass::library::LayoutTypeID · 用运行期值描述矩阵布局](layout_type_id.cpp)
  - `cutlass::library::LayoutTypeID` 以枚举值表达传给 CUTLASS Library 的行主序、列主序等存储约定.
  - 按运行期筛选条件挑出两个列主序操作数的位置.
  - 先修 无

- [ ] [cutlass::library::ComplexTransform · 指定库操作数的共轭标记](complex_transform.cpp)
  - `cutlass::library::ComplexTransform` 用于 CUTLASS Library 运行期描述, 按操作数表达取共轭或直接使用复数值.
  - 同一个复数按两种标记读取时实部相同, 虚部互为相反数.
  - 先修 无

- [ ] [cutlass::library::Manifest · 查询运行期操作注册表](manifest.cpp)
  - `cutlass::library::Manifest` 保存 CUTLASS Library 中已注册的操作, 提供遍历与释放接口.
  - 为一个刚创建的空注册表预留空间, 检查操作视图及释放返回值.
  - 先修 [status.cpp](../gemm/status.cpp)

- [ ] [cutlass::library::initialize_all · 注册构建时生成的操作](initialize_all.cpp)
  - `cutlass::library::initialize_all` 将当前 Library 构建配置启用的操作加入 Manifest.
  - 对生成了至少一个 kernel 的 Library 调用注册入口, 核对操作列表由空变为非空.
  - 先修 [manifest.cpp](manifest.cpp)

- [ ] [cutlass::library::Handle · 持有流与设备工作区](handle.cpp)
  - `cutlass::library::Handle` 保留 CUTLASS Library 运行期调度需要的设备、CUDA 流和设备工作区.
  - 传入显式 CUDA 流和 4096 字节工作区, 检查流句柄与工作区指针的设备地址空间.
  - 先修 无
