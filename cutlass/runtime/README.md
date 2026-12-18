# 运行时状态

检查库提供的状态与运行时参数.

- [ ] [DeviceAllocation · 持有可重置的设备存储](device_allocation.cu)
  - `DeviceAllocation` 设备内存的所有权随对象生存期管理. reset 可以替换或释放缓冲区.
  - 先分配 4 个元素, 重置为 8 个, 最后释放并核对空指针.
  - 先修 无

- [ ] [KernelHardwareInfo · 读取设备的 SM 数量](kernel_info.cu)
  - `KernelHardwareInfo` 保存传给设备调度器的设备编号和 SM 数量. 提供查询当前设备属性的入口.
  - 从 CUDA 查询设备编号, 两种入口返回相同的 SM 数.
  - 先修 无

- [ ] [cutlass::arch::synclog_setup · 准备设备同步日志](synclog_setup.cu)
  - `cutlass::arch::synclog_setup` 启用 CUTLASS_ENABLE_SYNCLOG 后为可见设备分配或清零同步日志缓冲区.
  - 两次初始化保留同一缓冲地址. 模拟已写入一字后再次初始化, 核对写入计数清零.
  - CUDA 目标架构 `sm_90a`
  - NVCC 需要 `-rdc=true` 以链接设备变量.
  - 先修 无

- [ ] [launch_dependent_grids · 在生产者内发出依赖启动信号](launch_dependent_grids.cu)
  - `launch_dependent_grids` 给运行时发出允许后继网格提前启动的提示. 调度时机由运行时决定.
  - 生产者提前发出信号. 后继使用 CUDA 的依赖同步, 并逐个核对一个 warp 的输出.
  - 先修 无

- [ ] [wait_on_dependent_grids · 在消费数据前等待依赖网格](wait_on_dependent_grids.cu)
  - `wait_on_dependent_grids` 允许启用提前启动的后继网格在访问全局数据前等待前驱完成.
  - 后继先算 lane 对应的偏移, 然后等待依赖网格再读取生产者写入的 32 个值.
  - 先修 [launch_dependent_grids.cu](launch_dependent_grids.cu)

- [ ] [device_kernel · 从 CUTLASS Operator 生成 CUDA 入口](device_kernel.cu)
  - `device_kernel` 把 Params 及动态共享内存传给可调用的 Operator.
  - 一个 warp 通过动态共享内存交换数据, 验证传进的 Params 和共享内存可用.
  - 先修 无

- [ ] [cutlass::kernel_launch · 用主机包装器提交 CUTLASS operator](kernel_launch.cu)
  - `cutlass::kernel_launch` 以网格、线程块、动态共享内存和 stream 提交 device_kernel. 由参数决定是否启用程序化依赖启动.
  - 在同一非默认 stream 分别运行两种启动方式. 核对 operator 收到的参数和动态共享内存均有效.
  - CUDA 目标架构 `sm_90a`
  - 先修 [device_kernel.cu](device_kernel.cu)
