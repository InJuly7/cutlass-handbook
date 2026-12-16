# 尾处理表达式

尾处理将累加结果转换成最终输出. 这里只验证参数树的类型和构造方式.

- [ ] [Sm90EVT / Sm90ScalarBroadcast / Sm90AccFetch / Sm90SrcFetch · 区分表达式的输入来源](sm90_evt.cu)
  - `Sm90EVT` 把计算节点与输入子树组合成表达式
  - `Sm90ScalarBroadcast` 将一个标量作为各位置共用的输入
  - `Sm90AccFetch` 取得累加器值
  - `Sm90SrcFetch` 取得原输出矩阵的值
  - Sm90AccFetch 与标量广播组成乘法子树
  - Sm90SrcFetch 读取 C, 根节点按 beta,C,子树,操作参数的顺序初始化
  - 先修 [axpby.cpp](../../cute/algorithm/axpby.cpp), [gemm.cpp](../../cute/algorithm/gemm.cpp)
