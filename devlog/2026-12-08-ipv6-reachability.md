# IPv6 RoCE 的跨节点可达性预检失败

源码 `5d4d58d` 的普通 Small、Medium、Large 首轮 profiling 任务在
Small 的跨节点预检阶段失败，没有执行性能测试，也没有吞吐结果。
报错为 `Destination is unreachable`。Medium、Large 尚未开始。

两端均为 x86_64、4 KiB 基础页，内核为 `5.10.134-16.101.al8.x86_64`，
系统 THP 与 defrag 均为 `never`。每节点可用 **8 × 200 Gb/s NVIDIA
ConnectX-7 VF 端口，RoCE v2**。这些条件不同于此前 THP `madvise`、
使用 PF 的节点；代码支持申请大页，不代表当前宿主允许分配大页。
没有修改宿主的页、NUMA 或绑核策略。

双端各通过 158 项 Rust 检查、5 项 ignored，16 项 Python UCX 检查和
4 项诊断采集检查。各 147 份源码哈希与指定提交一致，原生二进制哈希
相同，两份失败归档校验通过。这些测试主要验证本机 UCX 行为，不能
替代跨节点的 readiness 预检。

运行时仍为 `UCX_TLS=rc,self`、GID index 3、IPv6 RoCE v2，并沿用
`UCX_IB_ROCE_REACHABILITY_MODE=local_subnet`。两端 UCX 日志均明确
将本端和远端地址分类为不同的 `/128` 子网，随后报告没有可用的 active
message transport。拒绝发生在 endpoint 建立阶段，没有测到 RDMA 吞吐，
不能解释为复制优化导致的性能回退。

使用的 UCX 1.23.0 源码中，`local_subnet` 按本地前缀过滤对端；`all`
则跳过可达性筛选。后者是下一步可验证的部署参数，但不保证实际网络
能够通信，仍需跨节点预检确认。不会根据测试规模或 SU 数添加代码分支，
也不根据这次失败关闭错误检测或改为 TCP 传输。

客户端原生 trace 未正常完成；两端注册记录检查通过，服务端 trace 检查
通过。因此只将现有日志用于错误定位，不把它当成完整性能 profiling。
[核验结果与实际环境](data/2026-12-08-ipv6-reachability.json)中吞吐数组为空。

下一轮仍保留三组普通配置首轮、16 SU、双节点全远端、ready，以及原
测试脚本、并发、预算和完整 GET 输出释放。普通 Large 双向达到 200 Gb/s
后，才运行六组四轮无采集复测，并继续优化 complex。
