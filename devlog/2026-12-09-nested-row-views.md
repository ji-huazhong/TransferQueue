# 从变长列缓冲创建路由行视图

状态：与形状提取组成的[六组 E2E 对照](2026-12-09-restored-group-profile.md)
已完整核验。Complex Small / Medium / Large 路由列准备分别由
19.777 / 132.894 / 334.688 ms 降至 17.936 / 111.665 / 301.901 ms；
组合完整 PUT 均改善，不能将全部收益单独归给本项。整体吞吐目标尚未完成。

公开 PUT 的存储管理器按列创建行视图，再按存储位置选择各 SU 的行。
当前 PyTorch jagged `unbind()` 在调用 `split` / `narrow` 前，会逐行执行
Python 形状检查；随后原生准备还要检查所选行。此前完整对照中，Complex
Medium / Large 的路由列准备分别约 126 / 337 ms，但其中也包含对象字段
解包，不能将整段都算成这个候选可以节省的时间。

候选直接使用公开 `values()`、`offsets()`、`lengths()` 创建相同的行视图。
紧凑布局用一次 `split`，有间隙的布局按 offset 与实际 length 使用 `narrow`；
符号维度确定变长维的位置，保留转置和非连续存储。底层 Tensor 操作仍检查
长度与范围，有间隙布局额外检查负 offset、末尾边界及总长度。strided nested
Tensor 保留原来的 `unbind()`。

路由和 parser 仍收到按原顺序排列的 Tensor 列表。没有预先打包或复制 payload，
也没有改变控制器、网络请求、列分组、线程、连接、缓存和在途预算。该规则只
取决于 Tensor 的真实布局，不依赖负载名称、行数或 SU 数量。减少准备工作后
可能更早进入共享复制池，仍须联合检查完整 PUT / GET，不能仅凭局部减少调用
就认定所有负载均改善。

专项测试 **30 passed、4 skipped**，覆盖空行、空批次、转置、非连续 backing、
带间隙布局、strided nested、乱序及重复选择，检查数值、stride、存储别名和
原生 parser 的列表语义；非法 span 继续拒绝。跳过项需要 RDMA 环境，不计作
UCX 验证通过。全量 Python 为 **1,098 passed、35 skipped、1 setup error**：
Ray 启动时使用的 psutil 读取 macOS 进程信息被拒绝，尚未进入测试业务代码。
该用例在原环境独立复验 **1 passed**；没有把首次全量错误抹去或调整测试环境。
`compileall`、格式、静态检查和 diff 检查通过。本候选没有修改 Rust 源码。

本候选不在此前冻结的形状提取 E2E 对照中；组合最新结果见上方链接。继续保持
原始六组负载、16 SU、双节点全远端、ready 和既有资源预算。首轮 profiling
用于定位，最终验收仍需六组四轮、包含首轮、关闭 profiling；GET 包含完整
结果释放。当前目标见[联合回归约束](2026-12-09-joint-acceptance.md)。
