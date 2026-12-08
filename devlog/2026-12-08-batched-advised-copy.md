# 透明大页提示与批量冷目标复制

状态：候选 `6944878` 已完成双端 E2E 核验，未证明收益，已撤回。
运行时代码恢复为 `f824a02`；恢复本身没有新增 E2E 结果。
前一轮[流式复制](2026-12-08-streaming-private-copy.md)没有
证明 E2E 收益，已撤回。该轮 Large GET 输出复制的 minor fault 为 1,215,390，
完整回收 0.365 秒；`MADV_HUGEPAGE` 成功不能保证所有目标页都使用大页。

本候选让已接受大页提示的私有分配统一复用 `copy_cold`：达到已有批量阈值
时用本进程 `process_vm_writev`，短片段以及拒绝／部分完成仍用已有普通复制。
不再在每次复制时拆分“大页内部”和边缘；删除相应地址计算及独立复制逻辑。
没有新增开关、线程、预算、平台指令或 workload／shape／SU 专用分支。
没有改变宿主页策略，不恢复最终 Tensor RDMA 注册，完整输出释放仍计入 GET。

上游 Linux 5.10 的 `process_vm_writev` 经 `pin_user_pages_remote` 和
`handle_mm_fault` 获取目标页，没有要求拆分大页；缺失 PMD 仍按 VMA 的
透明大页策略进入分配路径。成功后复制并解除本次临时页引用，不保留新的
长期注册。因此可以保留既有大页提示，同时尝试批量处理基础页缺页。
它也会增加页引用、逐页复制与系统调用成本，是否划算必须由 E2E 决定。
测试环境含内核发行版补丁，上游路径分析不代替远端实际采样验证。

参考：[process_vm_access.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/mm/process_vm_access.c?h=v5.10)、
[gup.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/mm/gup.c?h=v5.10)、
[memory.c](https://git.kernel.org/pub/scm/linux/kernel/git/torvalds/linux.git/tree/mm/memory.c?h=v5.10)。

复用已有非对齐分配、乱序 scatter、并发共享边缘、重复覆盖和完整输出回归。
性能仍只采集 Small 和 Large 各首轮 PUT/GET。原采集 hook 会覆盖更多
`process_vm_writev` 调用，需记录实际覆盖变化；不能用少了用户态 minor fault
或内核样本占比替代完整 API 耗时，缺页工作可能只是移到 syscall 内部。
普通 Large 双向 200 Gb/s 后再运行同版本、同节点对的六组四轮无采集矩阵。

本地 Rust 初次为 **177 passed、1 failed、4 ignored**，失败为 ZMQ 超过
packet 上限的既有用例返回 `Resource temporarily unavailable`。未改源码、
超时或 fixture，原用例单独复跑 **1 passed**，完整原样复跑为 **178 passed、
4 ignored**。保留初次失败，原因尚未确定；这不是一次全绿的初始运行。
Clippy、扩展重建、导入产物哈希、compileall、格式及差异检查通过。
完整 Python 回归为 **1,066 passed、30 skipped、4 条既有 warning**，
678.86 秒。双端各 **147 项 Rust、16 项 Python UCX、4 项采集检查**通过。
两个 worker 正常退出，归档、源码、实际扩展、原性能脚本、16 SU 全远端及
采集完整性均核验通过。

## 首轮结果与撤回依据

源码 `6944878`，profiling 开启，GET 包含完整输出释放。两端均为 x86_64、
4 KiB 基础页、THP `madvise`、defrag `never`；两端物理节点均与上一轮不同。
采集脚本相同，但更多复制进入完整采集的 syscall，覆盖变化不能忽略。
[逐轮数据与完整核验](data/2026-12-08-batched-advised-copy.json)。

| 普通配置 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s | 每节点可用网卡 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Small，首轮 | 0.067828 | 0.137734 | 35.62 | **17.54** | 23.51 | 8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2 |
| Large，首轮 | 3.648911 | 2.958725 | **129.32** | **159.48** | 142.82 | 同上 |

两个规模均未达到当前目标。Large 存储端的 `copy.page_copy` 成功处理全部
58,982,400,000 字节，GET 该路径处理 58,973,034,384 字节，均没有失败返回。
内核样本同时捕获 `clear_huge_page`、`follow_trans_huge_pmd`，说明保留大页
路径这一前提成立，但不代表所有页均为大页，也不等于性能提升。

Large 存储端接收复制为 **3.557 秒、累计 CPU 20.967 秒**；输出复制为
**2.633 秒、累计 CPU 18.841 秒**，完整输出释放 0.160 秒。采样新增明显的
页引用及自旋锁慢路径成本，不能把批量 fault 等同于更快的复制。
输出 minor fault 降到 37,594、释放降到 0.160 秒，GET 仍没有达标，印证
单个页指标不能替代完整 API 测量。上述阶段有重叠，不作相加。

Small 输出复制 **20.450 ms**，Read 区间并集 **102.812 ms**。最长 Read
96.685 ms，其中提交仅 0.021 ms；同连接、同长度此前已有两次较快 Read。
32 次协议查询均匹配 `rc_mlx5` zero-copy，带显式 memh。
测试窗口内客户端自适应重传增加 9、存储端重复请求增加 31；计数包含预检、
初始化和 PUT/GET，也可能含主机其他流量，不能将特定 Read 延迟归因于这些增量。

存储端 PUT 的复制区间并集覆盖 3.557 秒，8 个线程均参加；8 个复制区间
同时在途仅 0.503 秒，6／7 个在途分别为 1.102／1.320 秒。在途区间不是
持续 CPU 利用率，不证明这些间隙都可消除。后续继续分析接收、复制和页准备
之间的等待；不靠增加线程、预算或修改页策略改善表面吞吐。

本轮无收益的两条复制候选均撤回，运行时与 `f824a02` 完全一致。
恢复后 Rust **178 passed、4 ignored**，Clippy、扩展重建、compileall、
格式和差异检查通过；上面的完整 Python 数字属于候选验证，不回写归属。
普通 Large 双向 200 Gb/s 及 Small 首轮稳定超过 40 Gb/s 尚未实现；
六组四轮无采集矩阵和 complex 优化仍未启动。
