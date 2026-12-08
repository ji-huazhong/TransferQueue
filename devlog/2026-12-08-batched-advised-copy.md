# 透明大页提示与批量冷目标复制

状态：候选 `6944878` 待 E2E 验证。前一轮[流式复制](2026-12-08-streaming-private-copy.md)没有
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
678.86 秒。双端 Linux／UCX 构建及回归已返回成功，完整远端产物待核验。
