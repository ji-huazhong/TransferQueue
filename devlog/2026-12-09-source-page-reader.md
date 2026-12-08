# 源页面读取候选：减少 NUMA 提示缺页

状态：候选待同节点 E2E 验证，尚无性能收益结论。继续保留固定 8 个复制
线程、16 SU、原负载、连接和内存预算。没有修改系统 NUMA、THP 或亲和性。

上一轮 Large PUT 快照复制累计 CPU 为 15.127 秒，约 594 万次 minor
fault；末尾只剩一个复制任务的区间已降至 28 ms。继续增加任务数不足以
解释剩余耗时，因此本次检查每字节复制和源页面访问。

Linux 的 `process_vm_readv` 使用普通 GUP 路径，会处理 NUMA 提示缺页。
`/proc/self/mem` 的读取使用 `FOLL_FORCE`，可访问当前有效借用的源页而
不触发相同的提示缺页处理。参考 [Linux GUP 实现](https://github.com/torvalds/linux/blob/v5.10/mm/gup.c)
和 [proc 内存读取实现](https://github.com/torvalds/linux/blob/v5.10/fs/proc/base.c)。
但后者通过内核临时页复制，并逐页取得访问权限；额外复制和锁开销可能使
完整 API 更慢。缺页减少本身不能作为保留依据。

候选仅在目标页已分配、平均源片段至少 64 KiB 时尝试本进程内存读取。
冷目标和细碎片段沿用原路径；接口不可用、短读或失败时，已有完整复制
覆盖私有目标后才发布。缓存一个只读描述符，不缓存源地址、源对象或
payload。fork 后校验进程身份，拒绝通过继承的描述符读取父进程内存。
`copy.source_memory_read` 记录尝试字节和是否完整，不增加配置开关。

新增边界、重复写入、多片段和 fork 描述符检查。macOS Rust 回归
181 passed、4 ignored；Clippy 沿用既有两项豁免，compileall 和格式检查
通过。Linux 专属检查及 UCX 集成由远端源码构建门禁执行；完整 Python
回归正在运行。Linux 路径未在 macOS 上获得运行验证。

后续对同节点普通 Small、Medium、Large 首轮完整 PUT/GET 比较，保留
profiling 和完整输出释放。必须核实候选实际处理的字节、CPU、缺页、
接收端等待和 Small Read 完成等待；若完整吞吐没有支持收益，撤回候选。
