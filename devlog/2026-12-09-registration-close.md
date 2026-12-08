# 共享 UCX 注册与关闭回归候选

[六组基线](2026-12-09-six-case-baseline.md)的 Complex Medium 完成四轮计时后，
在 `tq.close()` 内触发 UCX mlx5 注册缓存清理断言，报告 4 个 LRU 条目残留。
根因尚未确认；不能将 Ray 的通用故障提示当作 OOM 证据。

## 候选改动

源码 `cbc68fd` 将 `ucp_mem_map`、`ucp_mem_unmap` 和 `ucp_rkey_pack` 纳入
已有共享 worker 锁。显式内存操作与 worker 推进可能修改同一 transport
注册缓存，候选统一两条路径的并发边界，没有增加锁、配置或线程。
完成或取消并排空传输后才注销的顺序，以及注销失败时保留分配的规则不变。

新增回归让 8 个 owner 共享 context，并发执行 512 次注册、key 打包和注销，
最后关闭 context。测试复用生产代码的注册所有权与 key 打包入口，没有扩张
公开 API，也没有用特殊 workload 判断选择运行时路径。

## 验证状态

- `python -m compileall -q transfer_queue tutorial tests` 通过。
- 完整 Python 测试：1,066 passed、30 skipped。
- 本地 Rust：182 passed、4 ignored；格式检查通过。
- UCX 路径 Rust 类型检查通过；本地 macOS 不能替代真实 UCX C 编译及运行。
- 双节点 Linux/UCX 验证已提交，包含新增并发回归与 Complex Medium、普通
  Small、普通 Large 各首轮 profiling，结果待返回。原负载、16 SU、ready、
  全远端、线程、连接、缓存及在途预算不变。

当前没有该候选的 E2E 性能或关闭稳定性结论。需要核对 UCX 回归、完整关闭、
两端源码及产物，并检查锁是否增加传输等待；一次成功也不能证明偶发问题消失。
不以此候选代替四轮无采集验收。尚未验证的 PUT 流水线改动继续保留在候选之外。
