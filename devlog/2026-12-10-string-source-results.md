# 字符串源页复制对照与恢复目标页路径

状态：两端构建、源码、脚本、产物与采集完整性已核验。原六组、16 SU、
双节点全远端、ready、每组首轮 profiling，GET 包含完整结果释放。
每节点 8 × 200 Gb/s ConnectX-7 PF RoCE v2 HCAs；未修改线程、连接、
缓存、在途预算、软件依赖、宿主页策略或原负载。

将字符串复制由 process_vm_writev 改为 process_vm_readv 后，Complex
Medium 字符串复制并集由 155.75 ms 增至 232.09 ms，Large 由 1.006 s
增至 1.932 s；完整 GET 分别由 0.812 s 增至 0.917 s、4.985 s 增至
5.962 s。两版复制方向与既有任务对齐一起变化，不能把结果归于某一个
系统调用自身；同节点顺序执行也不能消除全部背景波动。

该候选没有证明联合收益。恢复字符串原有的目标页复制路径，只改变原调用点
的页面准备参数，删除与候选路径绑定的注释；不改变严格解码、对象独立所有权、
复制池、资源预算或 API 完成语义。恢复提交 de6821d 在线上 Linux 完成
原生构建与加载哈希核验：默认 Rust **201 passed、11 ignored**，compileall
通过，完整 Python **1,111 passed、30 skipped**。开发回归使用 Python 3.12；
冻结 E2E 仍使用原 Python 3.13 依赖与资源。本表是恢复前的冻结源码对照，
不代表恢复后组合的 E2E 结果；真实 UCX 验证与新组合六组测试仍待完成。

| 版本 | 负载 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s |
|---|---|---:|---:|---:|---:|---:|
| baseline 1ed8019 | normal-small | 0.1490 | 0.1281 | 16.22 | 18.86 | 17.44 |
| baseline 1ed8019 | normal-medium | 0.6042 | 0.3892 | 106.62 | 165.51 | 129.69 |
| baseline 1ed8019 | normal-large | 2.9006 | 2.5033 | 162.68 | 188.49 | 174.64 |
| baseline 1ed8019 | complex-small | 0.1258 | 0.0803 | 16.00 | 25.09 | 19.54 |
| baseline 1ed8019 | complex-medium | 0.8228 | 0.8119 | 65.25 | 66.12 | 65.68 |
| baseline 1ed8019 | complex-large | 4.6553 | 4.9848 | 84.47 | 78.88 | 81.58 |
| candidate fe80cee | normal-small | 0.1491 | 0.1087 | 16.20 | 22.22 | 18.74 |
| candidate fe80cee | normal-medium | 0.5809 | 0.3922 | 110.90 | 164.26 | 132.41 |
| candidate fe80cee | normal-large | 2.9175 | 2.6284 | 161.74 | 179.53 | 170.17 |
| candidate fe80cee | complex-small | 0.1276 | 0.1271 | 15.78 | 15.84 | 15.81 |
| candidate fe80cee | complex-medium | 0.7273 | 0.9173 | 73.82 | 58.53 | 65.29 |
| candidate fe80cee | complex-large | 3.1870 | 5.9615 | 123.38 | 65.96 | 85.96 |

E2E = 两次有效 payload 字节数 × 8 / (PUT 秒 + GET 秒)。
两个冻结版本均含后来撤回的首次 Read 限流，不等同当前工作分支组合。
保留全部慢样本；重叠阶段不能相加，端口标称速率不证明同时使用全部网卡。
最终验收仍需同一源码、同节点六组四轮、包含首轮、关闭 profiling。

[完整脱敏证据](data/2026-12-10-string-source-results.json)。
