# 发送缓冲大页提示的六组对照

状态：两端构建、源码、脚本、产物与采集完整性已核验。原六组、16 SU、
双节点全远端、ready、每组首轮 profiling，GET 包含完整结果释放。
每节点 8 × 200 Gb/s ConnectX-7 PF RoCE v2 HCAs；未修改线程、连接、
缓存、在途预算、软件依赖、宿主页策略或原负载。

发送缓冲首次分配复用已有透明大页提示；同节点本次六组 PUT 均缩短。
普通 Small 的 map 区间并集由 94.326 ms 降至 34.576 ms，观测到的顶层
verbs 注册由 79.434 ms 降至 28.300 ms；Complex Small 分别为
43.224 → 17.937 ms、24.092 → 7.118 ms。两者新分配仍为 8 次，map 次数
仍为 16，容量、注册范围及并发没有增加。提示成功不能单独证明实际页类型。

普通 Large 本次 PUT/GET 为 171.60/185.33 Gb/s；Complex Medium PUT 为
82.69 Gb/s。普通 Small GET 和 Complex Small/Medium GET 仍未达标，部分
GET 比同节点前版慢。Large GET 的变化还包含结果释放的波动，不能归为
发送缓冲提示的直接收益。保留该通用提示，继续验证与字符串恢复路径的组合，
不把当前单次诊断记作联合验收通过。

| 版本 | 负载 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s |
|---|---|---:|---:|---:|---:|---:|
| baseline fe80cee | normal-small | 0.1471 | 0.0409 | 16.42 | 59.02 | 25.70 |
| baseline fe80cee | normal-medium | 0.6456 | 0.3858 | 99.79 | 166.98 | 124.93 |
| baseline fe80cee | normal-large | 2.8969 | 2.4648 | 162.88 | 191.44 | 176.01 |
| baseline fe80cee | complex-small | 0.1245 | 0.1312 | 16.17 | 15.35 | 15.75 |
| baseline fe80cee | complex-medium | 0.7946 | 0.9058 | 67.56 | 59.27 | 63.15 |
| baseline fe80cee | complex-large | 3.1130 | 5.4291 | 126.31 | 72.43 | 92.07 |
| candidate 7b9c634 | normal-small | 0.0979 | 0.1075 | 24.67 | 22.47 | 23.52 |
| candidate 7b9c634 | normal-medium | 0.5262 | 0.4280 | 122.44 | 150.51 | 135.03 |
| candidate 7b9c634 | normal-large | 2.7498 | 2.5461 | 171.60 | 185.33 | 178.20 |
| candidate 7b9c634 | complex-small | 0.1012 | 0.1398 | 19.90 | 14.40 | 16.71 |
| candidate 7b9c634 | complex-medium | 0.6493 | 0.9109 | 82.69 | 58.94 | 68.82 |
| candidate 7b9c634 | complex-large | 2.9694 | 4.9735 | 132.42 | 79.06 | 99.01 |

E2E = 两次有效 payload 字节数 × 8 / (PUT 秒 + GET 秒)。
两个冻结版本均含后来撤回的首次 Read 限流，不等同当前工作分支组合。
保留全部慢样本；重叠阶段不能相加，端口标称速率不证明同时使用全部网卡。
最终验收仍需同一源码、同节点六组四轮、包含首轮、关闭 profiling。

[完整脱敏证据](data/2026-12-10-snapshot-hugepage-results.json)。
