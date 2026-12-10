# 同节点双传输六组吞吐

源码 2ec7eaf；两种传输各六组、每组四轮，包含首轮，关闭 profiling。
原 scripts/performance_test/perftest.py 未修改。16 SU、双节点、全部 payload 远端，
connection_mode=ready，GET 包含返回结果的完整释放；使用原始公共 KV API 计时。

## 环境与可比范围

- 两节点各 8 张 L20Z，x86_64；每节点申请 64 CPU、512000 MiB 内存。
- 每节点 8 × 200 Gb/s ConnectX-7 RoCE v2 接口，容器暴露 mlx5 VF。
  这是可见接口数量和端口标称速率，不代表聚合实测带宽或实际使用的 rail 数量。
- Python 3.13.12、PyTorch 2.15.0+cpu、Ray 2.61.0、TensorDict 0.14.3、UCX 1.23.0；release 构建。
- 两端 THP=never、THP defrag=never，基础页 4 KiB。本轮未修改系统页面策略。
- ZMQ/TCP 与 UCX/RDMA 在同一对物理节点依次执行，每种传输使用独立客户端与存储。
  两种传输之间的节点、页面、软件及资源条件已核验一致；后台负载和先后顺序未独立控制。
- 同为 L20Z 不能证明页面策略和网卡呈现方式相同；不能将本轮直接当作此前
  THP 开启、PF 环境的重构前后对照，亦不能据此单独归因某项实现的收益或退化。
- 原读取预算 256 MiB / 256 operations、合并粒度 8 MiB、最大 RMA/RNDV rails=8；
  Ray 每节点 32 CPU、对象存储 4 GiB，OMP/MKL/OpenBLAS 单线程。未增加预热或更改负载。

Gb/s 为十进制，按 CSV 记录的实际字节重新计算；原脚本的 GB 列使用 GiB。
E2E = 2 × payload 字节 × 8 ÷ (PUT 秒 + GET 秒) ÷ 10^9。
均值为四个逐轮速率的算术平均；耗时列也独立取均值。

## 负载

| 尺寸 | Batch | Fields | Sequence |
|---|---:|---:|---:|
| Small | 1024 | 9 | 8192 |
| Medium | 4096 | 15 | 32768 |
| Large | 8192 | 18 | 100000 |

普通与 Complex 使用相同的三组尺寸；Complex 的字段类型及数据生成沿用原测试脚本。
逐组 payload 字节数和完整参数保留在 JSON 中。

## 四轮平均（包含首轮）

| 传输 | 负载 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s |
|---|---|---:|---:|---:|---:|---:|
| ZMQ/TCP | normal-small | 0.1585 | 0.1398 | 15.39 | 17.38 | 16.32 |
| ZMQ/TCP | normal-medium | 3.0334 | 3.7566 | 21.27 | 17.16 | 18.98 |
| ZMQ/TCP | normal-large | 17.2229 | 25.9138 | 27.43 | 18.22 | 21.88 |
| ZMQ/TCP | complex-small | 0.1700 | 0.1507 | 12.17 | 13.94 | 12.97 |
| ZMQ/TCP | complex-medium | 1.9895 | 3.3582 | 27.13 | 16.09 | 20.18 |
| ZMQ/TCP | complex-large | 13.0370 | 23.3891 | 30.26 | 16.85 | 21.62 |
| UCX/RDMA | normal-small | 0.0687 | 0.1198 | 44.96 | 20.69 | 27.60 |
| UCX/RDMA | normal-medium | 0.8425 | 0.8120 | 76.84 | 79.48 | 77.98 |
| UCX/RDMA | normal-large | 4.9146 | 5.7883 | 96.26 | 81.53 | 88.24 |
| UCX/RDMA | complex-small | 0.0817 | 0.1353 | 25.73 | 15.38 | 19.11 |
| UCX/RDMA | complex-medium | 0.9736 | 1.2308 | 55.48 | 43.73 | 48.76 |
| UCX/RDMA | complex-large | 3.8838 | 7.9014 | 104.21 | 50.06 | 66.94 |

## 首轮

| 传输 | 负载 | PUT 秒 | GET 秒 | PUT Gb/s | GET Gb/s | E2E Gb/s |
|---|---|---:|---:|---:|---:|---:|
| ZMQ/TCP | normal-small | 0.1847 | 0.1584 | 13.08 | 15.25 | 14.09 |
| ZMQ/TCP | normal-medium | 2.9309 | 3.7026 | 21.98 | 17.40 | 19.42 |
| ZMQ/TCP | normal-large | 18.0836 | 25.1934 | 26.09 | 18.73 | 21.81 |
| ZMQ/TCP | complex-small | 0.2228 | 0.2039 | 9.04 | 9.88 | 9.44 |
| ZMQ/TCP | complex-medium | 2.2172 | 3.7336 | 24.21 | 14.38 | 18.04 |
| ZMQ/TCP | complex-large | 14.3562 | 23.4503 | 27.39 | 16.77 | 20.80 |
| UCX/RDMA | normal-small | 0.1367 | 0.1365 | 17.67 | 17.70 | 17.68 |
| UCX/RDMA | normal-medium | 0.9442 | 0.8089 | 68.23 | 79.65 | 73.50 |
| UCX/RDMA | normal-large | 5.3293 | 5.8386 | 88.54 | 80.82 | 84.50 |
| UCX/RDMA | complex-small | 0.1128 | 0.1496 | 17.85 | 13.46 | 15.35 |
| UCX/RDMA | complex-medium | 1.0645 | 1.2172 | 50.44 | 44.11 | 47.06 |
| UCX/RDMA | complex-large | 5.0785 | 7.3101 | 77.43 | 53.79 | 63.48 |

## 核验

双端退出状态、完整归档 SHA256、实际构建源码与 Git 对应关系、扩展哈希一致性、
原始性能脚本哈希、六组预检、16 SU、全远端、ready、四轮数据量、关闭采集均已核验。
两种传输都通过原生存储专项回归；本次没有改动产品代码或测试负载。

[完整逐轮数据与脱敏核验记录](data/2026-12-11-dual-transport-results.json)。
