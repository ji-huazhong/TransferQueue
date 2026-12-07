# 原生依赖包的平台校验

按用户要求更换到两节点、合计八张 GPU 的环境后，实际节点为 Linux aarch64、
64 KiB 基础页、glibc 2.32、CPython 3.13.12。部署仍携带 x86_64 离线依赖，
双端均在安装 Torch 时因 wheel 平台不匹配而失败。该任务没有执行 native
构建、ready 连接准备或四轮性能测量，不能作为吞吐结果。

修复保持一套部署脚本，按架构和 Python ABI 分离二进制依赖包。Rust 扩展使用
完整 CPython API，需要匹配 Python 小版本；UCX 和其他原生库也需要匹配架构。
84 项 Python 依赖保留原版本，其中 60 项复用相同的纯 Python wheel，24 项
选择相同版本的 ARM wheel，并校验发布方摘要。Rust 和 UCX 保留原工具链及源码
版本，UCX 在目标架构构建；目标机器的构建、导入和传输回归仍须实际通过。

新增 [runtime 校验脚本](../scripts/performance_test/check_runtime_bundle.py)，
提交前按目标架构、CPython ABI 和 glibc 检查，安装前按实际解释器再次检查。
清单约束 wheel 集合和 SHA-256；检查同时覆盖 wheel 标签、包内 ELF 及散放的
原生库。普通 `linux_*` 标签不承诺 glibc 兼容，标签与摘要通过不能代替目标平台
上的导入、链接和 RDMA 连通性验证。已有发布流程覆盖两种架构和 Python
3.10–3.14 的 ZMQ wheel；这不代表 UCX 部署矩阵已全部验证。

后续仍只测普通 medium、16 SU、双节点全远端、四轮 PUT/GET，保持负载、并发、
内存额度和计时边界。`connection_mode: ready`、更换运行环境和每节点四张 GPU
是用户明确要求的独立条件变化。新环境的架构、基础页和设备条件与历史 x86_64
测量不同，不能将跨环境差异全部解释为 ready 的收益。修复前的有效基准为
[lazy 四轮](2026-12-07-copy-task-boundaries.md)，修复后的 ready 结果单独记录。

本地验证：CPython 3.12 全量回归 1062 passed、28 skipped；新增校验测试 7 项
通过。compileall、Ruff、部署 shell 语法和 diff 检查通过。两套实际依赖包分别
通过平台、摘要和 ELF 检查，Rust 工具链归档也已核对官方摘要及 ELF 架构。
后续 ARM 双端 UCX 构建、传输回归和四轮测量均已通过，见
[ready 四轮结果](2026-12-07-ready-arm-result.md)。
