# 开发记录

记录可公开的实现变更、验证结果、性能数据和未解决问题。使用按日期命名的记录，
并保留相应源码版本、测试条件及完整轮次；失败和待测项不计为零，也不以最佳轮次代替均值。

最新验收目标为普通 Large 的 PUT、GET 各 **170 Gb/s**、普通 Small 的 PUT、GET
**均超过 30 Gb/s**；Complex Medium 的 PUT、GET 各 **80 Gb/s**，Complex
Large 的 PUT、GET 各 **100 Gb/s**，Complex Small 的 PUT、GET 各
**20 Gb/s**。按同源码、同节点和相同轮次比较，
六组共同检查，避免优化一项却让另一项退化；详见
[当前目标与联合回归约束](2026-12-09-joint-acceptance.md)。
[Rust backend 三项重构及验证](2026-12-11-refactor-validation.md)已完成：
共享物理端点间的客户端资源、统一 PUT 布局准备、用结构化错误码替代文本判断。
线上完整 Python **1,113 passed、31 skipped**，默认 Rust **203 passed、11 ignored**；
原生存储专项 **52 passed、15 skipped**。真实 RDMA 回归和同源码 ZMQ/TCP、UCX/RDMA
六组四轮测量已完成，见[同节点双传输结果](2026-12-11-dual-transport-results.md)。
本次环境为 L20Z、ConnectX-7 VF、THP 关闭；未提供相同环境的重构前版本对照，
因此不能将与历史数据的差异直接归因于重构。

[普通内存复制候选](2026-12-10-ordinary-copy-candidates.md)已冻结。43dcbae
删除未请求页准备时的源页系统调用，完整线上 Python **1,111 passed**；
a3ca420 单独让字符串使用普通复制，已包含在上述完整回归中。E2E 对照待核验，
尚无候选吞吐收益或联合达标结论。

历史记录保留当时的目标与测量，调整目标不计作性能提升。下方按时间逆序
保留各次测量；旧条目的“待验证”等状态描述的是该次记录时点。
[六组首轮诊断与字符串释放归属](2026-12-10-string-ownership.md)已核验。普通 Large
PUT / GET 为 **176.54 / 187.39 Gb/s**；Complex Medium / Large GET 为
**65.73 / 80.58 Gb/s**，仍未联合达标。Large 返回后耗时 **0.948 秒**，130 个
64 MiB 映射释放样本全部与返回字符串内存重叠。原六组首轮 profiling、完整释放计时，
每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2 HCAs**；无产品改动，不作无采集验收。
[完整 GET 释放尾部的映射尺寸证据](2026-12-10-release-regions.md)补充已有采样分析：
Complex Large 的慢释放包含大量 64 MiB 对齐映射的撤销和页回收，
尚未把每个映射归属到具体 Python 对象；本项没有新测量或产品改动。
[按请求字节数分组的六组四轮结果](2026-12-10-read-group-four-rounds.md)已完成双端核验，
关闭 profiling、包含首轮和完整结果释放。候选普通 Large PUT / GET 均值为
**170.28 / 193.07 Gb/s**，但第二轮 PUT 只有 **139.43**；Complex Medium / Large
GET 均值为 **60.51 / 84.60 Gb/s**，仍未联合达标。全部逐轮数据保留。
[同源码 profiling 开关对照](2026-12-10-profiling-control.md)已完整核验。关闭采集的首轮
普通 Small PUT / GET 为 **28.19 / 72.32 Gb/s**，Large 为 **179.33 / 188.09 Gb/s**；
Complex Small 为 **22.47 / 14.18**、Medium 为 **88.25 / 63.92**、Large 为
**111.29 / 87.00 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2 HCAs**。
仍未联合达标；独立分组候选的六组四轮无采集对照正在进行。
[恢复目标页字符串复制后的六组对照](2026-12-10-string-restore-results.md)已核验。
首轮 profiling 的 Complex Medium PUT / GET / E2E 为 **83.71 / 61.76 / 71.07**，
Large 为 **133.19 / 73.97 / 95.12 Gb/s**；每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2**。
Large 最后接收复制后仍有 1.612 秒，API 返回后完整释放另有 1.311 秒；
原生释放仅覆盖其中约 0.096 秒。六组四轮无采集验收继续，不能将阶段变化当作达标。
[按请求字节量收缩 Read 分组的候选](2026-12-10-read-group-volume.md)复用既有准入粒度，
减少字节量较少请求的独立传输分组；默认 Rust **202 passed、11 ignored**，
重建扩展及 compileall 通过；线上完整 Python **1,111 passed、30 skipped**。
候选真实 UCX 与六组四轮无采集 E2E 尚待完成。
[发送缓冲大页提示六组结果](2026-12-10-snapshot-hugepage-results.md)已完整核验。
候选 PUT / GET / E2E：普通 Small **24.67 / 22.47 / 23.52**、Medium
**122.44 / 150.51 / 135.03**、Large **171.60 / 185.33 / 178.20**；Complex
Small **19.90 / 14.40 / 16.71**、Medium **82.69 / 58.94 / 68.82**、Large
**132.42 / 79.06 / 99.01 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2**，
原六组首轮 profiling，完整结果释放计时；仍未联合达标。
[字符串源页复制对照](2026-12-10-string-source-results.md)发现 Medium/Large
复制及完整 GET 回退；de6821d 已恢复目标页复制，线上默认 Rust
**201 passed、11 ignored**，完整 Python **1,111 passed、30 skipped**，
compileall 通过。上述表格对应恢复前的冻结源码；新组合真实 UCX 验证与
E2E 待完成，正式六组四轮无采集验收仍未完成。

[发送快照前缀复制对照](2026-12-10-snapshot-prefix-results.md)已完整核验。
候选 PUT / GET / E2E：普通 Small **16.01 / 21.84 / 18.48**、Medium
**107.59 / 170.96 / 132.07**、Large **174.27 / 199.52 / 186.04**；Complex
Small **16.62 / 13.46 / 14.87**、Medium **72.27 / 67.18 / 69.63**、Large
**131.75 / 78.99 / 98.77 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2**，
原六组首轮 profiling，完整 GET 释放计时。Complex Large PUT 减少约 0.784 秒，
快照复制并集 2.678 → 1.761 秒；GET 增加约 0.601 秒，主要伴随返回后更多
堆空间回收。两个 Small 的慢 GET 仍集中在 Read 等待，联合目标未完成。
两版冻结源码均保留后来撤回的首次 Read 限流，不能当作当前组合的验收。
[首次 Read 与逐组包装对照](2026-12-10-initial-read-results.md)已完整核验。
候选 PUT / GET / E2E：普通 Small **16.19 / 20.07 / 17.92**、Medium
**110.91 / 152.91 / 128.56**、Large **164.54 / 178.63 / 171.30**；Complex
Small **16.05 / 24.61 / 19.43**、Medium **70.77 / 69.11 / 69.93**、Large
**109.53 / 96.48 / 102.59 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2**，
原六组首轮 profiling，包含完整释放。首次只提交一笔确实生效，但 Small
仍有约 **91 / 95 ms** 的首笔／后续等待，已撤回该限制。Large GET 的
**0.889 秒**改善中 **0.856 秒**来自返回后阶段缩短，不能归为调度收益。
保留逐组包装；两端 UCX 专项各 **37 passed**。新组合及四轮验收仍待完成。
[发送快照的大页提示候选](2026-12-10-snapshot-hugepage-advice.md)将已有提示
补到缓冲池首次分配，覆盖原容量及注册尾部，不增加容量或触碰宿主配置。
历史 16 个 Complex Small 样本的 map、发送提交锁等待并集中位数为
**34.662 / 35.798 ms**，两者交集中位数 **27.936 ms**；不能把时间重叠
当作确定可省耗时。默认 Rust **192 passed、4 ignored**；六组对照已提交，
完整 Python **1,105 passed、36 skipped**。真实后端验证待完成，尚无候选 E2E 数据。
[字符串源页复制候选](2026-12-10-string-source-copy.md)复用已有源页读取
路径，将已接收的列复制为普通 Python 字符串，检验逐个目标页获取的成本。
没有新增配置或预算，默认 Rust **192 passed、4 ignored**，Python 原生／
存储专项 **50 passed、14 skipped**，完整 Python **1,105 passed、36 skipped**。
同节点六组首轮对照已提交，Linux/UCX 和 E2E 待完成，尚无性能收益结论。
[字符串编码缓冲的生命周期核对](2026-12-10-string-buffer-lifetime.md)确认：
已核验基线中，Complex Medium / Large 的 **2.68 / 19.66 GB** 编码缓冲
均在各自列组解码结束前释放。仍有编码列到独立 Python 字符串的复制；
单纯提前释放不减少这份工作。本项为旧轨迹分析，没有新增吞吐或产品改动。
[Small 控制请求的离线拆分](2026-12-10-controller-request-prefix.md)将一笔
Complex Small 元数据调用的 **89.813 ms** 定位到发送前 **87.595 ms**。
该时间不能归因于远端控制器计算；实际协程线程尚缺采样，已准备更细的
socket 与消息构造观测，功能回归 **13 passed**。这是既有基线的分析，
没有新增吞吐或已验证的产品优化。
[发送快照的已写前缀](2026-12-10-snapshot-written-prefix.md)候选保留复用
缓冲中已写部分的覆盖路径，仅为增长尾部准备页面，避免长度稍增就将整批
视为未初始化。资源与预算不变；默认 Rust **192 passed、4 ignored**，
完整 Python **1,105 passed、36 skipped**。尚无候选 E2E 数据，
Linux/UCX 待验证；两版仅改复制执行器的六组首轮对照已提交，尚无新吞吐。
[限制首次 Read 提交的候选](2026-12-10-initial-read-submission.md)先等待一笔
真实读取完成，再填充已有流水线，检验首次集中提交与慢完成的关系；不增加
预热数据或修改资源预算，尚无性能结论。真实 UCX 和六组对照仍待完成。
[逐组完成存储 Tensor 包装](2026-12-10-column-storage-assembly.md)把已有
转换移到完整列解码时，减少全部传输结束后的串行工作；没有增加数据复制或
选路分支。新阶段遗漏原生登记，首轮采集对照的候选六组均预检失败，没有
有效吞吐。已补登记和真正开启 tracing 的 GET 回归，修复后专项通过；
完整 Python **1,105 passed、36 skipped**，远端重测待完成。
该次基线六组已独立核验并保留所有慢样本；
不把基线结果或此前关闭采集的回归当作候选性能验证。
[页面准备与复制协调对照](2026-12-10-page-preparation-coordination.md)已完成
双端核验。候选 PUT / GET / E2E：普通 Small **16.09 / 18.38 / 17.16**、
Medium **111.39 / 158.16 / 130.71**、Large **176.86 / 180.11 / 178.47**；
Complex Small **15.84 / 16.39 / 16.11**、Medium **70.82 / 67.68 / 69.21**、
Large **105.97 / 82.50 / 92.77 Gb/s**。每节点 **8 × 200 Gb/s ConnectX-7
PF RoCE v2 HCAs**，16 SU、ready、全远端、首轮 profiling，包含完整释放。
Large 字符串分配 **348 → 111 ms**，完整 GET 仅减少 **27 ms**；普通 Large
GET 与 Complex Small GET 更慢，联合目标未完成。撤回字符串页面填充和
协调锁，保留原有 THP 与输出缓冲页面处理；双端 UCX 专项各 **36 passed**。
六组四轮、关闭 profiling 的正式验收仍待完成。
[按独立分配回退的修复](2026-12-10-scoped-page-fill-fallback.md)已完成双端
Linux/UCX 与六组首轮核验。`555d87f` 的 PUT / GET / E2E：普通 Small
**15.72 / 19.24 / 17.30**、Medium **109.59 / 159.28 / 129.85**、Large
**164.39 / 191.05 / 176.72**；Complex Small **15.07 / 23.71 / 18.43**、
Medium **64.95 / 65.62 / 65.28**、Large **106.31 / 88.74 / 96.73 Gb/s**。
每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2**，16 SU、ready、全远端、
首轮 profiling，包含完整结果释放。Large 实际填充 **19.45 GB**，字符复制
**1.021 → 0.935 秒**，但页面准备仍 **0.879 秒**，完整物化增加。
完整 GET 变快主要伴随更多空闲 arena 保留、释放缩短，尚未证明联合收益；
普通 Large PUT 与其余未过线方向均保留。本地 Rust **192 passed、4 ignored**，
完整 Python **1,104 passed、36 skipped**；六组四轮无采集验收仍未完成。
[字符串私有页面填充对照](2026-12-10-shared-string-page-fill.md)已完整核验。
`c4af400` 的 PUT / GET / E2E：普通 Small **15.72 / 18.02 / 16.79**、Medium
**112.60 / 165.72 / 134.09**、Large **170.82 / 181.04 / 175.78**；Complex
Small **13.62 / 17.15 / 15.18**、Medium **72.94 / 64.32 / 68.36**、Large
**83.05 / 86.48 / 84.73 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2**，
16 SU、ready、全远端、首轮 profiling，包含完整结果释放。两端候选 UCX
专项各 **36 passed**。Medium / Large 每列碰到已存在的页后整体回退，
页面准备 **30 / 831 ms** 没有换来有效填充，字符串物化反而增加。
Large GET 的变快主要伴随释放缩短，PUT 明显更慢；本候选没有证明联合
收益。正在缩小复制失败后的回退范围，后续修复尚无 E2E；四轮验收仍未完成。
[反向顺序与分配器观测](2026-12-10-buffer-admission-reverse.md)已完整核验。
候选 PUT / GET / E2E：普通 Small **16.36 / 19.15 / 17.65**、Medium
**116.38 / 155.79 / 133.23**、Large **171.08 / 187.34 / 178.84**；Complex
Small **17.06 / 12.04 / 14.12**、Medium **70.80 / 67.56 / 69.14**、Large
**93.10 / 91.22 / 92.15 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2**，
16 SU、ready、全远端、首轮 profiling，包含完整结果释放。本次 Large GET
慢尾部出现在基线：**1.234 / 0.377 秒**，原生 Tensor 回收均约 **80 ms**。
两版独立映射均减少 12 个；字符串构造增加 arena，尾部 arena 分别缩小
约 **18.012 / 4.854 GB**，不是每个字符串单独映射。保留更多空闲堆的快样本
不计作稳定的释放优化；联合目标及六组四轮无采集验收仍未完成。
[提前领取缓冲的六组对照](2026-12-10-buffer-admission-results.md)已完整核验。
候选 PUT / GET / E2E：普通 Small **18.80 / 18.32 / 18.56**、Medium
**111.16 / 156.26 / 129.90**、Large **171.41 / 187.20 / 178.96**；Complex
Small **16.71 / 24.70 / 19.93**、Medium **74.01 / 61.30 / 67.06**、Large
**107.19 / 75.85 / 88.84 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF RoCE v2**，
原六组首轮 profiling，包含完整结果释放。Large 新分配 31 → 11、硬件注册
248 → 88，但完整 PUT 未改善；Complex Large GET 增加约 1.236 秒，其中
约 0.999 秒来自返回后释放。候选尚未证明联合收益，继续核对物化及解除映射。
[缓冲准入候选的构建失败与已完成基线](2026-12-10-buffer-admission-build-failure.md)：
双端产品扩展构建成功，但 UCX 专属诊断漏改了可变 Work 调用，测试编译失败；
该次候选没有吞吐结果。两行修复后的 UCX 重试已完成，结果见上方最新记录。基线子阶段已独立
核验，普通 Large PUT / GET 为 **170.38 / 99.61 Gb/s**、Complex Large
**102.19 / 75.14 Gb/s**；完整六组及慢样本保留。父任务仍记为失败，不能归因
优化收益，也不替代此前成功对照。
[反向顺序六组复核](2026-12-10-reverse-routing-results.md)已完成双端核验。
该轮候选 PUT / GET / E2E：普通 Small **16.12 / 18.19 / 17.09**、
Medium **106.85 / 148.32 / 124.21**、Large **160.88 / 127.02 / 141.96**；
Complex Small **15.90 / 13.61 / 14.67**、Medium **66.42 / 65.36 / 65.89**、
Large **82.32 / 79.46 / 80.87 Gb/s**。每节点 **8 × 200 Gb/s ConnectX-7 PF，
RoCE v2 HCAs**，16 SU、ready、全远端、首轮 profiling，包含完整结果释放。
取值简化的 Complex Large PUT 连续两次更慢，新分配再次由基线 23 增至
候选 39 次，不能以准备减少几十毫秒替代联合收益。普通 Large GET 的快慢
随执行顺序反转，并伴随实际页类型和回收成本变化；当前稳定性仍未达标。
[发送缓冲准入空档的轨迹回放](2026-12-10-put-buffer-admission.md)发现：
取得容量额度后，缓冲仍留在空闲缓存直至调用线程重新取得 GIL 并完成源计划；
这期间可能被归还压力淘汰。六组两版的原顺序回放与全部命中／未命中记录一致。
提前领取缓冲的模拟不增加预算，当时尚无修复版 E2E；Small 的模拟分配数不变，
不能据此宣称解决其主要瓶颈。最小修复已应用，保持原预算与注册范围；
本地 Rust **192 passed、4 ignored**，Python **1,104 passed、36 skipped**。
原基线与修复组合的真实 UCX 和六组 E2E 已完成，结论见上方最新记录。
[对象行取值的独立六组对照](2026-12-10-scalar-routing-results.md)已完成双端核验。
最近完整核验的候选 PUT / GET / E2E：普通 Small **15.65 / 20.43 / 17.72**、
Medium **112.28 / 163.93 / 133.28**、Large **172.20 / 191.24 / 181.22**；
Complex Small **15.41 / 13.77 / 14.54**、Medium **70.78 / 68.26 / 69.50**、
Large **105.04 / 96.71 / 100.70 Gb/s**。每节点 **8 × 200 Gb/s ConnectX-7
PF，RoCE v2 HCAs**，16 SU、ready、全远端、首轮 profiling，包含完整结果释放。
Complex Large 路由准备减少约 30 ms，但新分配由 25 增至 39 次，完整 PUT
增加约 107 ms；Small GET 下降主要落在 Read 等待。普通 Large GET 的改善
伴随实际页类型及释放耗时变化，不能归功于 PUT 改动。当前没有证明联合
收益，保留全部下降样本；反向顺序复核已完成，详见上方最新记录。
双端候选 UCX 专项各 **36 passed**；六组四轮无采集验收仍未完成。
[逐列提前释放的六组对照](2026-12-10-column-ownership-results.md)已完成双端核验，
候选已撤回。候选 PUT / GET / E2E：普通 Small **17.58 / 18.53 / 18.04**、
Medium **118.88 / 166.65 / 138.77**、Large **176.60 / 186.74 / 181.53**；
Complex Small **15.74 / 15.23 / 15.48**、Medium **68.64 / 61.99 / 65.15**、
Large **103.18 / 79.09 / 89.54 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF，
RoCE v2 HCAs**，16 SU、ready、全远端、首轮 profiling，包含完整结果释放。
Complex Medium / Large GET 分别增加约 **75 / 814 ms**，其中返回后阶段
增加约 **64 / 745 ms**；原生输出释放不能解释全部增加。Small Read 等待
仍波动；没有证明整体收益，恢复原组所有权，不把局部释放提前当作优化成功。
历史快慢样本全部保留；上述数字不属于撤回后的源码，也不是最终四轮验收。
[一维对象列按行取值候选](2026-12-10-scalar-object-routing.md)减少 PUT 准备中
逐行递归转换和批维度检查，保留对象引用及多维列表语义。专项 **32 passed、
5 skipped**，完整 Python **1,104 passed、38 skipped**；独立真实 UCX 和六组
E2E 已完成，结果与限制见上方最新记录。
[相同源码六组复测](2026-12-09-identical-source-control.md)已完成双端核验，
两遍均为 `4f84907`，不是产品优化对照。Small GET **18.56 / 59.78 Gb/s**，
Complex Medium GET **69.02 / 65.37 Gb/s**，Complex Large GET **98.73 /
80.95 Gb/s**；Large 后一遍增加约 **0.875 秒**，其中返回后释放增加
**0.793 秒**。Small 快慢仍与 Read 提交后等待及端口重传共同出现。
普通 Large 两遍双向首轮过线，但 Small 稳定性和 Complex 目标仍未完成。
完整六组 PUT / GET / E2E 与下降样本均保留，不能以局部或合计收益掩盖退化。
每端 **8 × 200 Gb/s ConnectX-7 RoCE v2 HCAs**，16 SU、ready、全远端、
首轮 profiling；两遍两端 UCX 专项各 **34 passed**。
[逐列转移接收缓冲所有权候选](2026-12-09-column-ownership.md)的历史实现说明
继续保留；其联合对照和撤回依据见上方最新记录。
[恢复统一分组后的六组对照](2026-12-09-restored-group-profile.md)已完成双端核验。
`014490f` 的 PUT / GET / E2E：普通 Small **16.38 / 17.71 / 17.02**、
Medium **112.81 / 146.55 / 127.49**、Large **171.54 / 198.43 / 184.01**；
Complex Small **16.30 / 16.19 / 16.25**、Medium **63.77 / 64.95 / 64.36**、
Large **104.27 / 98.77 / 101.44 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7
RoCE v2 HCAs**，16 SU、ready、全远端，首轮 profiling，GET 包含完整结果释放。
候选双端 UCX 专项各 **52 passed**；本地 Python **1,099 passed、35 skipped**。
Complex Medium 形状提取 **117 → 10 ms**，完整 PUT **939 → 842 ms**；
Small Read 等待仍波动，Large GET 的改善主要来自结果释放缩短，不能全计为
源码收益。普通 Small GET、Complex Medium 双向、Complex Large GET 未过线，
六组四轮无采集验收仍待完成。[上次失败及测试修正](2026-12-09-restored-group-validation.md)
完整保留，未用后续成功改写历史失败。
[变长列路由行视图候选](2026-12-09-nested-row-views.md)直接从公开缓冲元数据
创建相同行视图，减少逐行 Python 检查，保持 parser 列表与数据所有权语义。
专项 **30 passed、4 skipped**；全量 **1,098 passed、35 skipped**，另有一个
Ray 启动阶段的系统进程读取错误，原环境独立复验通过。后续完整本地回归及
组合 E2E 已通过上方核验，路由准备的完整变化见最新对照；该改动不在此前
形状提取对照中，也不改变分组、并发或预算。
[变长列形状提取候选](2026-12-09-jagged-schema.md)直接使用公开长度元数据，
减少 PUT 前后创建行视图的重复工作。完整 Python **1,088 passed、35 skipped**；
六组同节点首轮 profiling 已核验，候选双端专项均 **41 passed**。
Complex Medium / Large 的两次形状提取分别由 **118 → 11 ms、411 → 162 ms**。
测量组合仍含对象列独立完成，其 PUT / GET / E2E：普通 Small **16.33 / 18.55 /
17.37**、Medium **99.98 / 152.45 / 120.76**、Large **169.50 / 202.87 / 184.69**；
Complex Small **16.13 / 12.84 / 14.30**、Medium **69.39 / 65.44 / 67.36**、
Large **105.88 / 103.93 / 104.90 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7
RoCE v2 HCAs**，16 SU、ready、全远端，GET 包含完整结果释放。
Large 的收益未抵消 Medium GET 连续两次回退：保留形状提取，撤回对象列强制
拆组，恢复统一分组。该组合不计作联合通过，表中数据不属于恢复后的新版本。
最近关闭 profiling 的[六组首轮与请求等待诊断](2026-12-09-request-wait-profile.md)已完整核验。
同源码关闭 profiling 的 PUT / GET / E2E：普通 Small **17.47 / 18.89 /
18.15**、Medium **107.66 / 164.10 / 130.02**、Large **171.18 / 187.63 /
179.03**；Complex Small **15.94 / 14.74 / 15.32**、Medium **56.57 / 64.02 /
60.06**、Large **103.51 / 93.83 / 98.43 Gb/s**。每端 **8 × 200 Gb/s
ConnectX-7 PF，RoCE v2**，16 SU、ready、全远端，GET 包含完整结果释放。
普通 Large 和 Complex Large PUT 仅本次首轮过线；Small GET、Complex Medium
双向、Complex Large GET 以及最终四轮稳定性尚未达标或未验收。开启采集的
完整对照、回退和限制一并保留；Small 慢 Read 在关闭采集时同样存在。
后续将三种 Complex 规模与普通数据一起核对，记录完整 API、准备、注册、
复制及对象构造。Small / Large 最近完整四轮仍来自
[六组旧版基线](2026-12-09-six-case-baseline.md)，不能用 Medium 的局部优化
或首轮诊断代替它们在当前源码下的实测。
[对象列独立完成候选](2026-12-09-independent-object-columns.md)拆开对象列
的接收与解码边界，现已撤回，保留两次完整对照。恢复后的完整 Rust
**191 passed、4 ignored**，Python **1,099 passed、35 skipped**，扩展已重建；
恢复组合的最新六组 E2E 见上方记录。纯 Tensor 分组不变；
六组同节点首轮 profiling 已完整核验，双端 UCX 专项各 **34 passed**。
Complex Large PUT / GET / E2E 为 **99.79 / 103.47 / 101.60 Gb/s**，
但 Complex Medium 为 **56.84 / 63.07 / 59.79 Gb/s**，低于基线。
每端 **8 × 200 Gb/s ConnectX-7 RoCE v2 HCAs**。对象解码空档缩小同时，
字符串分配增大、最后 Tensor 复制更晚；候选未通过联合性能验收，
不能以 Large GET 过线掩盖 Medium 下降。逐轮数据与完整释放边界均保留。
[六组全流程核对](2026-12-09-global-flow-and-admission.md)已完成，
[准入让位候选](2026-12-09-waiting-payload-admission.md)撤回：普通 Large
PUT **149.82 → 166.77 Gb/s**，但 Complex Large PUT **106.85 → 97.44 Gb/s**，
后者复制、注册区间同时增加。Complex Large GET 最后 payload 复制到
API 返回仍为 **1.51 秒**，返回后结果释放另占 **0.51 秒**；不把局部
计数下降或单项改善视为整体收益。完整六组前后结果、顺序边界、波动和
生命周期证据均保留；待提交旧包作废，对象列候选需重新冻结后验证。
普通 Large 170 Gb/s 对应每方向 2.775642 秒，历史目标和测量保持原归属。
[Tensor 行视图按存储所有者复用](2026-12-09-storage-owner-preparation.md)
已完成同节点首轮对照及双端核验。Complex Medium 准备累计 CPU **75.4 →
72.6 ms**，但新分配与注册增加，尚未证明 E2E 收益；保留局部简化。
候选 PUT / GET / E2E：Small **16.55 / 18.79 / 17.60**、Medium **114.21 /
161.08 / 133.65**、Large **163.13 / 189.22 / 175.21**、Complex Medium
**55.28 / 64.45 / 59.51 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，
16 SU、ready、双节点全远端、首轮 profiling，GET 包含结果释放。Large PUT、
Small GET、Complex Medium 双向 **80 Gb/s**及六组四轮无采集验收仍未达标或未完成。
完整 Python **1,081 passed、35 skipped**；双端候选 UCX 专项各 **34 passed**。
继续检查 PUT 缓冲复用及注册波动，并用同源码对照核实 profiling 的影响。
[对象物化参与连续列分组](2026-12-09-object-aware-groups.md)已完成同节点
首轮对照及双端核验，候选已撤回。Complex Medium GET **67.21 → 68.29 Gb/s**，
仅改善 1.6%，首次对象解码未提前，最后 Read 与输出复制结束晚约 115 ms。
原分组 PUT / GET / E2E：Large **173.92 / 193.74 / 183.30**，Small
**16.49 / 20.87 / 18.42**，Medium **110.94 / 171.76 / 134.81**，Complex
Medium **58.16 / 67.21 / 62.36 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7
PF，RoCE v2**，16 SU、ready、双节点全远端、首轮 profiling。Small 和
Complex 目标未达到，最终六组四轮无采集验收仍待完成。
[Read 提交间推进 UCX](2026-12-09-read-refill-progress.md)已完成同节点对照和
双端核验，候选已撤回：Small 最长 Read **92.4 → 97.3 ms**，未解决长尾。
候选 PUT / GET / E2E：Small **16.11 / 18.97 / 17.43**、Medium **96.19 /
152.87 / 118.08**、Large **166.97 / 198.93 / 181.56**、Complex Medium
**61.90 / 57.56 / 59.65 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，
条件同上。Large PUT 基线仅 130.73 Gb/s，当前仍有明显波动，不能声称稳定达标。
双端 UCX 专项各 **32 passed**。恢复原推进逻辑，保留已验证的所有权边界；
上述测量不包含后续 Python 存储所有者复用改动，也不是六组四轮最终验收。
[字符串分配与复制等待对齐](2026-12-09-object-allocation-waits.md)补充分析
既有产物：原分组首列分配 **127.6 ms**、线程 CPU **21.9 ms**；多次采到
`mprotect` 等待映射写锁，同时有输出复制缺页。尚未取得锁持有者，不能将
全部等待归为某个复制系统调用，也不是一项新的吞吐结果。
[对象行包装函数诊断](2026-12-09-object-call-profile.md)已完整核验：5 列、
20,480 个行对象触发约 100 万次调用；原阶段采集的包装 **241.9 ms** 内包含
全代 GC **113.1 ms**。同源码 Complex Medium PUT / GET / E2E 为 **59.63 /
66.14 / 62.72 Gb/s**；增加 cProfile 后为 **56.38 / 48.09 / 51.91 Gb/s**，
后者只用于定位调用成本。每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。
没有新增产品收益；后续对象物化分组候选已完成对照并撤回，见上方记录。
[Small Read 协议诊断](2026-12-09-small-read-protocol.md)已完整核验：最长
请求的 8 个片段在约 15 μs 内提交，最慢片段等待 CQ 完成约 **100.25 ms**，
期间最大轮询间隔约 **41 μs**。等待已定位到提交之后，设备、PCIe、网络及
固件原因仍待区分。同源码重建原始 UCX / 增加观测的 Small PUT、GET、E2E
分别为 **16.30 / 18.48 / 17.32** 和 **16.16 / 18.15 / 17.10 Gb/s**；每端
**8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。这次只有诊断，没有新的性能收益。
[PUT 只借用当前分块的变长行](2026-12-09-selected-put-rows.md)已完成双端
Linux/UCX 回归及同节点首轮核验，保留实现。Complex Medium 的源布局准备
累计 CPU **114.3 → 15.1 ms**；PUT / GET / E2E 为 **58.39 / 67.17 / 62.48
Gb/s**，PUT 比本轮基线提高 **6.0%**。普通 Small 为 **16.36 / 19.34 / 17.73
Gb/s**，Medium 为 **103.00 / 163.17 / 126.28 Gb/s**，Large 为 **169.18 /
196.84 / 181.96 Gb/s**。每节点 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，
16 SU、双节点全远端、ready，开启 profiling，GET 包含完整结果释放。
Large PUT、Small GET 及 Complex 的 **0.9 倍**均未达标；Complex 双向比例为
**56.7% / 41.2%**。普通 PUT 的回退和阶段证据全部保留，顺序对照不能隔离
所有运行波动。完整本地 Rust **191 passed、4 ignored**，候选扩展专项 Python
**13 passed、4 skipped**，全量 Python **1,079 passed、35 skipped**。
六组四轮关闭 profiling 的最终验收仍待完成。
[页面驻留查询对照](2026-12-09-advised-page-copy.md)已完成双端 Linux/UCX
回归和同节点首轮四组核验，候选已撤回。两版均未出现 THP fault 回退，
未验证预期收益；新增查询没有改善 PUT 或 Small、Complex 目标，恢复本轮
基线的复制实现。基线 PUT / GET / E2E：Large **170.59 / 187.73 / 178.75
Gb/s**，Small **15.80 / 17.90 / 16.78 Gb/s**，普通 Medium **108.47 / 147.39 /
124.97 Gb/s**，Complex Medium **54.92 / 66.55 / 60.18 Gb/s**。每端 **8 ×
200 Gb/s ConnectX-7 PF，RoCE v2**，THP=`madvise`。候选普通 GET 的观测改善
及全部回退均保留；顺序对照不能隔离所有运行波动。Large 本轮首轮达标，
Small GET、complex 的 0.9 倍及六组四轮关闭 profiling 的验收仍未完成。
候选本地 Rust **191 passed、4 ignored**、Python **1,075 passed、35 skipped**；
两端实际 Linux 基线 **190 passed、5 ignored**，候选 **191 passed、5 ignored**。
恢复后本地完整 Rust **191 passed、4 ignored**、Python **1,075 passed、35 skipped**。
[等待 ready endpoint 完成 flush](2026-12-09-ready-endpoint-flush.md)的候选
已加入，沿用初始化总超时，不增加预热数据或资源。回查 34 个 Small 样本，
无客户端端口重传增量的 13 个样本 GET 为 34.40–39.18 ms，其余 21 个
为 55.02–135.30 ms；这是跨运行相关性，尚未证明因果或 flush 的收益。
完整本地 Rust **192 passed、4 ignored**，重建扩展后的 Python
**1,075 passed、35 skipped**；双端 UCX 与同节点对照已完成。候选 Small
PUT / GET / E2E 为 **26.59 / 18.38 / 21.73 Gb/s**，Large 为 **105.52 /
189.80 / 135.63 Gb/s**，Complex Medium 为 **35.21 / 68.46 / 46.50 Gb/s**。
每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。8 个 reader endpoint flush
均成功后仍出现 **100.85 ms** 的 Read，不能将慢请求继续归为该准备步骤
缺失，也未证明吞吐收益。本次两版仍含随后撤回的增长注册策略。
[按有效数据增长扩展发送注册](2026-12-09-growth-triggered-registration.md)
已完成同节点首轮对照和双端核验，候选已撤回。Complex Medium 的缓存命中
请求重新触发 128 次硬件注册，PUT 从 **47.98 降至 38.21 Gb/s**；普通
Medium 从 **100.08 降至 75.87 Gb/s**，Large 从 **114.88 降至 106.29 Gb/s**。
Small PUT 的改善不足以抵消回退，恢复已准入容量的稳定注册范围；后续
endpoint flush 保留，恢复后的组合性能见上方页面驻留对照。每端 **8 × 200 Gb/s
ConnectX-7 PF，RoCE v2**。恢复后 Rust **191 passed、4 ignored**，扩展重建后
Python 全量 **1,075 passed、35 skipped**；历史失败、GET 波动和未达标结果
均保留在记录中。
[合并字符串列的分配与复制调度](2026-12-09-column-string-materialization.md)
删除试探性分配和小块循环，复用已有复制池处理最终字符串。完整 Rust
191 passed、4 ignored；重建扩展后的完整 Python **1,075 passed、35 skipped**。
同节点对照与双端核验完成：Complex Medium PUT / GET / E2E 为 **43.49 /
65.70 / 52.34 Gb/s**，普通 Medium 为 **105.06 / 166.09 / 128.71 Gb/s**，
complex 双向比例 **41.4% / 39.6%**，未达到当前 0.9 倍目标。字符串构造
减少约 28 ms，但首个解码晚约 39 ms，完整 GET 尚未改善；保留简化实现，
继续核对 Read 等待和组装。Small PUT / GET 为 **16.46 / 18.38 Gb/s**，
Large 为 **176.78 / 193.46 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF，
RoCE v2**，首轮 profiling，六组四轮无采集验收仍待完成。
[稳定 PUT 发送缓冲的注册范围](2026-12-09-stable-source-registration.md)
将已按容量计费的快照映射到稳定边界，分片合计范围不超过原分配容量，
发送仍限于有效字节。完整 Rust **191 passed、4 ignored**，重建扩展后的
Python 全量 **1,074 passed、35 skipped**；双端 Linux/UCX 验证及同节点
对照核验通过。Complex Medium PUT / GET / E2E 为 **52.59 / 67.01 / 58.93
Gb/s**，普通 Medium 为 **111.13 / 154.38 / 129.23 Gb/s**，complex 双向
比例 **47.3% / 43.4%**。Complex PUT 提高 24.1%，缓存命中后的额外硬件
注册 **112 → 0**；但首次注册备用容量增加了 Small PUT 的缺页与等待。
普通 Small PUT / GET 为 **16.95 / 18.90 Gb/s**，Large 为 **146.22 / 194.37
Gb/s**，Small GET 和 Large PUT 未达标。Large 注册和复制均有增长，尚未
完全解释回退。每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，首轮 profiling，
六组四轮无采集验收仍待完成，不能只按 complex 收益判断整体达标。
[复用相邻容量的 PUT 快照](2026-12-09-neighbor-capacity-reuse.md)继续减少
较短请求的地址更换，仍按实际容量计入原预算。完整 Rust **189 passed、
4 ignored**，包含首次失败及重跑的说明；Python 全量 **1,074 passed、
35 skipped**。同节点双版本对照和双端核验完成：Complex Medium 的
PUT / GET / E2E 为 **40.81 / 69.58 / 51.45 Gb/s**，普通 Medium 为
**117.54 / 160.74 / 135.78 Gb/s**，complex 双向比例为 **34.7% / 43.3%**。
Complex PUT 比本轮基线提高 15.7%，新分配 32 → 20、源硬件注册 424 → 280，
但仍有 120 次注册发生在缓存命中的请求内。普通 Small GET **18.54 Gb/s**，
Large PUT / GET **158.85 / 194.78 Gb/s**，Small GET 和 Large PUT 未达标。
Large 的容量计费相同，变慢主要出现在复制；NUMA 采样变化仍需进一步解释。
每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，首轮 profiling，非最终验收。

[按实际容量计费的 PUT 快照复用](2026-12-09-put-capacity-classes.md)候选
`2477b40` 已通过完整 Rust **187 passed、4 ignored**。Python 全量
**1,074 passed、35 skipped**；最终重建扩展的专项 **39 passed、13 skipped**，
构建时序说明见记录。同节点源码对照及双端核验完成：Complex Medium 的
PUT / GET / E2E 为 **35.44 / 60.32 / 44.64 Gb/s**，普通 Medium 为
**111.26 / 155.22 / 129.62 Gb/s**。Complex 双向仅为普通的 **31.8% / 38.9%**。
Complex PUT 比基线提高 15.2%，新分配从 55 降至 29 次，但注册仍有 408 次，
其中 176 次发生在缓冲已命中的请求内。普通 Small GET 为 **18.26 Gb/s**、
Large PUT / GET 为 **171.60 / 106.51 Gb/s**，两项 GET 未达标；Large 的
输出复制、释放和实际页类型均有变化。每端 **8 × 200 Gb/s ConnectX-7 PF，
RoCE v2**，首轮 profiling，非最终验收。下一步继续查注册覆盖范围与生命周期、
字符串物化及输出页处理；不把缓存命中直接等同于注册复用。

[按后续申请缩小缓存](2026-12-09-demand-cache-shrinking.md)候选 `d7b7480`
已完成同节点首轮 profiling 和双端核验，保留实现。Complex Medium PUT / GET /
E2E 为 **44.58 / 67.00 / 53.54 Gb/s**；PUT 比本轮基线提高 **22.9%**，E2E
提高 **15.8%**，新分配从 45 降至 37 次、源硬件注册从 360 降至 296 次。
普通 Small 为 **25.81 / 19.27 / 22.07 Gb/s**，普通 Large 为 **177.74 / 175.40 /
176.56 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，THP=`madvise`。
Large 本次首轮双向达标，Small GET、complex 的 0.9 倍目标及六组四轮无采集
验收仍未完成。GET 采样首次在两版字符串分配区间取得 `mprotect` 等待内存映射
写锁的栈，尚未确定锁持有者或全部等待耗时归属。完整 Rust **185 passed、
4 ignored**；Python 全量 **1,073 passed、35 skipped、1 failed**，失败为 Ray
actor 启动前连接超时，该用例单独重跑通过。
同份 trace 的进一步细分见上述记录：Complex Medium 的 37 次新分配中，
14 次来自约 21–23 MB 的申请；GET 额外生成约 2.68 GB Python 字符串，
变长 Tensor 组装仅约 12 ms。后续优先核对容量匹配和字符串中间复制，
尚无新增性能结果，不将候选方向计为已实现收益。

[及时回收已完成 PUT 快照](2026-12-09-completed-put-recycling.md) `43e1757`
已完成同节点首轮 profiling 和双端核验，保留实现。Complex Medium PUT / GET /
E2E 为 **35.69 / 60.75 / 44.96 Gb/s**；PUT 比本轮基线提高 **1.8%**，新分配
从 45 降至 43 次、硬件注册从 360 降至 344 次，收益有限。普通 Small 为
**27.60 / 20.30 / 23.40 Gb/s**，普通 Large 为 **172.38 / 186.22 / 179.03 Gb/s**。
每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，THP=`madvise`。GET 未改动，
其变化不归因于 PUT 回收。等待采样覆盖不足，尚未确定字符串分配的等待原因。
完整 Python **1,074 passed、35 skipped**，Rust **184 passed、4 ignored**。
Large 首轮双向达标；Small GET、complex 的 0.9 倍目标和六组四轮无采集验收
仍未完成。继续处理变长缓冲复用、注册和 GET 对象构造开销。
[字符串复制与行元数据构造](2026-12-09-string-assembly.md)已分别以 `e4c239b`、
`301305d` 推送，复用批量复制器并使用 TensorDict 的公开批量构造接口。
完整本地 Python **1,074 passed、35 skipped**，Rust **183 passed、4 ignored**；
同节点首轮 profiling 和双端核验已完成。Complex Medium PUT / GET / E2E
为 **41.29 / 67.06 / 51.11 Gb/s**；GET 比同轮基线提高 **22.3%**，完整 E2E
提高 **3.6%**。普通 Small 为 **26.86 / 18.54 / 21.94 Gb/s**，普通 Large 为
**180.72 / 183.38 / 182.04 Gb/s**。每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，
THP=`madvise`。对象包装从 378 降至 247 ms，其中包含约 117 ms 的全代 GC；
字符串复制 CPU 下降，但分配等待增加，完整物化仍约 354 ms。Large 首轮
双向达标；Small GET、complex 的 0.9 倍目标和六组四轮无采集验收尚未完成。
此前[合并 GET 分组解码对照](2026-12-09-merged-column-decode.md)已完成同节点
首轮 profiling 和双端核验，候选 `a62ec67`。Complex Medium PUT / GET / E2E
为 **39.65 / 56.16 / 46.48 Gb/s**；GET 比本轮基线提高 **10.3%**，首个解码从
338 提前到 132 ms，与 Read 区间重叠约 176 ms。但解码自身仍耗时 783 ms，
对象包装约 384 ms、字符串物化约 382 ms；继续减少这两段实际工作。
普通 Small 为 **26.76 / 18.43 / 21.83 Gb/s**，Read 完成等待再现慢样本；
普通 Large 为 **133.83 / 184.92 / 155.28 Gb/s**，PUT 复制与注册明显增加。
每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，THP=`madvise`。本轮 Small
GET、Large PUT、Complex 的 0.9 倍目标均未完成，六组四轮无采集验收仍待做。
此前[可变长度发送缓冲对照](2026-12-09-growing-buffer-cache.md)已完成同节点
首轮 profiling 和双端核验，候选 `6388ee3`。Complex Medium PUT / GET / E2E
为 **37.15 / 53.78 / 43.94 Gb/s**；PUT 比同节点基线提高 **33.6%**，新分配
从 61 降至 42 次，源缓冲硬件注册从 488 降至 336 次，显式 map 覆盖从
1.176 降至 0.766 秒。修复保留，GET 解码仍占约 0.653 秒。候选普通 Small 为
**27.91 / 19.51 / 22.96 Gb/s**，Read 完成等待再次出现慢样本，并伴随整次用例
重传计数增加；普通 Large 为 **166.59 / 180.63 / 173.33 Gb/s**。每端
**8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，THP=`madvise`。完整本地 Python
**1,070 passed、32 skipped**，Rust **183 passed、4 ignored**。Small GET、
候选 Large PUT、Complex 的 0.9 倍目标和六组四轮无采集验收均未完成。
继续优化变长缓冲复用、GET 解码，并定位普通数据的稳定性问题。
此前[对象和变长 Tensor 行准备对照](2026-12-09-row-preparation.md)保留了
准备阶段简化的源码、完整结果及未达标样本。

此前[共享 UCX 注册与关闭诊断](2026-12-09-registration-close.md) `cbc68fd`
已完成双端 UCX 回归、三组首轮 profiling 和完整产物核验。普通 Small / Large
的 PUT / GET / E2E 分别为 **28.84 / 65.27 / 40.00** 和 **176.32 / 192.81 /
184.20 Gb/s**；Complex Medium 为 **23.40 / 53.43 / 32.54 Gb/s**。三组关闭
均正常，尚不能证明偶发崩溃已完全消除。每端 **8 × 200 Gb/s ConnectX-7 PF，
RoCE v2**，THP=`madvise`。Large 首轮超过当前 170 Gb/s 门槛，四轮稳定性仍待
验证；Complex GET 的 Python 解码与组装占 0.658 秒，继续优化重复包装与
传输后串行解码。不能把跨节点任务差值当成锁调整的收益。完整本地 Python
1,066 项、Rust 182 项及双端真实 UCX 回归均通过。

[六组四轮无采集复测](2026-12-09-six-case-baseline.md)已执行并核验两端产物，
源码 `505f39a`，同节点对、16 SU、全远端、ready、原预算、GET 包含完整输出释放。
普通 Small / Medium / Large 的平均 PUT / GET 分别为 **51.27 / 78.58**、
**122.42 / 173.06**、**162.43 / 155.90 Gb/s**；Complex 分别为 **7.99 / 16.69**、
**26.12 / 62.62**、**37.44 / 65.89 Gb/s**。Complex Medium 关闭时 UCX 注册
缓存断言失败，其数据仅为计时记录，整轮验收失败。普通 Small GET 四轮达标，
普通 Large 未稳定达标，complex 尚未达到普通的 0.9 倍。每节点可用 **8 ×
200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**，THP=`madvise`、defrag=`never`。
以本次普通数据同规模、同方向的 0.9 倍作为后续 complex 优化目标；优先定位
关闭崩溃，再采集 Large 与 complex 的内部阶段。尚未验证的 PUT 流水线不在本轮中。

[Read 接收窗口大页对照](2026-12-09-read-window-pages.md) `5e094a8` 已完成
同节点三组首轮及双端核验。Small PUT / GET / E2E 为 **36.30 / 67.35 /
47.17**，Medium 为 **118.19 / 154.57 / 133.95**，Large 为 **148.78 /
180.29 / 163.03 Gb/s**；每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。
Read 接收源页采样确认取得大页，但完整吞吐尚未证明稳定收益，窗口提示
暂保留。Large PUT 最后一个复制任务的等待从 26 增到 364 ms；先处理
发送端复制与发送的串行依赖，不增加线程、连接或预算。Large 仍未达标，
该候选的六组验收尚未进行；较早基线的完整矩阵见上述最新记录。
[持久注册窗口大页对照](2026-12-09-registered-window-pages.md) `da81775`
完成同节点三组首轮及双端核验。Small PUT / GET / E2E 为 **39.03 /
70.24 / 50.18**，Medium 为 **117.43 / 174.53 / 140.39**，Large 为
**174.07 / 181.56 / 177.74 Gb/s**；每端 **8 × 200 Gb/s ConnectX-7 PF，
RoCE v2**。Large 尚未达标，不声称稳定收益。该版未覆盖原生 Read 接收
分配，样本仍为普通页；补齐入口的 `5e094a8` 已通过上述后续核验。
没有增加预算、线程或更改宿主配置。
[源页面读取对照](2026-12-09-source-page-reader.md)已完成同节点三组首轮
核验，候选 `badafff` 已撤回，运行时恢复 `01ae284`。基线 Large PUT / GET /
E2E 为 **173.78 / 186.49 / 179.91 Gb/s**，候选为 **92.82 / 192.87 /
125.32 Gb/s**；每节点 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。新路径
没有缺页，却使源页读取 CPU 从 13.19 增至 33.00 秒，完整 PUT 明显变慢。
Small 再现约 82 ms 的提交后 Read 等待，候选 GET 21.29 Gb/s，不能记为达标。
[固定池内更细任务](2026-12-09-copy-task-grain.md) `038cb6e` 已完成同节点
三组首轮对照及双端核验，保留候选。Small PUT / GET / E2E 为
**40.77 / 23.95 / 30.17**，Medium 为 **125.59 / 166.56 / 143.20**，
Large 为 **168.37 / 192.63 / 179.68 Gb/s**；每节点 **8 × 200 Gb/s
ConnectX-7 PF，RoCE v2**。Large PUT 的复制尾部从 445 降至 28 ms，
实际线程、连接和预算未变；Small 出现 69.6 ms Read 等待，仍未达标。
单次对照不证明稳定收益，Large 双向目标和六组无采集验收仍待完成。
[页面与 NUMA 分布诊断](2026-12-09-copy-page-backing.md)已完成同节点
普通三组首轮对照及完整核验。采样版 `308e51d` 的 Small PUT / GET / E2E
为 **38.23 / 64.59 / 48.03**，Medium 为 **89.56 / 184.77 / 120.64**，
Large 为 **174.69 / 183.89 / 179.17 Gb/s**；每节点 **8 × 200 Gb/s
ConnectX-7 PF，RoCE v2**。实际 Large GET 输出页样本 1,410 个中 1,405
个为 THP，PUT 源页和目标页样本均为普通页。仅增加诊断，不能将差值
归为优化收益；较慢的恢复版 PUT 有 0.865 秒只剩一个复制任务，继续
评估固定线程池内的任务划分。Large 未达标，六组无采集验收仍待做。
[提前发送接收布局](2026-12-09-put-layout-preparation.md)候选 `36b6273`
已完成同节点普通三组首轮对照及完整核验，未证明收益，已撤回。
基线／候选 Large PUT 为 **155.31 / 147.51**、GET 为 **180.58 / 79.88**、
E2E 为 **166.99 / 103.63 Gb/s**。每节点 **8 × 200 Gb/s ConnectX-7 PF，
RoCE v2**，THP=`madvise`。候选 GET 输出复制缺页增至约 875 万次，完整
释放从 0.154 增至 2.027 秒；策略和提示成功不能保证实际大页分配。
运行时恢复本轮基线 `8dd9d16`，目标及六组无采集矩阵仍未完成。
[PUT 连续接收的批量页复制候选](2026-12-09-put-receive-page-copy.md)已完成
同节点三组首轮对照及双端核验，Medium、Large PUT 回退，候选已撤回。
前版／候选 Large PUT 为 **173.16 / 125.60**、GET 为 **177.38 / 171.96**、
E2E 为 **175.25 / 145.17 Gb/s**；接收复制累计 CPU 从 14.87 增至 21.49 秒，
缺页数基本不变。每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**，
THP=`madvise`。运行时恢复为 `807a35a`，继续定位 PUT 页准备与流水线等待；
Large 双向 200 Gb/s 未达标，六组四轮无采集矩阵仍待做。
[请求间隙分析](2026-12-09-put-request-gaps.md)进一步确认：服务端请求间的
复制空隙约 74% 与控制元数据接收等待重叠；客户端 0.703 秒无复制区间中，
0.456 秒已有全部 8 个 RPC 执行。继续评估同一请求内快照准备与发送的重叠，
不把累计线程秒当作可节省墙钟，也不扩大现有线程和预算。
[RoCE 可达性预检修复](2026-12-08-ipv6-reachability.md)去掉测试脚本按环境
固定子网模式的做法；后端统一以实际协议握手检查连通性，保留显式 UCX
配置和失败处理。不设置环境变量的 `ae643aa` 已完成双节点验证及
[三组首轮诊断](2026-12-08-thp-enabled-first-round.md)：Small PUT / GET / E2E
为 **37.98 / 67.41 / 48.58 Gb/s**，Medium 为 **96.21 / 149.42 / 117.05 Gb/s**，
Large 为 **94.41 / 192.77 / 126.74 Gb/s**。每节点 **8 × 200 Gb/s ConnectX-7
PF，RoCE v2**；两端 THP=`madvise`、defrag=`never`。Large PUT 的接收后复制
覆盖 4.911 秒，累计 CPU 33.231 秒，记录约 1,169 万次 minor fault；下一步
优先处理 PUT 页面准备和复制。Small 本轮 GET 达标，Large 双向未达标，
六组无采集复测待做。允许 THP 和提示成功不保证实际大页分配。
此前显式 `all` 的 `5d4d58d` 重试已完成双端核验：Small 首轮 PUT / GET / E2E
为 **32.59 / 38.06 / 35.11 Gb/s**，Medium 为 **75.14 / 70.21 / 72.59 Gb/s**，
Large 为 **105.57 / 77.42 / 89.33 Gb/s**。每节点 **8 × 200 Gb/s ConnectX-7
VF，RoCE v2**；两端 **THP=never**。Large 完整 GET 6.095 秒中，页面释放
占 3.206 秒。此前节点为 PF、THP=madvise；源码也有变化，不能把全部下降
归因于代码或 THP。目标未达标，六组无采集复测待做。
[PUT 供给与双窗口接收核对](2026-12-08-put-pipeline.md)分析已有已验证 trace，
没有新性能任务。GIL 重新获取和较新回复可用的区间分别只与约 31 / 48 ms
的复制空隙相交；下一帧在当前复制完成前收到的比例为 6,366 / 6,368。
当前没有据此增加窗口或改写完成顺序，继续检查请求边界与页处理。
[按窗口完成复制的候选](2026-12-08-scoped-output-copy.md)直接提交复制叶子
任务，避免外层嵌套 join 延迟窗口归还；本地 Rust **180 项**、Python
**1,066 项**及双端 Linux/UCX 检查通过。最新三组结果见上述首轮诊断，
同节点源码对照未完成，尚无性能收益结论。
[统一私有目标的批量页复制候选](2026-12-08-destination-page-copy.md)已完成
同节点首轮对照和双端核验，候选已撤回至 `50483aa`。前版／候选 Large
PUT 为 **172.32 / 142.28**、GET 为 **189.26 / 198.27**、E2E 为
**180.39 / 165.67 Gb/s**；Small GET 为 **20.18 / 64.17 Gb/s**。
阶段 profiling 开启，每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。
快照复制累计 CPU 增加，未证明整体收益；目标未完成，六组矩阵仍待做。
[复制阶段采样覆盖补充](2026-12-08-copy-profile-coverage.md)已修正采集器并完成
双端核验。恢复版 Large 首轮 PUT / GET / E2E 为 **161.77 / 187.11 / 173.52
Gb/s**，Small 为 **38.53 / 62.43 / 47.65 Gb/s**，包含密集采样和完整输出释放。
每端 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。Large 接收复制和输出复制中，
约 **50.7% / 49.4%** 的样本包含内核大页清零；该占比不能直接换算墙钟收益。
没有新增运行时优化，不能与不同节点或采样覆盖的结果作等条件性能比较。
[新分配传输缓存的透明大页对照](2026-12-08-pooled-hugepages.md)已完成同节点
首轮诊断和双端核验，候选已撤回。前版／候选 Large PUT 为 **178.79 / 167.45**、
GET 为 **197.43 / 188.46**、E2E 为 **187.64 / 177.34 Gb/s**，未证明收益。
Small GET 为 **18.91 / 55.66 Gb/s**，不能据此认定首轮波动已解决。
两版均开启 profiling；每节点可用 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。
恢复运行时为 `0d25a05`，既有接收和输出缓冲大页优化保留。
[已初始化发送缓冲的普通复制对照](2026-12-08-plain-warm-copy.md)已完成同节点
首轮诊断及双端核验，候选已撤回。前版／候选 Large PUT 为 **151.48 / 162.89**、
GET 为 **196.20 / 180.00**、E2E 为 **170.96 / 171.02 Gb/s**，未证明整体收益。
Small GET 为 **17.81 / 64.56 Gb/s**，未修改的 Read 路径仍有明显波动。
两版均开启 profiling；每节点可用 **8 × 200 Gb/s ConnectX-7 PF，RoCE v2**。
恢复运行时为 `0d25a05`，目标仍未完成，不提前启动六组矩阵。
[恢复版本的 Large 四轮无采集验证](2026-12-08-restored-large-acceptance.md)
已完成双端核验，源码 `0d25a05`，运行时与 `a3ee4a1` 一致。四轮平均
PUT / GET / E2E 为 **174.79 / 191.33 / 182.57 Gb/s**，首轮为
**172.64 / 189.11 / 180.50 Gb/s**，GET 包含完整输出释放。两端各可用
**8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**。全部轮次双向仍未达标，
继续优化 Large；该任务不替代后续六组完整矩阵。
[大页提示下统一批量复制](2026-12-08-batched-advised-copy.md) `6944878` 已完成
双端核验，Small 首轮 PUT / GET / E2E 为 **35.62 / 17.54 / 23.51 Gb/s**，
Large 为 **129.32 / 159.48 / 142.82 Gb/s**，profiling 开启、完整释放计入。
每节点可用 **8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**。候选未证明
收益，已撤回；两项尝试后的运行时恢复为 `f824a02`，恢复本身没有新增 E2E。
Large、Small 稳定性仍未达标，六组无采集矩阵及 complex 优化待做。
[私有缓冲内部流式复制候选](2026-12-08-streaming-private-copy.md) `09cf55d`
已完成双端 E2E 核验。Small 首轮 PUT / GET / E2E 为 **35.75 / 64.64 / 46.04
Gb/s**，Large 为 **168.69 / 158.56 / 163.47 Gb/s**，profiling 开启、完整释放计入。
每节点可用 **8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**。Large 未达标；
新增流式复制未证明收益，已撤回，保留记录。输出复制的缺页次数明显增加，
两端物理节点及采样覆盖变化，不将全部差值归因于代码。六组无采集复测待做。
最新[页边缘复制与完整回收](2026-12-08-private-page-edges.md) `a3ee4a1` 已完成
双端 E2E 核验。Small 首轮 PUT / GET / E2E 为 **37.63 / 18.45 / 24.76 Gb/s**，
Large 为 **177.59 / 190.83 / 183.97 Gb/s**，profiling 开启、完整输出释放计入。
每节点可用 **8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**。目标仍未达到，
六组无采集复测待做。回收由 144 次降到 18 次，累计 CPU 降到 0.146 秒；
Small 又出现约 98 ms 的 Read，测试窗口有重传和重复请求计数增加，原因仍在定位。
运行时、负载与采集脚本相同，两端物理节点变化；不把跨轮差值全部归因于代码。
[聚合源页读取候选](2026-12-08-source-gather-copy.md) `f167fcc` 已通过本地
Rust 178 项、Python 1,066 项及双端 Linux/UCX 回归，双端 E2E 核验完成。
Small 首轮 PUT / GET / E2E 为 **37.51 / 59.32 / 45.96 Gb/s**，Large 为
**167.78 / 197.61 / 181.48 Gb/s**，profiling 开启、包含完整输出释放。
每节点可用 **8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**。Small 本轮 GET
超过目标；Large 仍未双向达标，六组无采集复测待做。两端物理节点与前轮不同，
暂保留候选诊断存储端瓶颈，不将局部复制下降认定为 E2E 收益。
最新[复制与回收边界诊断](2026-12-08-page-span-boundaries.md) `3c4dc02` 已完成
双端核验，Small 首轮 PUT / GET / E2E 为 **39.65 / 17.88 / 24.65 Gb/s**，
Large 为 **169.36 / 191.89 / 179.92 Gb/s**。profiling 开启，GET 包含完整输出释放。
Small 本轮 GET 未达标，Read 提交后再现约 100 ms 等待；Large 仍未达到双向
200 Gb/s，输出复制与释放分别为 2.056、0.164 秒。两端可用网卡均为
**8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**；存储节点相同、客户端节点变化，
不将全部性能差异归因于代码。本地 Python 1,066 项、Rust 178 项及双端
Linux/UCX 回归通过，候选暂时保留，继续诊断。六组无采集复测尚未启动。
此前[私有缓冲透明大页诊断](2026-12-08-private-hugepages.md) `d3b6346` 已完成
双端核验，Small 首轮 PUT / GET / E2E 为 **39.60 / 56.20 / 46.46 Gb/s**，
Large 为 **163.97 / 180.93 / 172.03 Gb/s**。profiling 开启，GET 包含完整输出释放。
Small 本轮 GET 超过目标，四轮验收待做；Large 双向仍未达标。两端可用网卡均为
**8 × 200 Gb/s NVIDIA ConnectX-7 PF，RoCE v2**。内核样本捕获实际大页分配、
清零和回收路径；输出释放降低到 0.180 秒，输出复制仍为 2.218 秒。物理节点改变，
不能将全部变化归因于代码。无需新增 TQ 开关，不修改宿主页策略；本地 Rust 178 项、
Python 1,066 项及双端 Linux/UCX 回归通过。
此前[Read 等待与输出回收复测](2026-12-08-read-wait-recheck.md)沿用源码
`9a946f4`，Small PUT / GET / E2E 为 **30.61 / 15.97 / 20.99 Gb/s**，
Large 为 **101.63 / 70.25 / 83.07 Gb/s**，首轮 profiling、完整输出释放均计入。
双端核验完成，目标仍未达到。Small 同一连接的后续 Read 仍有约 85 ms 等待；
Large API 返回 3.050 秒、完整输出释放 3.662 秒。容器未暴露端口计数，
重传和拥塞证据缺失；节点变化，不推断代码收益。
最新[复制任务分配候选](2026-12-08-copy-task-supply.md) `9a946f4` 已完成双端
首轮诊断及核验，profiling 开启。Small PUT / GET / E2E 为
**32.48 / 14.71 / 20.25 Gb/s**，Large 为 **106.47 / 77.96 / 90.01 Gb/s**。
均未达标。任务拆分已生效，PUT 单任务收尾累计时间为 0.122 秒，但节点变化，
不能把跨轮吞吐差值全部归因于代码。Small 的约 100 ms Read 区间主要在提交
之后；Large GET 仍包含约 2.922 秒 API 返回和 3.126 秒完整输出释放。
候选暂时保留，继续定位上述阶段，普通三组复测和 complex 尚未推进。
此前[复制缺页与任务长尾诊断](2026-12-08-copy-faults.md)已完成双端核验，
源码仍为 `2e0614e`，profiling 开启。Small PUT / GET / E2E 为
**32.02 / 9.54 / 14.70 Gb/s**，Large 为 **44.29 / 80.08 / 57.04 Gb/s**，均未达标。
Large PUT 约 6.286 秒只有一个复制任务区间尚未完成，并捕获到源页 NUMA 迁移；
GET 输出构造、释放及内核锁等待仍占主要时间。节点和采样覆盖均发生变化，
不能把差异归因于代码。
此前[输出回收参数与首轮复测](2026-12-08-output-discard-syscalls.md)已完成核验，
源码仍为 `2e0614e`，新增寄存器及 UCX 观测，profiling 开启。Small PUT / GET /
E2E 为 **30.06 / 24.83 / 27.20 Gb/s**，Large 为 **100.47 / 82.49 / 90.60 Gb/s**。
目标仍未达到。Large 的 1,964 个 madvise 样本均确认 advice 为 `MADV_DONTNEED`，
其中 1,392 个含内核写锁慢路径；完整结果释放为 2.870 秒。Small 本轮 Read
软件完成区间增大，原因尚未确定。节点和采样条件均与上一轮不同，不推断代码倍率。
上一组[ready 窗口与 PUT 调用合并后的首轮诊断](2026-12-08-first-round-ready-windows.md)
已完成双端核验，源码 `2e0614e`，profiling 开启。Small PUT / GET / E2E 为
**32.98 / 39.15 / 35.80 Gb/s**，Large 为 **104.97 / 74.71 / 87.29 Gb/s**，
均未达标。Small 首轮 GET 已无接收和源端注册；Large 完整输出释放增至
3.288 秒，采样显示大量回收调用中的写锁等待。当前为新的 PF 环境及批准的
可达性兼容配置，不能将与旧 VF 环境的差异全部归因于代码。
最新[按请求调整窗口并按复制完成顺序回收](2026-12-08-scaled-receive-windows.md)
已完成普通 Small 四轮及双端核验，源码 `567e86e`，profiling 关闭。
PUT / GET / E2E 为 **40.81 / 46.34 / 41.73 Gb/s**；GET 四轮速率平均超过
40 Gb/s，前两轮仍为 19.38 / 31.35 Gb/s，首轮尚未达标。当前同时诊断 Small
首轮和 Large 双向 200 Gb/s：后续同一节点对、同一源码上分别只运行 Small
首轮、Large 首轮 PUT/GET，开启 profiling，组间重新初始化；其余测试条件不变。
已提交的两轮任务保留原配置，历史数据不回写。首轮诊断包含采集开销，
正式验收仍关闭 profiling、四轮含首轮。达标后统一重跑普通三组，再建立 complex
的 0.9 倍目标；完整规则见 [约束](constraints.md)。
最新 [Small、Large 各两轮 profiling](2026-12-08-small-large-profile.md)已成功完成
双端核验。Small 的 PUT / GET / E2E 为 **30.34 / 18.27 / 22.17 Gb/s**，Large
为 **86.16 / 127.00 / 100.42 Gb/s**，包含采集开销，均未达标。当前 ready 只准备
连接，Small 首轮客户端接收注册仍需约 94 ms；第二轮注册降低后仍有约 99 ms 的
Read 软件完成区间待定位。Large 输出复制与完整释放仍为主要可见成本。
此前 Large 四轮诊断的服务端 trace 超过上限，失败记录与客户端证据保留在同一文档。
[Small 优化通用性复查](2026-12-08-small-generality-review.md)未发现负载、shape、
SU 数或硬件专用分支，现有额度与失败处理回归通过；保留窗口缩放及按完成顺序
回收。变化请求的组合性能与跨环境稳定性仍未验证，逐请求 map/unmap 及其缓存
依赖仍待优化。本次复查没有修改运行时或新增吞吐结果。
[接收窗口跟随 owner 生命周期](2026-12-08-owner-receive-windows.md)候选已实现：
ready 准备已有 Read 额度内的接收槽，后续请求保留注册，payload 缓存继续用于
PUT 和输出。空闲驻留内存及初始化成本会增加，需要和请求耗时分别报告。
本地及双端 UCX 回归、两轮 profiling 和完整性核验均已完成。Small PUT / GET /
E2E 为 **32.26 / 42.08 / 36.52 Gb/s**，Large 为 **107.17 / 124.99 / 115.39 Gb/s**。
Small 首轮 GET 为 26.17 Gb/s，目标尚未达到；接收注册已移到 ready，剩余首轮
服务端导出注册约 54 ms。Large 输出复制与释放仍占主要时间，尚未达标。
[Ready 服务端窗口候选](2026-12-08-ready-server-windows.md)将源端窗口准备纳入
既有 ready ping，并在原缓存额度内复用 PUT/GET 的槽布局；双节点收益待验证。
[PUT 相邻 GIL 释放区间合并](2026-12-08-put-gil.md)删除每块提交和下一块准备
之间的重复切换；已记录既有 Large 复制任务占用情况，候选尚无 E2E 收益结论。
同一实现的[普通 Large 测量及发送快照复制候选](2026-12-08-snapshot-page-copy.md)
已记录：`567e86e` 的 PUT / GET / E2E 为 **106.25 / 132.06 / 117.50 Gb/s**，
双向 200 Gb/s 尚未达到。快照复制候选 `3713d56` 已完成核验，PUT / GET / E2E
为 **117.73 / 118.50 / 117.97 Gb/s**，整体 E2E 基本不变，暂时保留候选。
节点分配及存储端内核构建不同，不能按单变量对照归因；Large 仍未达标。
此前[读取快照行索引复用](2026-12-08-snapshot-index.md)已完成 Large 四轮及双端核验，
源码 `8635419`，PUT / GET / E2E 为 **113.75 / 127.16 / 119.89 Gb/s**，仍未达标。
它消除各分段重复扫描完整源列的工作；物理节点重新分配，尚不能从两组相邻结果
隔离这项改动的因果收益。继续聚焦 Large，不提前运行普通三组和 complex。
此前[发送缓存覆盖复制候选](2026-12-08-snapshot-overwrite.md) `fed38a1` 已完成
Large 四轮及双端核验，PUT / GET / E2E 为 **106.46 / 107.36 / 106.70 Gb/s**。
仍未达到双向 200 Gb/s，也没有证明该候选的吞吐收益。物理节点及存储端内核构建
变化，不能将相邻结果作为单变量因果对照；候选暂时保留，完整限制见记录。

最新[普通 Large 同节点对照](2026-12-08-large-paired-comparison.md)已完成两版
四轮及双端核验，profiling 关闭。`8635419` → `fed38a1` 的 PUT / GET / E2E
均值为 **92.98 / 72.90 / 81.32 → 114.27 / 73.21 / 89.15 Gb/s**。
PUT 提高约 22.9%，GET 基本不变；保留发送缓冲改动，双向 200 Gb/s 仍未达标。
两版共用同一节点对、内核、依赖和资源，仍有顺序与后台负载影响；不把一次对照
等同于跨环境或长期稳定性验证。普通三组统一复测和 complex 仍待 Large 达标后执行。

最新 [GET 批量页复制候选](2026-12-08-get-vector-copy.md)已完成同节点四轮及
双端核验，profiling 关闭。`fed38a1` → `66783c7` 的 PUT / GET / E2E 为
**105.32 / 126.29 / 114.31 → 83.06 / 104.83 / 89.39 Gb/s**。
候选 GET 每轮均退化，已恢复前版 Rust 源码；PUT 前两轮变慢的原因未确认。
恢复提交没有新增性能运行，当前保留性能证据仍属于本轮 `fed38a1`。
Large 双向 200 Gb/s 未达标，普通三组统一复测与 complex 继续等待该阶段完成。

最新[共享 worker 轮询优化](2026-12-08-nonblocking-progress.md)已完成同节点
四轮及双端核验，profiling 关闭。`fed38a1` → `573e949` 的 PUT / GET / E2E
为 **110.64 / 116.57 / 113.21 → 113.81 / 126.22 / 119.53 Gb/s**。
本次 GET 均值提高 8.3%，E2E 提高 5.6%，暂时保留；Large 双向 200 Gb/s
仍未达到。两版节点、内核、依赖和资源一致，顺序与后台负载未独立控制。
单次对照不证明长期稳定性；普通三组统一复测和 complex 继续等待 Large 达标。

最新[发送片段非临时写入对照](2026-12-08-streaming-copy.md)已完成同节点
四轮及双端核验。`573e949` → `6df2d47` 的 PUT / GET / E2E 为
**115.29 / 77.85 / 92.70 → 101.79 / 75.90 / 85.75 Gb/s**。PUT 四轮均变慢，
GET 没有稳定改善，候选已撤回，Rust 源码恢复为 `573e949`。
当前节点对的前版 GET 明显低于上一节点对，不能把跨节点差异归为代码收益或
仅归因于内核。恢复操作没有新增测量；Large 双向 200 Gb/s 仍未达到。

最新[直接释放未缓存输出对照](2026-12-08-output-release.md)已完成同节点四轮
及双端核验，profiling 关闭。`573e949` → `9362402` 的 PUT / GET / E2E 为
**97.99 / 129.04 / 109.34 → 106.29 / 83.04 / 92.97 Gb/s**。GET 四轮均退化，
候选已撤回，运行时恢复为 `573e949`。前版第四轮 PUT 变慢的原因未确认，
不将 PUT 均值变化归因于输出释放改动。恢复本身没有新增性能测量；Large 双向
200 Gb/s 仍未达到，普通三组统一复测和 complex 继续等待该阶段完成。

此前[有界接收窗口复测](2026-12-08-bounded-receive-windows.md)已完成双端核验，
源码 `876dfdd`，关闭 profiling、16 SU、ready、双节点全远端、四轮含首轮。
普通 Small PUT / GET / E2E 为 **46.07 / 38.79 / 41.43 Gb/s**；
普通 Medium 为 **76.97 / 119.88 / 93.66 Gb/s**。该轮 Small GET 未超过 40 Gb/s。

此前[关闭 profiling 的六组测试](2026-12-07-unprofiled-six-cases.md)已完成双端核验，
沿用 `e61cc5a`、ready、16 SU、双节点全远端，每组四轮含首轮。
普通 Medium PUT / GET / E2E 均值为 **77.52 / 102.47 / 88.14 Gb/s**；
普通 Large 为 **105.96 / 122.19 / 113.04 Gb/s**，complex Large 为
**23.95 / 67.51 / 35.33 Gb/s**。普通 Small GET 为 **14.54 Gb/s**。
当前目标尚未达到。六组完整均值、逐轮数据及网卡见记录。

[保留路由后的 tensor 行视图](2026-12-07-routed-tensor-views.md)消除 nested
数据在 chunk admission 前的列拼接复制；已包含在上述普通用例复测源码中，
complex 的新性能结果仍待后续阶段。

此前生产实现按要求恢复为 `e61cc5a`，此前带 profiling 的[固定条件复测已完成](2026-12-07-restored-polling.md)：
PUT / GET / E2E 四轮均值为 **89.35 / 105.92 / 96.59 Gb/s**。
该轮目标为 PUT、GET 各 **100 Gb/s**；GET 均值达标，PUT 均值与两方向首轮未达标。
每节点可用 **8 × 200 Gb/s mlx5 VF 端口，ConnectX-7，支持 RoCE v2**。
[注册前准备私有接收页](2026-12-07-receive-page-preparation.md)候选已撤回：
首次 PUT / GET / E2E 为 **84.91 / 76.67 / 79.72 Gb/s**，同版本复测为
**86.96 / 64.03 / 73.60 Gb/s**。两次均通过双端核验，但未证明 E2E 收益。
不同物理节点之间不能直接归因，候选记录与完整数据保留。
上一组[预连接空闲请求的轮询优化](2026-12-07-ready-polling.md)已完成双端核验：
PUT / GET / E2E 为 **92.94 / 108.75 / 100.19 Gb/s**。PUT 均值与 GET 首轮仍未达标。
该记录的吞吐表已标注每节点可用网卡类型、数量和端口速率。

后续实现与测试遵守 [性能复现、通用性和稳定性约束](constraints.md)。
真实业务场景见 [verl 访问方式与性能约束](2026-12-07-verl-access-patterns.md)：
长驻客户端、多存储节点、变化 batch／shape、分阶段字段读写，以及同步／异步调度。
该记录是源码核对，不是 verl 性能或兼容性验收。
补充参考：[训练数据读取 benchmark 的适用范围与计量问题](2026-12-07-training-read-benchmark.md)。
用户另要求[ready 连接模式对照](2026-12-07-ready-connections.md)。更换运行环境后，
先遇到双端 UCX 连通性回归失败，后续 ARM 环境因离线依赖架构不匹配而安装失败。
[双架构依赖与部署校验](2026-12-07-runtime-bundles.md)修复后，ARM ready 已完成
[四轮及双端核验](2026-12-07-ready-arm-result.md)：PUT / GET / E2E 为
**183.10 / 220.01 / 199.22 Gb/s**。用户接受本轮结果，PUT 尚未达到此前 200 Gb/s
数值目标。环境与页大小不同，该对照不替换以下 x86_64 lazy 基准。
随后在此前 x86 环境完成 [ready 四轮对照](2026-12-07-ready-x86-result.md)：
PUT / GET / E2E 为 **78.81 / 109.00 / 91.47 Gb/s**。首轮连接成本已前置，但
PUT 热轮更慢，四轮整体没有改善；物理节点和存储端内核补丁不同，不能作单变量归因。

当前代码基于完整回退后的 `c626b33` 有界传输实现，后续增加连接预初始化配置、
批量元数据共享、接收复制期间的 progress 和细分观测。固定性能测量仍使用 lazy 连接。
此前任务目标为普通 Medium 的 PUT、GET 各 **200 Gb/s**，四轮速率平均含首轮与完整
结果释放。新增细分观测后的复测已经完成；[首轮分解、API 范围和回退依据](2026-12-07-cold-start.md)。

[按接收包复用页填充准备的候选](2026-12-07-packet-page-fill.md)已完成四轮测试，
具有降低 PUT 复制线程 CPU 的证据，暂时保留；完整路径仍未达标。GET 路径和各项
测试条件保持不变，尚未证明跨环境收益或长期稳定性。
后续 [GET 完整列页填充候选](2026-12-07-column-page-fill.md)已完成测量并撤回：
准备与清理成本很小，但片段填充失去向量批处理，复制变慢。当前恢复上一组保留实现，
回退后已[补齐 PUT 页填充的内核采样并完成复测](2026-12-07-page-fill-profiling.md)。
热轮 GET 为 100–105 Gb/s，四轮含首轮均值仍未达标；PUT、GET 都有明显的每页处理
成本。最新改动只补观测，不能将不同节点分配下的差异归为新增性能优化。
后续[目标范围与内核样本关联](2026-12-07-copy-range-overlap.md)已完成：55.8% 的
锁叶子样本没有同一页表地址范围的并发候选，不能将全部锁成本归为线程互相竞争。
该轮只增加私有观测，PUT / GET / E2E 均值为 81.09 / 77.82 / 79.39 Gb/s，仍未达标。
同一记录补充了参考组件诊断的 64 KiB 基础页与当前 4 KiB 页的证据；它不能替代
参考性能任务自身的环境核验，也不证明全部差距来自页大小。当前测试条件保持不变。
[按最终行顺序组织快照窗口的候选](2026-12-07-composed-read-windows.md)四轮诊断
PUT / GET / E2E 均值为 79.44 / 36.70 / 49.95 Gb/s，GET 回退，任务最终归档失败。
后续生命周期修复 `b9ffc2f` 已完整核验，均值为 87.05 / 65.29 / 74.29 Gb/s。
页管理准备降至每轮 15 次，输出复制约 0.39 秒；完整输出释放约 0.44 秒成为主要
剩余成本之一。后续单次回收候选 `c51d863` 均值为 80.63 / 60.75 / 69.09 Gb/s；
累计回收 CPU 降低，但完整 GET 没有改善，跨内核收益未证实，现恢复原并行回收。
最新撤回候选及保留实现的数据分别标注，PUT、GET 各 200 Gb/s 的目标仍未达到。
恢复后的 `76c2e3c` 已完成[Read 协议诊断复测](2026-12-07-read-registration-selection.md)，
均值为 85.28 / 90.12 / 87.53 Gb/s。热轮 GET 为 104–106 Gb/s；实际内核构建不同，
页回收未再采到此前写锁慢路径，不能将变化归为代码优化。UCX 查询确认多通道
zero-copy Read，但内部描述截断，不能据显示设备数判断完整通道数或实际链路利用率。
后续[冷页复制任务边界候选](2026-12-07-copy-task-boundaries.md) `779c4c9` 已完成
双端核验，PUT / GET / E2E 均值为 86.14 / 99.40 / 92.06 Gb/s。GET 输出复制
区间为 0.342–0.354 秒，完整输出释放为 0.123–0.126 秒；候选暂时保留，但不同
节点分配下的变化不能全部归因于实现。细分任务观测没有开启，完整限制见记录。

| 测量 | PUT Gb/s | GET Gb/s | E2E Gb/s | 完整数据 |
| --- | ---: | ---: | ---: | --- |
| 历史基线 `c626b33` | 65.80 | 84.90 | 73.96 | [逐轮](data/2026-12-07-normal-medium-peer-pipeline.json) |
| `43b92a2`，局部恢复，随后已完整回退 | 71.51 | 58.90 | 64.07 | [逐轮](data/2026-12-07-normal-medium-bounded-recovery.json) |
| `9241800`，完整回退后增加启动和锁等待观测 | 69.67 | 57.92 | 62.86 | [逐轮](data/2026-12-07-normal-medium-startup-detail.json) |
| `d2850e6`，共享批量元数据并补充页释放采样 | 67.02 | 81.95 | 73.65 | [逐轮](data/2026-12-07-normal-medium-shared-metadata.json) |
| `9d0e0ae`，复制间推进已提交的接收 | 74.90 | 85.59 | 79.84 | [逐轮](data/2026-12-07-normal-medium-receive-progress.json) |
| 保留实现 `8fe3897`，按接收包复用页填充准备 | 78.78 | 82.46 | 80.54 | [逐轮](data/2026-12-07-normal-medium-packet-page-fill.json) |
| `e3c3e1d`，完整列页填充，已撤回 | 77.69 | 74.03 | 75.77 | [逐轮](data/2026-12-07-normal-medium-column-page-fill.json) |
| `9fe4672`，恢复向量 GET 并补齐 PUT 内核采样 | 81.42 | 87.78 | 84.40 | [逐轮](data/2026-12-07-normal-medium-page-fill-profiling.json) |
| `8df594d`，增加私有目标范围观测，生产路径未改 | 81.09 | 77.82 | 79.39 | [逐轮](data/2026-12-07-normal-medium-copy-range-overlap.json) |
| `b9ffc2f`，保留完整列页管理生命周期 | 87.05 | 65.29 | 74.29 | [逐轮](data/2026-12-07-normal-medium-column-lifecycle.json) |
| `c51d863`，单次回收候选，已撤回 | 80.63 | 60.75 | 69.09 | [逐轮](data/2026-12-07-normal-medium-single-discard.json) |
| `76c2e3c`，恢复并行回收并补充 Read 协议观测 | 85.28 | 90.12 | 87.53 | [逐轮](data/2026-12-07-normal-medium-read-protocol.json) |
| `779c4c9`，x86_64 lazy，保留的基准 | 86.14 | 99.40 | 92.06 | [逐轮](data/2026-12-07-normal-medium-copy-boundaries.json) |
| `6e8ea5a`，ARM ready，用户已接受 | 183.10 | 220.01 | 199.22 | [逐轮](data/2026-12-07-normal-medium-ready-arm.json) |
| `93c689e`，x86 ready 基线 | 78.81 | 109.00 | 91.47 | [逐轮](data/2026-12-07-normal-medium-ready-x86.json) |
| `e61cc5a`，x86 ready，限制空闲轮询 | 92.94 | 108.75 | 100.19 | [逐轮及网卡](2026-12-07-ready-polling.md) |
| `c64e829`，x86 ready，注册前准备接收页，已撤回 | 84.91 | 76.67 | 79.72 | [逐轮及网卡](2026-12-07-receive-page-preparation.md) |
| `c64e829` 同版本复测，已撤回 | 86.96 | 64.03 | 73.60 | [逐轮数据](data/2026-12-07-normal-medium-receive-pages-repeat.json) |
| 恢复 `e61cc5a` 后按原归档复测 | 89.35 | 105.92 | 96.59 | [逐轮及网卡](2026-12-07-restored-polling.md) |
| `e61cc5a`，关闭 profiling，六组测试中的普通 Medium | 77.52 | 102.47 | 88.14 | [完整矩阵及逐轮](2026-12-07-unprofiled-six-cases.md) |

最新无采集普通 Medium 的 GET 均值达到该轮 100 Gb/s 目标，PUT 均值未达到；
PUT 首轮及 GET 第四轮也低于目标。
上述结果均为普通 Medium、16 SU、双节点全远端；不同节点分配
不是因果对照。[内核注册证据](2026-12-07-registration-kernel.md)保留直接注册
候选的回归原因；没有新增 NUMA bind 或修改外部测试条件。

对持续瓶颈的整体分析见 [完整数据路径复核](2026-12-07-data-path-review.md)，
包括双端中转复制、注册与在途预算的耦合，以及跨物理 endpoint 的额外组装。
[直接读取与最终输出候选](2026-12-07-direct-output.md)记录后续实现、资源变化与待验证项。
直接输出的后续四轮出现性能回归：PUT 68.11、GET 13.82、E2E 22.86 Gb/s；
该任务的服务端注册采集完整性检查失败，仅保留为诊断证据。注册开销优化已完成复测，
详见该记录，不能用消除复制字节数代替完整 API 性能收益。

| 日期 | 内容 | 性能验收状态 |
| --- | --- | --- |
| 2026-12-07 | [普通 Medium E2E 复测与完整路径 profiling](2026-12-07-rust-backend.md) | 普通 Medium PUT、GET 各 200 Gb/s，未达标 |
| 2026-12-06 | [Rust backend 集成与 Medium 性能定位](2026-12-06-rust-backend.md) | 普通/complex Medium 的 PUT、GET 各 200 Gb/s，均未达标 |

性能记录中的环境 A、B 为匿名标识，不表示硬件等价或同一批节点。
只提交公开代码引用、必要的软硬件条件和经过字段筛选的测量数据；
不提交队列名称、主机地址、设备身份、账号、作业标识、内部链接或原始日志。

使用方法和功能边界见 [Rust backend 文档](../docs/rust_backend.md)。
