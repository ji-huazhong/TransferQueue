# 接收窗口与注册跟随 owner 生命周期

状态：实现候选，双节点性能收益待验证。基于
[Small 通用性复查](2026-12-08-small-generality-review.md)，解决每次 GET 重新
map/unmap、窗口地址与注册复用依赖请求形状和 payload 缓存的问题。

## 实现

每个原生 I/O owner 持有最多两个独立接收槽及其注册，所有目标节点共享。
ready 在连接准备后注册接收槽；lazy 在首次 GET 分配，并按使用顺序注册。
成功请求结束后保留槽，关闭 owner 时注销；请求失败仍先排空 DMA 和复制，
原客户端错误处理随后关闭 owner。最终 Tensor 保持独立，不参与 RDMA 注册。

每次请求仍按实际写入字节数和持有的 admission 额度选择槽内工作长度，沿用
既有分段、在途限制和复制完成顺序。改变 batch、shape、行顺序、字段和目标
不会改变接收槽的分配地址或重新注册；没有按负载名称或 SU 数量选择分支。

资源使用必须区分：

- 接收槽计入既有 client-wide `TQ_UCX_READ_BYTES`，均分给计划中的 owner，
  不随物理 endpoint 或 SU 数增加。整个 owner 生命周期内都遵守该上限。
- `cache_bytes` 继续限制可回收的 payload 缓存，供 PUT 快照及输出等使用。
  接收槽不占用该缓存，避免 ready 将其全部预留后影响 PUT。`cache_bytes=0`
  仍禁用 payload 缓存；固定传输槽由既有 Read 额度单独约束。
- Read 额度与闲置缓存的合计上限没有增加，但**空闲时驻留内存可能增加**。
  ready 将完整接收槽的准备成本计入构造时间；较小请求原先可能只注册部分
  额度，现在 ready 会准备计划的完整额度。不能将这部分初始化成本说成消失。
- 源端导出窗口、最终输出和 CPU 复制未改动。ready 仍不预先获知或准备用户数据。

## 验证要求

增加实际 UCX 回归：ready/lazy 下使用同一 owner 交替访问两个目标，连续改变
请求大小、变长行、重复 key 和 Read 额度，保留旧输出并校验内容；确认注册量
不随请求累计，关闭前不注销、关闭后全部注销。另覆盖单字节、奇数额度，
以及准备第二个槽失败后释放已成功的第一个注册。
既有延迟复制、后续源失败和多目标共享额度回归继续保留。

本地 compileall、完整 Python、Rust、格式和静态检查，以及双端 Linux UCX
回归需要分别记录实际结果。性能仍使用原脚本、16 SU、双节点全远端、ready，
Small 和 Large 各前两轮，profiling 开启；其余条件不变。
同时核对构造时间、注册量、逐轮 PUT/GET/E2E，不能仅凭移出 GET 的初始化工作
宣称整个工作流加速。

本地 Rust 为 177 passed、4 ignored，compileall 与格式检查通过。
完整 Python 为 1,066 passed、30 skipped；随后重建本地扩展，原生存储相关
Python 回归为 31 passed、8 skipped。实际 Linux UCX 验证仍待完成，不能用
本地跳过 UCX 的结果代替。本地严格 Clippy 遇到原有的非 UCX 构建 unused
function 与单元素 range vector 提示；未修改这些无关代码，排除这两类既有
提示后检查通过。

首次 Linux 门槛中生产库构建成功，但 owner 回归夹具仍调用已删除的
`Targets::unmap`，测试编译失败，未执行性能用例。夹具改为逐槽检查注销结果，
保留原清理断言；重新提交后再记录 UCX 回归及吞吐，失败任务不产生性能结论。
