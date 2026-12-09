# 保留 DINOv2 的感知闭环迁移

本文保留原记忆与选视角对照版本的设计、配置和结果。当前精简实现及验证见 [SIMPLE.md](SIMPLE.md)；原冻结实验不受后续实现修改影响。

2026-12-02。本轮在 `1506d9f` 上继续修改感知；DINOv2 保留，使用 CUDA。
改动位于 `codex/perception-transfer-study` 工作区，未提交或推送。

## 之前的尝试有用吗

结论是有局部作用，但现有结果不足以证明整条链路稳定改善。需要把“看得清、记得住、认得准、知道何时停止”分别验收。

| 找到的尝试 | 已有证据 | 不能推出的结论 |
| --- | --- | --- |
| 主动调整腕部、放后复测 | r15 单例复测 Z 误差 -0.158 mm、XY 误差 0.260 mm；重抓同一目标抬升 55.36 mm | 该局最终仍因 unknown 后继续动作而失败/超时；r13 也因测高未解析、观察和路径尝试耗尽预算 |
| 状态维持、跨帧身份与几何 | 独立分支 `codex/perception-belief-v2`（`97ac89b`）已有五阶段实现，182 项相关测试通过；36 组冻结回放只有 1 measured / 2 partial / 33 unknown | 该分支尚未合入当前 main；软件通过不等于观察充分或身份正确 |
| 相对视觉伺服、恢复、结果验证 | 还找到这些配套工作。冻结 r15 的同轨迹正常/空抓/错抓各一例，正常在第 113 步 confirmed 并停止；另外两例没有误报成功 | 这是受控轨迹验证，不是重新运行全自主定位、观察选择和规划的成功率评估 |

历史数字来自仓库的 [INTERACTION_LOOP.md](../interaction-recovery/INTERACTION_LOOP.md)，及另一个 checkout 的 `PERCEPTION_V2.md`。
后者的状态估计实现对同一步号去重，但相同图像换一个步号仍会再次融合。本轮直接导入该实现做了重复帧压力回放，见下文。
没有假定用户提到的“另一个”一定是哪项；相对伺服、恢复和结果验证都在历史记录中找到了。

## 跨领域调研与实际迁移范围

| 工作与领域 | 可迁移部分 | 本轮处理 |
| --- | --- | --- |
| [Covariance Intersection / 未知相关性下的传感器融合](https://isas.iar.kit.edu/pdf/MFI01_HanebeckBriechle-UnknownCorr.pdf) | 多个观测可能共享图像、模型误差和标定误差，不能一律当成独立测量 | 已实现 3D 均值/协方差交集，按 logdet 选择权重；相同 RGB 证据去重，丢失时增大协方差，时间到期后不再用于选视角 |
| [FisherRF / 主动建图与新视角选择](https://jiangwenpl.github.io/FisherRF/) | 选择能减少当前不确定性的视角，而不只追求图像大、距离近 | 已迁移原则：用标定投影 Jacobian 和当前点协方差估算收益，加入移动代价、可见性和竞争身份假设的像素分离；不是移植 NeRF Hessian 或复现 FisherRF 模型 |
| [SAM2Long / 长视频分割记忆](https://github.com/Mark12Ding/SAM2Long) | 遮挡/歧义时避免单一路径的错误记忆不断自我强化 | 作为设计参考：保留观测冲突与身份 unknown，不把预测坐标写成观测。未接入 SAM2Long 模型，也未实现其完整多路径搜索 |
| [Observe Then Act / 主动视觉操控](https://hymwgk.github.io/ota/) | 观察动作围绕具体任务疑问 | 当前采用已有动作接口和有限视角候选；其训练得到的观察策略并非可直接用于本项目的现成权重，因此没有声称直接移植策略 |

优先选择前两项，是因为它们直接适配现有 RGB、相机标定、实例绑定及几何结果，无须替换 DINOv2 或训练新网络。
协方差输入仍是像素噪声与标定误差的工程近似，尚未经过标注数据校准；不能把 CI 的理论条件说成本系统已经满足的准确率保证。

## 原对照采用的链路

```mermaid
flowchart LR
  A[当前 RGB 与机器人状态] --> B[OpenVL / SAM3 选择并绑定实例]
  B --> C[DINOv2 方块顶面细化与原几何定位]
  C --> D[InteractionLoop 绑定目标和功能部件]
  D --> E[当前多视角特征测量与身份检查]
  E --> F[实例记忆：时间戳、协方差、冲突]
  F --> G[按信息收益选择可达腕部视角]
  G --> E
  E --> H[原相对修正、抓取及结果验证]
  H --> I[动作回执与 PoS 后续决策]
  F --> I
```

DINOv2 仍负责原来的选中方块顶面对应与细化；它不是所有物体的通用部件检测器。
功能部件仍由现有视觉询问、实例掩码和标定多视角几何得到。
本轮新增的是两者之后的记忆和观察选择，未训练或替换视觉编码器。

实际接线与修复：

- `active_perception.py` 保存按实例绑定、功能部件划分的记忆。只有当前测量进入融合；夹持身份已确认时可保存在夹爪坐标系中。动作导致坐标系不再可靠时清除源物体先验。
- 记忆保留原 `observed_step`，输出 `search_prior` 或 `expired`；`usable_for_contact` 与 `usable_for_success` 始终为 false。当前测量丢失仍为 unknown，记忆只帮助寻找下一次观察位置。
- `InteractionLoop.reobserve` 把原生候选和其他候选放进同一评分。原生候选原先以负无穷排序值无条件排在最前，新的 opt-in 模式取消该优先权。
- 每次观察后记录当前测量不确定性是否降低、身份是否得到确认。同一问题下无收益的近似视角不再重复；物理动作或目标状态变化后可重新考虑。保留原可达性、路径检查、持物臂稳定检查及观察次数上限。
- `refresh` 的缓存从单一步号改为实例引用、绑定、部件请求和步号组合，避免同一步切换目标后取到上一个目标的测量。
- `take_reports` 把精简记忆和最近观察结果交给上层。旧点不会覆盖当前接触坐标，也不改变现有完成判据。
- 新配置显式允许 DINOv2 与同一个 `InteractionRecovery / InteractionLoop` 组合；没有叠加第二个动作协调器。

## 使用和消融

在已具备原项目依赖、DINOv2 权重和原运行环境的 checkout 中：

```bash
python scripts/configure.py --variant perception-loop --dinov2-assets /absolute/path/to/dino-assets --dinov2-device cuda
```

生成 `configs/runtime-resolved-perception-loop.json`。另加 `--benchmark /absolute/path/to/RoboDojo` 时，
才会把对应 `PyRUA_PerceptionLoop` policy 安装到 benchmark；本轮没有执行安装或启动任务。
原默认 variant 不变。资源准入后以 GPU UUID 设置 `CUDA_VISIBLE_DEVICES`；生成配置中的 `cuda` 指向该可见设备。

新选项如下。保持相同 DINOv2、预算、实例绑定、输入和动作协调器，只改这三个字段即可做消融：

```json
"active_perception": {
  "memory": true,
  "view_selection": true,
  "max_age_steps": 64
}
```

`memory=false` 关闭跨帧记忆；`view_selection=false` 恢复原视角评分和候选优先顺序。
两者都关闭仍保留实例缓存修复和 DINOv2 兼容接线。因此它是同一新框架内的消融，不是逐字节复现旧 main。

## 本轮实际验证

结果文件在 [results/replay.json](results/replay.json)、[results/provenance.json](results/provenance.json)、[results/checks.log](results/checks.log)。
远程隔离 checkout：`/home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-perception-loop-20261202`。
按用户授权及服务器 AGENTS.md，每个 GPU 作业启动前重新检查 UUID、计算进程和 UID；本轮使用 GPU 3，没有叠加其他用户计算作业。

| 检查 | 结果 | 解释 |
| --- | --- | --- |
| 相关回归及原生安装顺序 | **160 passed**，4.04 秒 | 覆盖记忆、重复/冲突、过期、夹爪坐标系、缓存隔离、视角排序、原交互循环、DINO 工具和回执。原生安装使用仓库 RGB 机器人测试夹具；不是物理任务运行 |
| GPU DINOv2 冻结回放 | 12 个图像对中 2 ok / 10 unknown；峰值 GPU 张量显存约 2800 MiB | 这是 DINO 原生接受条件，不是上一轮跨模型统一门限的 1/12；没有同物体真值准确率评分 |
| 观测缺失后的状态保留 | 4 个回放条目保留搜索先验，涉及 2 个目标各 2 个腕部图像对 | 原观测时间保持为 step 0，当前 step 22，当前结果仍 unknown；没有把“记住了”算成“重新看见了” |
| 同一真实测量重复 20 次、仅时间戳前进 | 旧实现 sigma 从 3.584 mm 降至 1.766 mm，最后观测步号变为 19；新实现保留观测步号 0，sigma 随过程噪声增至 4.195 mm | 人为构造的重复帧压力检查；验证避免虚假新证据，不是定位误差变大/变小的真实评测。新行为同时来自 RGB 去重和过程噪声，CI 的相关融合性质另有测试 |
| 已录制腕部视角打分 | 6 个目标/场景组合中，4 个两边都无可用视角，1 个都选右腕，1 个新策略因收益不足而不选 | 只使用已录制相机；把左腕位置设为统一位移参考。不能说明新腕部动作实际减少遮挡或提升成功率 |

共享环境存在一条已有 `requests` 依赖版本 warning。相关测试通过，但未运行全仓库完整 suite。
上述离线验收没有自主任务 A/B，也没有执行新视角策略的闭环机器人动作，因此不声称任务成功率提升。
仍然暴露出的主要瓶颈是新视角能否获取同一部件的可靠对应，以及动作后能否获得足以确认身份/关系的证据。

用户随后授权的后台配对试验单独记录在 [PAIRED_RUN.md](PAIRED_RUN.md)，运行中结果以远程 `status.json` / `summary.json` 为准。

## 重放方法

先使用既有环境和 GPU 准入脚本，再运行：

```bash
python validation/perception-loop/run_checks.py
python validation/perception-loop/replay.py \
  --dataset /absolute/path/to/transfer-study/dataset \
  --fixtures /absolute/path/to/openvl-perception-sweep/fixtures \
  --assets /absolute/path/to/dino-assets \
  --previous-memory /absolute/path/to/perception-belief-v2/source/src/pyrualean/perception_belief.py \
  --out outputs/perception-loop/replay.json
```

`replay.py` 要求 CUDA；不会回退到 CPU。旧分支模块仅用于比较，其 SHA256 已记录。
大图像包、模型权重和原始 GPU 准入记录留在本地/远程 `outputs`，不加入源码仓库。
