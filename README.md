# PoS + OpenVL on PyRUA-Lean

在 **PyRUA-Lean baseline** 上集成 PoS 状态维护与 OpenVL 视觉工具路由，复用 PyRUA 的代码执行、机器人动作接口和基础感知链路。

- [实现 Pipeline](PIPELINE.md)：数据流、模块职责、状态更新、完成审核与源码入口。
- [两套感知链路](PERCEPTION.md)：HexaShell 接入版与自建感知闭环的流程、代码入口和验证记录。
- [复现指南](REPRODUCTION.md)：环境要求、依赖安装、配置、任务运行与验收。
- [Codex 交接说明](CODEX_HANDOFF.md)：让另一个 Codex 按步骤复现。
- `source/`：PyRUA-Lean 源码、PoS/OpenVL 实现、测试及策略适配器。
- `scripts/`：环境检查、配置生成和服务启动工具。
- `requirements/`：分层依赖及已测试的软件环境快照。
- [Errors 与表现](logs/ERRORS-AND-PERFORMANCE.md)：按批次整理的成绩、故障分类和原始事件定位。
- [全部原始日志](logs/README.md)：20 个项目归档、44 条完整任务索引、辅助探针与图片，Release 下载。
- [验证记录](VALIDATION.md)：本地软件检查结果。
- [保留 DINOv2 的感知闭环实验](validation/perception-loop/README.md)：历史尝试复查、状态记忆与主动视角迁移、GPU 回放及验证范围；通过 `--variant perception-loop` 显式启用。

使用 `python scripts/configure.py` 生成 PoS + OpenVL 配置；使用 `--variant baseline` 生成同一 PyRUA 执行栈的 baseline 配置，以便对照。

无需训练。完整任务运行需要另行准备模型权重、RoboDojo/XPolicyLab 仿真环境与模型端点。开始前运行 `python3 scripts/verify_package.py` 校验文件。

通用实例感知（保留 DINOv2，关闭新模式下的方块专用自动细化）：[精简后的实现与验证](validation/perception-loop/SIMPLE.md)。

感知迁移的当前代码及实测边界见[迁移结果](validation/perception-loop/PERCEPTION_MIGRATION_RESULTS.md)。用 `--variant perception-loop --correspondence-backend roma` 生成官方 RoMa/DINOv2 配置；它不加载旧 DINOv2 编码器。连续跟踪通过 `--temporal-tracking` 单独启用，目前仍属实验选项。

### PoS + OpenVL 与 HexaShell 原版感知

在 RGB RoboDojo 的 `fusion` 配置下，可用 `PYRUALEAN_HEXASHELL_SAM3_URL` 启用 HexaShell 感知。将 HexaShell 官方检出目录加入策略进程的 `PYTHONPATH`，启动该检出目录的 `scripts/sam3_service.sh`，再将其本地服务地址设为该变量。验证使用的上游提交为 `06eb49f6466a61445b921b906dfc876acb6e3b72`。

OpenVL 的 Grounding、选中实例定位和像素查询使用同一上游服务和场景实例。仍使用 PyRUA 的 `fusion` 入口运行 PoS + OpenVL、执行运动和记录工具调用。`locate_candidate` 返回的 `instance_id` 可传给 `hexashell_remeasure` 或 `hexashell_reobserve`。后者在策略显式调用时执行 HexaShell 建议的腕部位姿，在到位后重新测量同一实例。

桌面抓取用 `robo.grasp_candidate(binding_id, candidate_number, arm=...)`，也可将 `robo.locate` 的返回值或其 `instance_id` 传给 `robo.grasp_instance(target, arm=...)`。`arm` 是首选机械臂，返回值记录预检选中的机械臂和姿态。工具先检查预抓和下探两段运动。下探受阻或未到位时，工具尝试退回预抓位置，再返回 HexaShell 对同一实例的最新测量。已定位桌面物体附近的直接闭爪会提示使用抓取工具。

`robo.plan_grasp(target, arm=...)` 在不移动手臂的情况下列出可行候选。抓取模块用原版 HexaShell 的目标轮廓和夹爪模型，在目标中心及沿轮廓向两侧取样的位置生成闭爪点。腕角会让手指接近桌面时，模块会按手指几何加一档较高的闭爪点。`contact_offset_xy_m` 是闭爪点相对中心的水平偏移。排序优先选间隙大的候选，间隙相同时优先靠近中心，再比较运动步数。抓取默认采用第一名，也可把同一帧返回的 `candidate_id` 传给 `robo.grasp_instance`。实际下探前会重查可用开口和执行路径，闭爪前会再查到位姿态的开口余量。

默认按当前感知误差估计检查夹爪与目标之间的余量，缺少有效估计时采用 1.5 毫米。补拍后如果余量仍偏紧，可用 `robo.plan_grasp(target, arm=..., allow_tight=True)` 查找模型间隙为正的候选，再把 `candidate_id` 与 `allow_tight=True` 一起传给 `robo.grasp_instance`。桌面净空仍使用 HexaShell 的 1.5 毫米阈值。

闭爪后约 3 厘米的试抬由现有视觉验证流程判定，结果为 `confirmed` 时策略才继续抬升或搬运。`needs_observation` 表示抓取前应先补拍。夹持仍待确认时可调用 `robo.verify_grasp(arm)` 用当前画面重验。释放或验证通过后可以继续移动该臂。
