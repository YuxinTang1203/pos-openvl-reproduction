# 后台配对验证：2026-12-02

用户授权后台运行同布局、同种子、同预算对照。运行代码为 [paired.py](paired.py)。
本轮远程 checkout：`yuxin:/home/hdd/tangyuxin/projects/PyRUA-Lean/work/pos-openvl-perception-paired-20261202`。
后台 supervisor PID 初始为 `3829927`；准确状态以运行目录中的 `status.json` 为准。

## 固定设计

- 共 6 对、12 局，串行运行，不按中途结果选取案例或调参。
- 木块放置后重抓（`stack_blocks`, layout 46）、单管插入（`insert_tubes`, layout 0 / 54）。
- 每个案例使用官方 `eval_seed=0,1` 两套布局集；每对的布局编号与 eval_seed 完全相同。
- 请求种子分别为 1700 / 1701，模型 `qwen3.8-flash`，temperature 0。固定本地 Python / NumPy / Torch 种子；远端模型只能保证请求参数一致，不能保证服务端逐位确定性。
- 每局策略预算 300 秒、36 轮；原生动作预算不变，主动视角最多 3 次、修正最多 3 次、restage 最多 1 次。单局外层 watchdog 为 900 秒，包含环境启动和清理。
- 两组均保留同一 DINOv2 权重和 CUDA 推理、同一实例缓存修复、恢复与结果验证。baseline 关闭 `memory` 和 `view_selection`；migrated 同时打开。它比较新增记忆和选视角的联合效果，不是逐字节复现旧 main。
- 每对交替先跑 baseline 或 migrated，降低固定运行顺序的影响。源码、配置、指令和预算写入 protocol 并冻结。

## 评分

两组使用完全相同的记录包装器，不增加策略可见真值或模型调用。

1. **有效观测**：按实例和 RGB 证据去重，当前步号吻合，至少一个功能部件通过现有几何检查。记录 packet 数及接受的部件数量。这是测量覆盖率，不是带真值的定位准确率。
2. **无效腕部复观**：`InteractionLoop.reobserve` 消耗原生步数，却没有新几何、足够的不确定度下降或身份从 unknown 到 confirmed。未移动的不可达候选单独算尝试，不算移动。本指标不涵盖模型自行调用的任意腕部运动；其他原恢复视角由已有独立评分记录。
3. **确认与停止**：原有离线 scorer 独立读取 evaluator-only 物体状态，核对同一目标、抬升/释放/稳定等条件；视觉 confirmed 还与真实随动结果比对。记录终止确认后的额外原生步数。缺少可定位的终止事件时，停止指标为 unknown，不能仅凭模型 finish(success) 判定。

局部物理完成、模型报告成功、正确确认并停止分开记录。缺结果、启动失败、缺评分真值等基础设施问题会停止批次，保留日志，不混入任务失败率。只有两组都有效的配对才进入差值汇总。

## 资源与进程

- GPU 3：DINOv2 和仿真；GPU 5：本轮私有 SAM3 服务，端口 47931。
- 每个作业都用 `gpu_run.py` 检查 XML 中 UUID、PID 类型与 Unix UID，再取得同用户锁。
- 隔离的评测脚本保留 GPU UUID，防止原脚本把它覆盖为物理卡 0；渲染固定物理卡 3，CUDA 使用绑定 UUID 后的逻辑设备 0，多 GPU 渲染关闭。
- 每个 episode / SAM 服务都携带本轮唯一进程标记。结束或 watchdog 触发后只清理相同 UID、相同标记的进程。
- 不修改共享 RoboDojo、已安装依赖或他人服务。私有 SAM 随队列退出。

## 读取状态

远程输出目录为上述 checkout 下的 `outputs/paired-r2`：

- `status.json`：当前案例、种子、组别、已完成数量或失败原因。
- `protocol.json`、`config-baseline.json`、`config-migrated.json`：冻结的实验定义。
- `summary.json`：每局完成后自动更新的指标和有效配对差值。
- `<case>-s<eval_seed>/<mode>/scored.json`：单局评分。
- `run.log`、`robodojo_eval_client.log`、`observation_phases/events.jsonl`：策略、仿真和观测事件。

supervisor 日志为 checkout 下 `launcher-r2.log`。如需停止，在输出目录创建 `STOP`；队列会在当前局结束后停止并清理私有服务。不要终止其他 GPU 进程。

首次启动 `paired-r1` 在模型开始前发现继承的 XPolicyLab 路径缺少 policy 目录，按基础设施失败保留；随后显式指定完整 checkout，重新启动 `paired-r2`。首次启动没有计入任务结果。

此文档记录运行设计和入口，不代表 12 局已经完成；结果以 `summary.json` 和 `status.json` 为准。

## 中途评分复核

首次状态查询已完成 3 局、第 4 局运行中。发现旧 `run_local_loop.summarize` 的木块重抓评分使用
“最后一个满足宽泛放置高度范围的帧”作为抬升基准；该帧可能已经位于重抓后的上升过程中，
导致低估抬升高度。原始 summary 的木块 `completed` 暂不应直接作为物理完成结论。

新增独立 [audit_regrasp.py](audit_regrasp.py) 将基准限定为释放、撤手后、重新闭合之前的支撑状态，
保留原 50 mm 抬升和 5 mm 支撑位移阈值。缺少释放、撤手、抬升不足或支撑移动的反例检查通过。
它只生成额外审计文件，不修改正在运行的策略、配置或原始评分。

第一对已读取的轨迹中，baseline 从重抓前到末帧升高 70.90 mm，但 300 秒超时且没有终止确认；
migrated 升高 60.12 mm，支撑末态位移 1.04 mm，撤手命令实际 TCP 到达 z=0.8995 m，
当时目标 z≈0.8100 m；策略在第 118 步报告成功，后续物理步为 0，耗时 201.63 秒。
这些是单对轨迹检查，不能归因于新增记忆/信息选视角：两组功能部件测量均未得到 ok，
`InteractionLoop.reobserve` 也都没有执行成功的观察移动。其他放后复测动作不属于该统计范围。

本地已回收 baseline 的完整评分输入；回收 migrated 真值文件时 SSH 中断，因此其自动化 v2
复核待补齐输入。上述 migrated 数值来自中断前成功读取的远程逐命令记录、真值端点及回执。
