# GAPH v3 实施与评测

## 软件与回归

工作区基于 `codex/perception-transfer-study` 的 `0f8a3609d7cd8a0100b1981373ebdabdf32766d9`。GAPH 接入现有 RGB RoboDojo fusion，复用了原有 OpenVL、HexaShell、RoMa、原生运动栈和 RGB 短抬验证。Legacy 配置保留。

- 原提交的 `validation/perception-loop/run_checks.py` 在独立导出的源码上通过 252 项。改动后同一入口通过 252 项。
- 扩展软件回归通过 503 项，跳过 1 项。使用工作区已有的 OpenVL 测试依赖。测试日志在 `outputs/gaph-v3-checks/focused-v3.log`。早期回归暴露出测试环境缺图像依赖和未纳入导入目标，随后补齐运行环境和测试文件选择。
- 全量收集发现 1,854 项和 5 个历史收集错误。错误文件是 `test_expansion_experiment.py`、`test_grasp_branch_prompt_v31.py`、`test_model_latency_analysis.py`、`test_transfer_analysis.py` 和 `test_transfer_experiment.py`。收集日志在 `outputs/gaph-v3-checks/full-collection.log`。历史发布文档给出了 424 项和 23 个文件，未列完整命令，499 项使用显式扩展选择。
- GAPH 专项覆盖快路径、通用字段和相对几何、共享掩码、版本失效、运行时预算、尝试越权的程序、伪造几何、三角化证据复算、真实 X5 坐标约定和候选去重。

## 冻结目标与离线 AGP

对清单 SHA-256 `d4bd8700f8eb7bf47bebb60da52dcbe006b3a0c546a51993801b9e9e1548f327` 中 18 个目标逐包核对输入哈希。6 个重测出多视角几何、10 个单视角、2 个无测量，与旧 HexaShell 回放的逐目标视角计数一致。相同输入中原自建几何有 6 个多视角、12 个单视角。固定分割候选回放中，两套几何计算的单目标中位时延分别为 89.7 ms 和 835.3 ms。计时不含在线分割、腕部移动或模型等待。

离线发现按场景分组。两份独立开发配对有足够的关联视角，独立验证有四份，来自三个场景。另有 12 个历史目标进入覆盖统计，未用于图程序准入。历史数据此前已用于开发与诊断。

使用既有 qwen3.8-flash 端点做了三轮有界发现。第一轮首稿照抄提示示例，修订调用超时，候选未采纳。第二轮两稿均因节点提交了非法参数而拒绝。第三轮由模型生成「视觉外壳 → 包围体」，读回两份开发样本的实际结果后，提交了包含点集修剪的新图。第三轮消耗 **3,086 输入、242 输出 token**，端到端耗时 69.65 秒，含 18 个冻结目标的准备。两份程序在独立验证上都通过 4/4，冻结其中一个。冻结图仅返回有观测支持的粗区域。几何误差仍需外部真值，两个轮次的模型请求也不表示抓取实验。

最终代码使用冻结库重新回放，18 个目标中 6 个进入程序发现或验证的几何准入范围，冻结程序独立验证 4/4，模型调用 0。第三轮真实程序和回放可见 `outputs/gaph-v3-remote/discovery-v3/` 与 `outputs/gaph-v3-final-replay/`。冻结库在 `validation/perception-loop/gaph-registry.json`，在线只读。

## RoMa 缓存实测

对按数字按钮场景的木质数字卡片使用带标定的头部与左腕固定输入。沿用本地权重，用 CPU 跑了同一帧对的冷、热两次匹配。冷路径运行 109.15 秒，热路径运行 0.098 秒。两次均得到 12 个待验匹配，其中 11 个通过遮挡、标定、正深度和重投影复核。已保留点的最大重投影残差为 1.12 像素。这是相机观测一致性，固定输入未提供独立物体表面误差。资料见 `outputs/gaph-v3-remote/roma-smoke.json`，使用 `gaph_discovery.py --roma-smoke cpu` 复跑。

## 主 Agent 反馈与仿真基础设施

主 PyRUA OpenAI cell 在同一份真实冻结观测上收到 `NEED_GEOMETRY_PROGRAM`，原会话继续生成了五节点图。首稿把输入传给零输入的 `outline` 节点，执行器拒绝提交，ObjectState 未接收任何输出。该探针共 4 次主 API 请求，37,727 输入和 789 输出 token，耗时 126.54 秒，真实机器人动作 0。使用更具体类型反馈的下一次冻结探针在首个模型请求达到流式截止时间，未生成图程序。首稿代码、会话事件和拒绝日志见 `outputs/gaph-v3-remote/frozen-agent-v2/`。这些记录对应真实模型在录制观测上的主会话行为。

初次正式对照在 layout 23、seed 0 的首帧之前退出。调整独立评测副本的 CUDA UUID 绑定后，Isaac Sim 又遇到同期计算进程占用显存，渲染器报告空间哈希分配失败和 Hydra 渲染错误。保留 GPU4 的实际配置及启动日志在 `outputs/gaph-v3-remote/sim-boot/`。随后在独占 GPU 上以同一 layout 和 seed 运行每组单环境配置，避免为一个 layout 一次分配十个环境。

### 单环境真实 RoboDojo 对照

`general_pickup`，layout 23，评测 seed 0。使用相同的 qwen3.8-flash、180 秒策略上限、最多 8 次主请求和原 RoboDojo evaluator。两个单环境均启动，主运行时与 GAPH 均初始化。模型在首个回复的流式截止时间内没有返回可执行的 cell，实际模型请求各 1 次，API 没有返回可计量的 token usage。两局原评价器均报 0/1 成功，均在 0 个动作步结束。此次有效抓取尝试为 0，抓取成功率、首次抓取、持续夹持和在线 L2 改善率均无可计算分母。

| 组 | 含启动的整局时间 | 主模型等待 | 真实动作数 | 实际 AGP 运行 |
| --- | ---: | ---: | ---: | ---: |
| M5 / `l2` | 159.32 s | 60.07 s | 0 | 0 |
| M3 / `fast` | 176.71 s | 60.08 s | 0 | 0 |

配置哈希为 M5 `678e0ea629cfc46390b7f5e8f1049e3c1aa59a8db4aac1938d55b54019b36ed0`、M3 `18f8743a8e11e077349c167d375b01d1cd05c8df1b8561842687befbae51db26`。日志、配置和两局的评价结果见 `outputs/gaph-v3-remote/panel-single-env/`。这一轮对照测得的是运行基础设施和端点行为。M4、M6 以及 B1 的正式配对和历史六组重跑尚未完成。

历史饼干三次接触前定位的水平偏差为 0.676、0.848 和 0.490 mm，目标峰值抬升 15.474 mm，见旧归档 `validation/hexashell/pickup-measurements.json`。这些是此前归档的对照读数，不计入新组。当前没有证据把未完成抓取归因到定位、夹爪间隙或接触控制中的单一环节。

## 复跑命令

```bash
export PYTHONPATH="/path/to/HexaShell:$PWD/source/src"
python validation/perception-loop/run_checks.py
python -m pytest -q -c source/pyproject.toml source/tests/test_gaph.py
python validation/perception-loop/gaph_discovery.py \
  --dataset outputs/transfer-study/dataset --out /tmp/gaph-frozen-replay \
  --validate-registry validation/perception-loop/gaph-registry.json

# 已启动 HexaShell SAM3，并设置 RoboDojo 与现有模型环境变量
python validation/perception-loop/gaph_episode.py \
  --out /path/to/panel --source /path/to/RoboDojo --task general_pickup \
  --layout 23 --seed 0 --budget-s 180 --requests 8 --modes l2 full_hybrid fast l1 B1
```

仿真评测入口由 RoboDojo 原有评价器打分。Oracle 使用 `validation/failure-replay/gaph_oracle.py`，仅在独立 Isaac Sim 进程内读评测真值。需要已有的 RoboDojo Python 环境，工作目录为评测副本，且配置现有 HexaShell SAM3 服务。观察组、O1 和 O2 复用同一程序与控制栈。没有独立可用的真实抓取位姿标签，因此不构造 O3。

## Oracle 与 V3 验收

O1 注入目标包围体中心并平移原有几何，保留观测尺度和方向。O2 另外替换公开诊断组可取得的真值长、宽、高和方向。两者仅在评测脚本中启用，其他场景物体仍使用实际观测。首次 Oracle 启动了 Isaac Sim 和 SAM3，进程退出时没有产出评测结果。后续尝试先遇到 GPU 占用，再遇到已存在的输出目录。使用独立输出目录的重试未获得 SSH 连接，服务器 22 端口多次连接超时。O1/O2 没有有效实测结果。上面的历史位置诊断用于界定已知问题。

| 验收项目 | 状态 | 实际依据 |
| --- | --- | --- |
| 配置、统一观测、版本化状态、非抓取请求、执行前检查 | PASS | 配置生成，扩展回归和原专项入口 |
| 固定目标与 RoMa 复核 | PASS | 18 个冻结目标，实际 RoMa 权重的同帧对冷、热回放 |
| 离线实际程序发现、修订、分组验证与冻结 | PASS | 第三轮两次实际模型调用，冻结程序 4/4 独立复跑 |
| 在线主 Agent 接收诊断并提交当前样本图程序 | PASS | 真实冻结输入，PyRUA 现有 cell 和模型会话 |
| 在线图程序通过独立验证并在真实 episode 回到抓取 | BLOCKED | 冻结首稿被规则拒绝，后续冻结尝试与真实 episode 的首个模型请求超时 |
| 主动补拍带来新证据和真实闭爪、短抬 | BLOCKED | 状态和无效请求测试已通过。新仿真对照未进入动作 |
| O1/O2 真实瓶颈对照 | BLOCKED | 本轮未取得 Oracle 结果文件 |
| B0/B2、M4/M6 和原六组的正式新配对 | NOT_RUN | B1 的首轮尝试未通过仿真启动，优先完成 M3/M5 单环境复跑和 Oracle 重试 |
| 科研验收 | NOT_RUN | 当前没有有效抓取轨迹或齐备的正式方法对照 |

`fast` 可用于检查主感知路径。研究对照使用 `full_hybrid`、`l1`、`l2` 和 `fast` 的匹配预算。当前数据不足以判定哪组改善任务成功率或减少总成本。
