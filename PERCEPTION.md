# PyRUA + OpenVL 的两套感知链路

两套实现都在 RoboDojo 的 PyRUA `fusion` 入口运行。PoS 维护任务进度并安排动作，OpenVL 将自然语言请求路由到视觉工具，原有运动工具执行动作。两套实现使用头部和腕部 RGB、相机标定及公开机器人状态。实验中的仿真真值只参与评分。

## GAPH v3

GAPH 由配置启用。主链路按以下职责运行。

1. **OpenVL + SAM3** 确认目标并分割。选定实例后用 `locate_candidate` 传递已选掩码。OpenVL 和 HexaShell 共用 SAM3 服务及分割缓存。
2. **Adaptive Perception** 以 HexaShell 为主几何来源。已有证据满足请求时直接复用，局部几何缺失时才用同一实例的关联帧调用 RoMa。当前帧不足时，向 PyRUA 返回有明确目标的补拍请求。
3. **Unified ObjectState** 保存当前实例身份、几何、观测证据和版本。几何查询和抓取候选读取这里的当前状态。
4. **Grasp Proposal Generator** 按操作约束采样和排序抓取位姿，调用原生运动栈做 IK 和可观测碰撞预检。只需要几何的操作可以直接查询 ObjectState 中的证据。
5. **PyRUA + PoS** 生成程序、决定选哪条候选、逐步执行并处理失败。接触、短抬、释放等反馈驱动状态更新或失效，再按需感知。

`fast` 对应这条主链路。V3 的 `full_hybrid` 在 Adaptive Perception 出现明确几何缺口时允许使用冻结程序（L1），或请求同一个 PyRUA Coding Agent 生成和修订程序（L2）。两者经同一执行器独立验证后写回同一个 ObjectState。

```bash
export PYTHONPATH="/path/to/HexaShell:$PWD/source/src"
export PYRUALEAN_HEXASHELL_SAM3_URL="http://127.0.0.1:18300"
export TORCH_HOME="/path/to/existing/torch-cache"
python scripts/configure.py --variant gaph --gaph-profile full_hybrid
pyrualean play --robot robodojo_xpl_rgb --arm cells --primitives no-vla \
  --runtime openai --task general_pickup --seed 23 --eval-seed 0 \
  --source-root /path/to/RoboDojo --out /path/to/run \
  --general-harness-config "$PWD/configs/runtime-resolved-gaph-full_hybrid.json"
```

启动方式和依赖见[复现指南](REPRODUCTION.md)。RoMa 从已有 `$TORCH_HOME/hub/checkpoints` 读取 `roma_indoor.pth` 和官方特征主干 `dinov2_vitl14_pretrain.pth`。旧独立 DINOv2 匹配和 CoTracker3 保留在原配置中。

| 配置 | 功能 |
| --- | --- |
| `fast` | 主测量、按需 RoMa、主动补拍和状态复用 |
| `l1` | fast 加只读冻结程序库 |
| `l2` | fast 加当前主 Agent 的有界在线程序搜索 |
| `full_hybrid` | fast、冻结程序和在线搜索 |
| `m0`、`m1`、`m2` | 依次启用 HexaShell 候选层、RoMa、主动补拍 |
| `no-roma`、`no-view`、`no-reuse` | 在 fast 上关闭一个组件 |
| `--variant fusion` | 原 fusion。设置 HexaShell 服务 URL 使用旧 HexaShell 链路，移除此环境变量使用原 RGB 链路。 |

PyRUA cell 可调用 `task_geometry(instance_id, required_fields=[...])`。位置、支撑面及相对位置查询共用这一入口。例如，为插入操作查询试管中心相对架子中心的位置，可以传入 `required_fields=["relative_position"]` 和 `reference_instance_ids=[rack.instance_id]`。结果以世界坐标系中的米为单位，并记录参与计算的每个实例版本。架子的槽孔净空当前会返回 `INSUFFICIENT_GEOMETRY`。图程序补出的字段携带实际来源 `L1` 或 `L2` 以及证据 ID。

抓取用 `propose_grasps(instance_id)` 读取候选。`candidates` 只返回具有 `executable=True` 的 `READY` 候选。`pending_precheck_candidates` 返回已通过基础几何筛选的 `NEEDS_NATIVE_PRECHECK` 候选，可以用 `validate_grasp_candidate(candidate_id)` 调用原生预抓、下探和观测空间预检。`candidate_diagnostics` 提供 `DIAGNOSTIC_ONLY` 和 `REJECTED` 的原因。

原生 `READY` 表示通过运动与观测空间预检。若当前所有可执行候选都依赖粗接触假设，且最好的净空余量仍不超过物体几何估计误差的两倍，调度层会在抓取前按需补测。能运行程序的配置会请求接触区或闭合轴证据，既有预检通过的候选保存在 `fallback_candidates`。AGP 提出的不同位姿可以占用候选列表中的一个位置，状态仍由原生预检结果决定。两倍误差是本地触发阈值，未做风险校准。

拿到 `READY` 后，依次调用 `grasp_motion(candidate_id, stage)` 的 `pregrasp`、`approach`、`close`、`lift`。每步返回 OK 后再执行下一步，最后用 `verify_grasp(arm)` 查看视觉试抬验证。状态过期时需要重新查询候选。正式任务成功仍由 RoboDojo 判定。

粗候选闭爪未夹住时，或闭爪有持物信号但在已完成的短抬后丢失时，结果可附带 `recovery`，包含失败的候选 ID 和待补的接触证据。短抬失持用 `lost_holding_after_short_lift` 记录，目标身份的视觉结果仍由验证器判定。主 Agent 显式打开对应夹爪后，可以用 `propose_grasps(instance_id)` 恢复同一实例的最近失败，也可以显式传入原候选 ID。如果 Python cell 只完成了松爪，运行时会补做只读恢复查询并把结果放进工具反馈。恢复会检查新接触区或闭合方向的独立证据，候选仍需通过原生预检。IK 或路径失败沿用运动恢复流程。

`NEED_VIEW` 会给出经原生规划检查的视点请求。程序通过 `move_grasp_view(view_request_id)` 明确执行，再用 `refresh_object(instance_id, view_request_id=...)` 刷新同一实例。恢复补拍完成后，`query_result` 返回原恢复请求续跑的结果。日志区分相机移动、捕获新帧和实际证据增益。`NEED_GEOMETRY_PROGRAM` 包含当前缺口、观测引用、可用点集和提交入口。在线模式可以在同一 session 调用 `robo.run_geometry_program(request_id, program)` 提交 JSON 图。`STATE_STALE` 要求重新确认状态，`CHECK_UNAVAILABLE` 表示缺少必要的原生检查或观测。

补拍后，用实际关联的视角数、最佳标定视线夹角和估计误差判断信息增益。关联视角数不变时，出现可用视角对或最佳夹角增加至少 5° 也能让待续的几何请求继续。这个阈值是调度条件，所得字段仍须通过独立几何校验。

指定 `expected_state_version` 的查询只使用该版本的有效状态。版本过期时先显式刷新，再读取新版本。重新测量必须保留目标实例及对应的场景版本。闭爪和试抬把附件状态与具体夹爪绑定，释放只清除对应夹爪的附件状态。

图可用 `request_view_unless` 引用一个证据充足性判断。当该节点返回 false、独立校验仍有几何缺口且控制器能提供合规视点时，结果返回 `NEED_VIEW` 和请求 ID。相机动作仍由主 Agent 显式执行。

经校验的水平长轴可为闭合方向增加采样，经校验且空间分布充分的局部表面点可为接触位置增加采样。剪裁后的轮廓轴必须与完整轮廓支持的轴一致。粗视觉外壳继续标记为粗几何。每个采样仍经过完整目标包围体、夹爪间隙、原生 IK 和路径检查，候选日志保留采用的程序证据 ID。

图程序可使用 `slice_axis` 从经关联的点集中选取轴向区段，以 `contact_center` 输出其中有支撑的采样点。主 Agent 可以根据第一次闭爪位置和反馈改写取点方式。恢复请求在临时状态中预检新采样。通过几何验证且至少得到可进一步原生预检的替代候选时才提交该接触种子。来自轮廓的种子保留粗几何等级，实际夹持仍由闭爪与试抬验证。

短抬优先使用现有掩码验证。随腕投影不可见时，原位掩码只能保留未决。如果各视角未决、无身份冲突且传感器仍有持物信号，继续比较实例绑定的可见点轨迹。两种比较都要求点从闭爪前匹配的目标掩码出发，并避开机器人轮廓。对可能绕夹持处转动的物体，允许拟合有限角度的刚体转动。在两个抬升高度，至少两个标定视角的留出点必须更符合这一运动而非静止假设，才确认身份。证据不足时保持 `unknown`。

```bash
# 仅重放并独立验证冻结库，不调用模型
python validation/perception-loop/gaph_discovery.py \
  --dataset /path/to/frozen-dataset --out /path/to/replay \
  --validate-registry validation/perception-loop/gaph-registry.json

# 使用已配置的 PyRUA 模型凭据，在分组开发样本上发现程序
python validation/perception-loop/gaph_discovery.py \
  --dataset /path/to/frozen-dataset --out /path/to/discovery --discover --max-calls 2
```

当前抓取检查的覆盖范围是标定桌面、原生 IK 与路径、夹爪掌部及手指扫掠、已测目标及障碍几何。未观测空间保持未知。实验条件、证据和未验收项见 [GAPH v3 结果](ADAPTIVE_PERCEPTION_RESULTS.md)。

## HexaShell 感知接入

1. OpenVL Grounding 把文本或点提示交给 HexaShell 的 SAM3 服务，从候选掩码中选定目标。
2. 适配器把选中的掩码和当前机器人状态交给上游 `Scene`。它跨相机匹配实例，结合机械臂遮挡和多视角轮廓重建，返回三维中心、尺寸、估计误差及实例 ID。只获得单视角时，可以给出粗测和补拍建议。
3. 策略可显式调用 `hexashell_reobserve(instance_id)`。PyRUA 按建议腕部位姿移动，再测量同一实例。抓取工具先预检预抓和下探，受阻时回退并重测。闭爪并试抬约 3 厘米后，视觉验证检查目标是否随夹爪移动。

入口是 RGB RoboDojo 的 `fusion`。部署时检出 HexaShell 到 `06eb49f6466a61445b921b906dfc876acb6e3b72`，将该检出目录加入策略进程的 `PYTHONPATH`，启动其 `scripts/sam3_service.sh`，并将 `PYRUALEAN_HEXASHELL_SAM3_URL` 设为运行中的服务地址。上游源码见 [HexaShell 固定版本](https://github.com/HexaFuture/HexaShell/tree/06eb49f6466a61445b921b906dfc876acb6e3b72)。本仓库的入口见 [RoboDojo 接线](source/src/pyrualean/hosts/xpolicylab_robodojo.py)、[感知适配器](source/src/pyrualean/hosts/hexashell_perception.py)及[抓取控制器](source/src/pyrualean/hexashell_grasp.py)。

18 个固定目标的回放中，HexaShell 和 PyRUA 原生几何均对同样的 6 个目标给出多视角测量。HexaShell 对另外 10 个单视角目标均给出补拍建议，2 个目标无测量。试管补拍探针中，腕部移动 21 个仿真步，同实例的上游误差估计由单视角的 ±41.6 mm 降至双视角的 ±2.7 mm。误差估计来自上游几何算法。饼干抓取试验中，接触前相对仿真根位姿的三次水平差在 0.49–0.85 mm，整局仍因抓取失败及请求超时结束。最新专项中布局评分曾因碰撞后物体短暂越过高度阈值而报成功，动作记录显示夹爪未闭合。[固定输入回放](validation/hexashell/results.json) · [试管补拍记录](validation/hexashell/active-tube.json) · [饼干测量与独立真值](validation/hexashell/pickup-measurements.json)

已有冻结输入时，可从仓库根目录重跑固定目标对照。脚本会校验数据清单里每个输入包的 SHA-256。

```bash
PYTHONPATH="/path/to/HexaShell:$PWD/source/src" \
python validation/hexashell/replay.py /path/to/frozen-dataset /tmp/hexashell-replay.json
```

## 自建 PyRUA 感知闭环

1. OpenVL 和 SAM3 选定实例后，视觉模块对同一物体做跨相机对应。可使用旧 DINOv2 特征匹配，或使用带官方 DINOv2 主干的 RoMa v1。匹配点通过双向一致性、可见性和标定检查后，再做三角化。
2. `ObjectState` 保存实例身份、可见材料点、已测三维锚点和参考帧。当前视角缺少有效测量时，控制器可执行一次有界补拍，再刷新同一实例并返回证据或未知原因。
3. 可选的 CoTracker3 在每次动作完成后处理对应的 RGB 短片，追踪已有二维点。相机观测足够时，用已有三维锚点和 PnP/RANSAC 更新位姿。已知遮挡的点不会写作当前测量，锚点不足时保留未知。
4. 动作反馈向 PoS 提供夹持、放置和新鲜观察证据。任务级完成审核综合当前图像、观察来源和动作反馈，单个阶段的确认只更新对应阶段。

旧匹配器需要本地 DINOv2 资源目录。RoMa 使用配套模型和权重，可独立打开 CoTracker3。配置生成入口如下。

```bash
python scripts/configure.py --variant perception-loop --dinov2-assets /path/to/dino-assets
python scripts/configure.py --variant perception-loop --correspondence-backend roma
python scripts/configure.py --variant perception-loop --correspondence-backend roma --temporal-tracking
```

代码入口见 [闭环控制](source/src/pyrualean/interaction_loop.py)、[补拍](source/src/pyrualean/active_perception.py)、[RoMa 匹配](source/src/pyrualean/roma_correspondence.py)、[物体状态](source/src/pyrualean/object_state.py)、[连续观测](source/src/pyrualean/continuous_observation.py)和[完成审核](source/src/pyrualean/progress_harness.py)。

固定输入上，三维误差在 5 mm 内的对应覆盖从 0/251 到 104/251，试管留出数据从 0/535 到 27/535。六组配对整局中，原匹配器且关闭跟踪的配置持续抓取 3/6，新组合为 2/6，因此整局收益尚未建立。RoMa 和连续跟踪仍由配置显式启用。[迁移实验记录](validation/perception-loop/PERCEPTION_MIGRATION_RESULTS.md)

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [source/src/pyrualean](source/src/pyrualean) | PoS、OpenVL、两套感知及原生动作接口 |
| [source/integrations](source/integrations) | RoboDojo/XPolicyLab 策略入口和迁移配置 |
| [source/tests](source/tests) | 仿真适配、路由、感知与动作回归 |
| [scripts/configure.py](scripts/configure.py) | 生成实验配置和安装评测入口 |
| [validation/hexashell](validation/hexashell) | HexaShell 与原生几何的固定输入回放代码和摘要 |
| [validation/perception-loop](validation/perception-loop) | 自建链路的回放、配对评测、评分和迁移记录 |

运行环境见[复现指南](REPRODUCTION.md)，共用的策略循环见[实现流程](PIPELINE.md)。实验记录还引用本地归档的原始帧、逐步日志和大体积结果。复跑这些历史样本需要原始数据、模型权重和对应的仿真环境。
