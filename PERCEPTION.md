# PyRUA + OpenVL 的两套感知链路

两套实现都在 RoboDojo 的 PyRUA `fusion` 入口运行。PoS 维护任务进度并安排动作，OpenVL 将自然语言请求路由到视觉工具，原有运动工具执行动作。两套实现使用头部和腕部 RGB、相机标定及公开机器人状态。实验中的仿真真值只参与评分。

## GAPH v3

GAPH 由配置启用。它把 HexaShell 选定的实例掩码、同帧 RGB 和相机标定交给共享的 `ObjectState`。几何不足时可用 RoMa 补测，或请当前 PyRUA 程序移动腕相机。复杂请求可先使用冻结图程序，也可以把明确的几何缺口交回同一个 Coding Agent，让它编写、运行和修订图程序。离线和在线共用执行器与证据验证。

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

PyRUA cell 可调用 `task_geometry(instance_id, required_fields=[...])`。位置、支撑面及相对位置查询共用这一入口。相对位置结果记录所有实例版本。抓取用 `propose_grasps(instance_id)` 读取少量候选，依次调用 `grasp_motion(candidate_id, stage)` 的 `pregrasp`、`approach`、`close`、`lift`。每步返回 OK 后再执行下一步，最后用 `verify_grasp(arm)` 查看已有视觉试抬验证。正式任务成功仍由 RoboDojo 判定。

`NEED_VIEW` 会给出经原生规划检查的视点请求。程序通过 `move_grasp_view(view_request_id)` 明确执行，再用 `refresh_object(instance_id, view_request_id=...)` 刷新同一实例。日志区分相机移动、捕获新帧和实际证据增益。`NEED_GEOMETRY_PROGRAM` 包含当前缺口和观测引用。在线模式可以在同一 session 调用 `run_geometry_program(request_id, program)` 提交 JSON 图。`STATE_STALE` 要求重新确认状态，`CHECK_UNAVAILABLE` 表示缺少必要的原生检查或观测。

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
