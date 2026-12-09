# PyRUA + OpenVL 的两套感知链路

两套实现都在 RoboDojo 的 PyRUA `fusion` 入口运行。PoS 维护任务进度并安排动作，OpenVL 将自然语言请求路由到视觉工具，原有运动工具执行动作。两套实现使用头部和腕部 RGB、相机标定及公开机器人状态。实验中的仿真真值只参与评分。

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
