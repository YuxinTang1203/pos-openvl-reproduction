# 预训练感知迁移：离线对照

这一目录只运行冻结数据的离线推理。它不连接机器人，不替换生产感知流程，不把几何一致性当作真实定位准确率。DINOv2 保留；生产代码仅增加显式 `device` 参数，默认仍为 CPU。实验显式传 `device="cuda"`。

## 比较对象

- **当前 DINOv2 cube locator**：运行仓库原有的 mask 立方体假设、极线匹配、颜色与几何细化。只评价立方体场景。该基线是 MapAnything checkpoint 中提取的 24 层 DINOv2 ViT-g 编码器，并非独立下载的完整通用 DINOv2。
- **[RoMa](https://github.com/Parskatt/RoMa)**：官方 indoor checkpoint，DINOv2 ViT-L，560/864 分辨率，双向匹配，关闭自定义 CUDA 相关性算子与编译。
- **[RoMa v2](https://github.com/Parskatt/RoMaV2)**：官方 v2.0.1 checkpoint，`precise` 双向设置，关闭编译。其特征编码器是 DINOv3，作为独立候选分支比较；它不意味着必须替换主链路中的 DINOv2。
- **[CoTracker3 online](https://github.com/facebookresearch/co-tracker)**：官方 `scaled_online.pth`，窗口 16、步长 8，首帧固定 64 个目标内点。对照是带双向一致性检查的 OpenCV LK。LK 是 CPU 算法，三个定位模型及 CoTracker 均在 GPU 上推理。

## 数据与边界

定位包含六个已有录制场景、18 个头部目标 mask、左右两个腕部视角，共 36 对；其中 12 对属于立方体场景。`prepare.py` 验证冻结腕部候选对应的 RGB 哈希，保存 RGB、mask、公开相机标定和 SHA256。所有模型共享同一 source anchor；立方体使用现有算法的顶面中心种子，其他目标使用 mask 内距离变换的中心。稠密模型另外采样最多 63 个内点。

腕部 mask 是同类候选集合，尚未标注与头部目标的实例对应。所有模型统一检查目标候选支持、视差至少 5°、最大重投影误差 1.5 px、最大坐标标准差 6 mm、支持面下方容差 2 mm。DINOv2 先通过原有 cube/颜色检查；稠密模型另外要求双向置信度至少 0.2、回环误差不超过 1.5 px，并分别保存不加这两项的几何结果。不同模型置信度没有经过同尺度校准，因此应同时看拒绝原因，不能只按通过率排名。

跟踪只有一段已有的 16 帧按压失败录像，目标会被夹爪部分遮挡。它不是短抬升样本，没有轨迹、遮挡或成功标签。可报告运行耗时、显存和模型认为可见的点数，不能报告跟踪准确率、误确认率或抓取成功率。`common.classify_tracks` 仅是供以后带静止/随动投影的录像使用的实验性端点规则，本轮没有用它作成功判定。

**当前缺口**：未找到可用的冻结短抬升 RGB+关节状态包与对应标签，故尚未运行现有完整 verifier / MV-TAP / CoTracker 的短抬升对照；也未运行机器人任务。继续接入前需要补齐这些数据和真实 3D 点标注。

## 运行方法

使用独立环境或独立依赖目录。官方模型代码放在 `outputs/transfer-study/vendor/{roma,romav2,co-tracker}`，将这些源码目录（RoMa v2 使用其 `src` 子目录）及 `source/src` 加入 `PYTHONPATH`。精确源码版本、权重哈希和本次依赖版本见 `results/provenance.json`。模型及冻结输入不提交进 Git。

```bash
PYTHONPATH=source/src python validation/transfer-study/prepare.py \
  --fixtures /path/to/fixtures --candidates /path/to/frozen-sam-candidates \
  --out outputs/transfer-study/dataset

# authorization.json 包含用户明确释放的 released_uuids 和 user_instruction。
# 每一个 GPU 子任务都必须单独经过入口检查。
python validation/transfer-study/gpu_run.py \
  --uuid GPU-allocated-uuid --authorization /path/to/authorization.json \
  --record outputs/transfer-study/roma-admission.json -- \
  python validation/transfer-study/localize.py --model roma \
  --dataset outputs/transfer-study/dataset --out outputs/transfer-study/roma.json

# 将 model 换成 romav2；dinov2 另传 --assets /path/to/dino-assets。
# DINO assets 包含 map-verified.safetensors 和 torch/hub/facebookresearch_dinov2_main。
# 跟踪同样用 gpu_run.py 包裹以下命令：
python validation/transfer-study/track.py --clip /path/to/contact_clip \
  --checkpoint /path/to/scaled_online.pth --out outputs/transfer-study/tracking

python validation/transfer-study/summarize.py --results outputs/transfer-study \
  --out validation/transfer-study/results/summary.json

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=source/src python -m pytest \
  -c source/pyproject.toml -q validation/transfer-study/test_study.py \
  source/tests/test_dinov2_part_grounding.py source/tests/test_lift_tracking.py
```

`gpu_run.py` 保存启动时的 `nvidia-smi -q -x`，核对 UUID、PID 类型与 `/proc/PID` UID。无法确认属主或存在已有计算任务时拒绝启动，并以 UUID 绑定 `CUDA_VISIBLE_DEVICES`。同一用户的合作任务通过文件锁串行化；这不替代共享服务器的资源协调。

原始逐点结果保存在 `outputs/transfer-study`。失败和不适用案例保留在分母中；每个模型必须使用相同的 manifest 和 case ID 集合才能汇总。首次加载、首对图像和后续图像的耗时分开记录；复跑可能复用磁盘及 CUDA 算子缓存，首对时间不等于全新机器冷启动；稠密图像对结果在同一场景内复用，不能与 DINOv2 含缓存的逐目标耗时直接比较。
