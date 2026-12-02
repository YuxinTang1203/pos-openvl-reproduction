# CoTracker3 抓取验证实验

分支 `codex/cotracker-grasp`，基于提交 `1506d9f`。使用独立工作树，不包含主工作目录未提交的 perception-loop / completion 修复。

本版将 CoTracker3 作为现有 `InteractionPerception → selected_motion` 的可选跟踪后端：SAM3 确认的预闭合实例提供 LK 同款内部角点，CoTracker3 跟踪原始 RGB，既有标定、关节状态和静止/随夹爪运动投影判据消费轨迹，再交给原有交互证据流程。保留 DINOv2，默认行为不变。

## 启用

需要开启已有 `interaction_perception` 配置（例如 `source/integrations/migrations/general_harness/ablation_fusion_perception.json`）。在启动机器人策略进程前设置：

```bash
export PYRUA_LIFT_TRACKER=cotracker3
export PYRUA_COTRACKER_CHECKPOINT=/absolute/path/to/scaled_online.pth
export PYRUA_COTRACKER_DEVICE=cuda
# 将官方 co-tracker 源码根目录加入 PYTHONPATH，再运行现有任务入口。
```

官方模型代码为 facebookresearch/co-tracker，本次实际推理使用版本 `82e02e8029753ad4ef13cf06be7f4fc5facdda4d`。代码和权重均需预先安装，不自动联网下载。模型依赖 torch、einops 等官方依赖。DEVICE 默认 cpu；cuda 由调用者绑定可用设备。移除 `PYRUA_LIFT_TRACKER` 或设为 `lk` 即恢复原路径。

实验模式在已有 `contact_frame` 钩子上采头部图，保持每个观测的相机标定和机械臂状态。输入限制为 3–64 帧；65 帧哨兵使超长运动返回 unknown，避免截掉中间帧后仍宣称身份连续。缺图、模型缺失、输出错位也返回 unknown。图像缓冲复制后保存，避免底层复用。没有增加机器人动作。

模型使用 online checkpoint，在动作完成后的短片段上分窗口回放，不是实时控制。遮挡预测不作为可见证据，失去可见性的点在本次证明中持续失效。模型可见标记不保证身份正确，静止/随动判据仍是启发式证据。该模式保留原有外观验证与夹爪检查，报告 tracker 字段表示所选后端，不保证最终结论来自跟踪。

## 实际验证

- `source/tests/test_cotracker_tracking.py` 与原 `test_lift_tracking.py`：22 passed。覆盖静止/随动、遮挡失效、默认兼容、头部采样接线、缓冲复制和回调恢复。
- 本机尝试扩展运行 `test_interaction_loop.py` 时缺少 `openvlharness`，收集失败；未把它计作通过。
- 真实模型在已有 16 帧按压失败录像上运行新运行时适配器，9 个相同内部角点，输出 `[16,9,2]`。两次 CPU 耗时 12.85 / 10.19 秒；最终模型可见点 6 个，持续可见点 5 个。见 `results/cpu-replay.json`，包含图像与权重 SHA256。
- 授权 GPU 3/4/5/7 当前都在计算，没有占用。本次使用 CPU；不据此推断 GPU 延迟。

这段录像没有跟踪真值，也不是带标注的短抬升。当前只证明实际模型接口、像素坐标和运行时适配器可运行；没有证明准确率、抓取成功率或结束审核改善。完整 PoS 在线任务、GPU 延迟及误确认率尚未验证。

## 下一轮对照

先录制并标注成功夹持、未抓起、抓错实例和滑落的头部短片段，同时保存标定、动作阶段与关节状态。冻结相同片段和 SAM3 种子，比较 LK 与 CoTracker3 的错误确认、unknown、耗时，再运行相同布局/模型预算的机器人专项。单独区分跟踪、外观和夹爪证据来源，避免把其他模块的确认计为跟踪改善。
