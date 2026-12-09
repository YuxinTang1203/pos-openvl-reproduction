# Validation — 2026-11-19

- Python 3.11.18, macOS arm64. Editable package installation and environment check passed.
- Core regression selection (`scripts/smoke.sh`): **73 passed in 4.72s**, no skips. Raw output: validation/cpu-smoke.log.
- CLI migration and baseline execution checks: **43 passed in 0.31s**, no skips. Raw output: validation/baseline-cli.log.
- Baseline/fusion configurations checked against a temporary stub benchmark: kind=baseline vs v17_ablation/fusion, separate policy/output directories, matching model/runtime/robot/action/budget settings, and refusal to overwrite existing policies. This is a configuration/copy check, not a simulator run.
- Experimental dense-geometry extension and its migration registration removed. Core execution and PoS/OpenVL behavior covered by the regression checks above.
- Software versions tested on this machine are in requirements/cpu-tested-macos311.txt; this is not a CUDA lockfile.
- No real GPU perception, API generation or full RoboDojo evaluation was performed in this delivery task.
- ZIP CRC and per-file SHA256 verified after packaging.

- Historical fusion episodes are archived under logs/robodojo-fusion-20261114 with original/published hashes, official-score checks and source-difference records. They are not fresh validation of the current source.

- Expanded historical log catalog: 20 project ZIP archives with original-file SHA256 manifests and 44 indexed task records. ZIP CRC checked; score/error indexes retain batch and condition identities. No fresh task runs performed.

## 双感知链路发布检查 · 2026-12-09

- PyRUA/OpenVL 感知、抓取和运行时的 23 个测试文件共 424 项通过。HexaShell 固定版本的视觉和相机测试 41 项通过。
- 离线评分与迁移工具 44 项通过。USD 网格评分测试因本地缺少 `pxr` 跳过。
- 重跑 18 个冻结目标，逐目标的两套视角计数与归档一致。验证了 baseline、fusion、自建旧匹配器、RoMa、RoMa 加跟踪五种配置的生成和策略目录安装。
- 全量测试发现五个历史测试文件仍引用本仓库缺失的旧实验模块，收集阶段报错。此次发布检查使用本地软件回归与冻结数据，未启动新的 GPU 仿真任务。
