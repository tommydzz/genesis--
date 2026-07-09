# PhyGenesis

这是一个用于“根据目标轨迹反推物理参数与推动作”研究的 Genesis 场景骨架。当前版本只负责环境、动作执行和轨迹记录，不包含 CEM、梯度优化或训练代码。

## 当前包含

- 平面、刚性方块和圆柱推杆
- 可配置的方块质量、方块摩擦、地面摩擦
- 可配置的推点偏移、推动方向、推动距离和持续时间
- 无碰撞的目标位置标记
- 完整的方块与推杆位姿轨迹 CSV
- CPU/GPU、无界面/可视化运行入口

为兼容 Windows 上 Genesis 1.2 交互式 viewer 的 OpenGL/JIT 崩溃，Windows 会自动使用 Genesis Rasterizer 离屏渲染，并通过 OpenCV 窗口显示。物理仿真仍在 Genesis GPU 后端运行。

## 安装

在 PowerShell 中运行：

```powershell
.\scripts\setup_env.ps1
```

脚本会创建 `.venv`，默认安装较小的 CPU 版 PyTorch 2.11.0、Genesis World 1.2.0，并以 editable 模式安装本项目。这足够先验证场景。

需要使用 NVIDIA GPU 时运行：

```powershell
.\scripts\setup_env.ps1 -Gpu
```

CUDA 12.8 版 PyTorch 下载量约 2.6 GiB，下载和解压期间终端可能数分钟不刷新。
GPU 安装脚本使用 `.downloads/` 保存 wheel，显示百分比进度并支持断点续传；中断后重新运行同一命令即可继续。

## 运行

先激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

打开可视化窗口：

```powershell
phygenesis-scene --viewer
```

viewer 默认按仿真时间播放，rollout 完成后保持窗口。在 Windows 预览窗口中按任意键关闭。若只想快速跑完并自动退出，可使用 `--fast-viewer --no-hold`。

无界面快速测试：

```powershell
phygenesis-scene --backend cpu --warmup 0.05 --duration 0.1 --settle 0.1
```

修改物理参数和推动作：

```powershell
phygenesis-scene `
  --mass 0.6 `
  --object-friction 0.45 `
  --contact-offset 0.025 `
  --direction-deg 12 `
  --distance 0.35 `
  --duration 0.8 `
  --goal-x 0.35 `
  --goal-y 0.08 `
  --output outputs\trajectory.csv `
  --viewer
```

`contact-offset` 表示沿方块接触面的切向偏移，正负值会产生不同方向的旋转。输出 CSV 可直接作为后续目标轨迹或评价输入。

## 代码结构

- `src/phygenesis/config.py`：物理、动作和仿真配置
- `src/phygenesis/scene.py`：Genesis 场景搭建、rollout 与轨迹记录
- `src/phygenesis/cli.py`：命令行入口
- `scripts/setup_env.ps1`：Windows 环境安装

## 后续接口

训练阶段通过构造 `PhysicsConfig` 与 `PushAction`，调用可复用场景上的 `run_rollout_on_scene()` 获取轨迹。CEM 搜索器与 Genesis 环境保持模块化，后续可独立替换成梯度优化器。

## 目标轨迹与 CEM 实验

运行默认的 A/B/C 对比：

```powershell
phygenesis-experiment
```

默认实验会：

1. 用隐藏的质量、摩擦和推动作生成目标轨迹。
2. 运行 A：只根据目标方向直接推。
3. 运行 B：固定名义物理参数，只用 CEM 搜索推点、方向和距离。
4. 运行 C：用 CEM 联合搜索质量、摩擦和推动作。

快速检查管线：

```powershell
phygenesis-experiment `
  --population 4 `
  --elite-count 2 `
  --iterations 1 `
  --joint-population 4 `
  --joint-elite-count 2 `
  --joint-iterations 1 `
  --dt 0.02 `
  --warmup 0.04 `
  --settle 0.10 `
  --output-dir outputs\experiment_smoke
```

默认结果写入 `outputs/experiment/`：

- `target.csv`：隐藏参数生成的目标轨迹
- `baseline_A.csv`：方向基线轨迹
- `cem_B_action.csv`：只搜索动作的轨迹
- `cem_C_joint.csv`：联合搜索轨迹
- `cem_*_history.csv`：每轮 CEM 指标
- `summary.json`：完整参数与评价指标
- `trajectory_comparison.svg`：俯视轨迹对比
- `report.md`：自动实验报告

当前损失为轨迹位置 RMSE、最终位置误差和朝向 RMSE 的加权和，成功阈值为最终位置误差不超过 5 cm。

C 的搜索空间为 5 维，默认使用比 B 更大的种群和迭代数，因此完整实验通常需要约 3-4 分钟。单条轨迹下出现低轨迹误差但质量/摩擦估计错误，表示当前实验存在实际不可辨识性或强参数补偿；这不是对结构不可辨识性的数学证明。
