# Tianji Marvin Pro Dual-Arm Simulation (`marvin-sim`)

面向**天机智能（Tianji）`Marvin_Pro` 全力控双臂平台**（立柱基座 + 双 7 轴 `M6_CCS` / `M6S_Lite_CCS` + 原厂 `Marvin_Gripper` 二指平行夹爪 + 头部 `RealSense D435` 及双目 `SHW5G` 相机）构建的 **NVIDIA Isaac Lab** 仿真实验工程，原生支持：

1. **桌面单/双臂精细操作任务**：物体抓取抬升（`grasp`）、抓取放置（`place`）、左右双臂空中交接与放置（`handover`）。
2. **VLA（Vision-Language-Action）试验管线**：14D 末端增量（Diff-IK）与 16D 动作空间（适配 $\pi_0$ / OpenPI / OpenVLA / ACT）双向编解码、时序动作块指数融合（Temporal Ensembling）、HDF5 + LeRobot v2 元数据格式多视角 RGB-D 数据录制与 HTTP 策略评估。
3. **RUA（Robot-Use Agent / Open-RUA）试验管线**：对齐 [`Open-RUA/uni-robot-agent`](https://github.com/Open-RUA/uni-robot-agent) 规范的 HTTP 环境工具服务，同时兼容 OpenAI / 本地 vLLM（如 `Qwen2.5-VL` / `Qwen3.5`）Function Calling，支持 `direct`（像素 3D 反投影 + 抓取/交接/放置技能原语）、`hybrid`（高层 Agent 分段调度底层 VLA `actor_act`）与 `full` 混合模式。
4. **双后端无缝切换**：
   - `--backend isaaclab`：在配备 RTX GPU 与 Isaac Sim / Isaac Lab 的工作站/服务器上运行完整 PhysX 接触动力学与光追相机渲染；
   - `--backend kinematic`：内置与官方 USD/Xacro 完全一致的双臂 7 轴 SE(3) 运动学与针孔 RGB-D 深度合成后端，**无需安装 25GB+ Isaac Sim 即可在本地笔记本跑通全部 VLA 数据录制、RUA 智能体闭环与单元测试**。

---

## 1. 目录结构

```text
marvin-isaac-vla-rua/
├── configs/
│   ├── marvin_pro_bimanual.yaml    # Marvin Pro USD 变体、关节限位、夹爪行程、相机内外参
│   ├── vla_policy.yaml             # VLA 动作维度、Chunking 时序融合与数据集参数
│   └── rua_harness.yaml            # Open-RUA 工具集 Profile 与 HTTP 服务配置
├── scripts/
│   ├── fetch_assets.py             # Git 稀疏检出官方 Marvin_Pro / M6_CCS / 夹爪 / 相机 USD 与 URDF
│   ├── run_isaaclab_env.py         # 启动 Isaac Lab ManagerBasedRLEnv 仿真环境
│   ├── collect_vla_dataset.py      # 采集多视角 RGB-D + 16D 本体状态示范数据集 (HDF5 + LeRobot meta)
│   ├── eval_vla_policy.py          # 评估远程 HTTP VLA 策略服务或内置专家基线
│   ├── serve_rua_env.py            # 启动 Open-RUA / VLM Tool-Calling HTTP 环境服务端
│   └── run_rua_agent_demo.py       # 运行 RUA 规划智能体 / Hybrid VLA / 本地 Qwen VLM 闭环实验
├── src/marvin_isaac/
│   ├── kinematics/                 # 基于官方 Xacro/USDA 的精确双臂 7-DOF FK、几何雅可比与阻尼最小二乘 IK
│   ├── robots/                     # Marvin_Pro ArticulationCfg 与 M6_CCS / M6S_Lite_CCS 变体封装
│   ├── envs/                       # 多相机桌面抓取场景、MDP 奖励/终止项与 Gymnasium 任务注册
│   ├── vla/                        # 14D/16D 动作编解码、ActionChunkBuffer、HDF5/LeRobot 录制器
│   └── rua/                        # Open-RUA 协议模型、RGB-D 3D 反投影定位、双臂技能原语与 Toolkit
└── tests/                          # 运动学、VLA 编解码/录制、RUA 双臂交接与 HTTP 服务全链路测试
```

---

## 2. 本地免 Isaac 快速自测与体验

无需安装 Isaac Sim，直接在本地 Python（3.10+）环境中安装并验证完整控制/VLA/RUA 链路：

```bash
git clone https://github.com/trzju/marvin-sim.git
cd marvin-sim
pip install -e ".[test]"

# 1) 运行全套单元测试（运动学对称性、雅可比/IK 精度、VLA 数据录制、RUA 双臂交接与 Hybrid VLA）
pytest

# 2) 运行 RUA 双臂交接（像素 3D 反投影定位 -> 左臂抓取 -> 空中交接给右臂 -> 右臂放入目标托盘）
python scripts/run_rua_agent_demo.py --agent planner_demo --task handover --backend kinematic

# 3) 运行 Open-RUA Hybrid 模式（高层分段调用 `actor_act` 驱动底层 VLA 完成放置任务）
python scripts/run_rua_agent_demo.py --agent hybrid_demo --task place --backend kinematic

# 4) 采集 5 条双臂交接 VLA 示范轨迹（输出 HDF5 + LeRobot meta/stats.json）
python scripts/collect_vla_dataset.py --backend kinematic --task handover --episodes 5
```

若本机或服务器已通过 `vLLM` / `llama.cpp` / `SGLang` 启动了 OpenAI 兼容的 VLM 服务（例如 `Qwen2.5-VL-7B-Instruct`），可直接驱动双臂 RUA 实验：

```bash
python scripts/run_rua_agent_demo.py \
  --agent openai_vlm \
  --task handover \
  --model Qwen2.5-VL-7B-Instruct \
  --api-base http://127.0.0.1:8001/v1
```

---

## 3. 在 GPU 工作站 / 服务器上运行 Isaac Lab 环境

### 第一步：准备 Isaac Sim & Isaac Lab 环境（推荐 RTX 3080 / 4080 / A6000 及以上，Python 3.11）

在已安装好 NVIDIA Isaac Sim（4.5 / 5.x）与 Isaac Lab（2.x）的环境中安装本工程：

```bash
pip install -e ".[vla,rua]"
```

### 第二步：按需拉取天机 `Marvin_Pro` 官方 USD 与 URDF 资产

`fetch_assets.py` 使用 `git sparse-checkout` 仅检出 `fiveages-sim/robot_usds` 中的 `Marvin_Pro`、`M6_CCS`、`M6S_Lite_CCS`、`Marvin gripper` 及头部相机（避免拉取数 GB 无关机型）：

```bash
python scripts/fetch_assets.py
# 如需一并拉取天机官方真机底层 C/Python SDK (tianjizn/tianji-robot-SDK) 做 Sim2Real：
python scripts/fetch_assets.py --include-hardware-sdk
```

### 第三步：启动 Isaac Lab 仿真任务

```bash
# 带 GUI 窗口运行 Marvin Pro 桌面抓取演示（开启头部 RealSense D435 RGB-D 相机）
python scripts/run_isaaclab_env.py --task grasp --mode scripted_grasp --enable_cameras

# 服务器无头模式运行双臂交接（切换为轻量化 M6S_Lite_CCS 臂体变体 + 开启双目相机）
python scripts/run_isaaclab_env.py \
  --task handover \
  --arm-variant M6S_Lite_CCS \
  --mode scripted_handover \
  --enable_cameras \
  --enable-stereo \
  --headless

# 在 Isaac Lab 中采集高保真光追 VLA 数据集
python scripts/collect_vla_dataset.py --backend isaaclab --task place --episodes 50 --headless

# 在 Isaac Lab 上启动 Open-RUA HTTP 环境服务端（默认监听 127.0.0.1:18760）
python scripts/serve_rua_env.py --backend isaaclab --task handover --profile full --headless
```

---

## 4. 注册的 Gymnasium 任务与动作空间

调用 `marvin_isaac.envs.register_marvin_isaac_tasks()` 后，可在 RL（RSL-RL / SKRL）或 VLA 评估中直接 `gym.make(...)`：

| Gym Task ID | 控制模式 | 动作维度 | 默认任务说明 |
|---|---|---|---|
| `Isaac-MarvinPro-Grasp-Direct-v0` | 14 轴关节位置 + 2 夹爪 | `16` | 抓取桌面红块并抬升 |
| `Isaac-MarvinPro-Grasp-IK-Rel-v0` | 双臂 6D 差分 IK + 2 夹爪 | `14` | 抓取桌面红块并抬升（推荐 VLA/RUA） |
| `Isaac-MarvinPro-Place-IK-Rel-v0` | 双臂 6D 差分 IK + 2 夹爪 | `14` | 抓取红块并放入绿色目标托盘 |
| `Isaac-MarvinPro-Handover-IK-Rel-v0` | 双臂 6D 差分 IK + 2 夹爪 | `14` | 左臂抓取 -> 中线双臂交接 -> 右臂放入目标托盘 |
