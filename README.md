


# CaP-X

### A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation

[Project Page](https://capgym.github.io/) &ensp;|&ensp; [Paper](https://arxiv.org/abs/2603.22435) 

**Max Fu<sup>&#42;,1,2</sup>, Justin Yu<sup>&#42;,2</sup>, Karim El-Refai<sup>&#42;,2</sup>, Ethan Kou<sup>&#42;,2</sup>, Haoru Xue<sup>&#42;,1,2</sup>,
Huang Huang<sup>3</sup>, Wenli Xiao<sup>4</sup>, Guanzhi Wang<sup>1</sup>, Fei-Fei Li<sup>3</sup>, Guanya Shi<sup>4</sup>, Jiajun Wu<sup>3</sup>,
Shankar Sastry<sup>2</sup>, Yuke Zhu<sup>1</sup>, Ken Goldberg<sup>&dagger;,2</sup>, Jim Fan<sup>&dagger;,1</sup>**

<sup>1</sup>NVIDIA &ensp; <sup>2</sup>UC Berkeley &ensp; <sup>3</sup>Stanford University &ensp; <sup>4</sup>Carnegie Mellon University

<sup>&#42;</sup>Equal contribution &ensp; <sup>&dagger;</sup>Equal advising



---
**CaP-X** is an open-access framework for systematically studying Code-as-Policy agents in robot manipulation. It consists of four components:


| Component      | What it does                                                                                                                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **CaP-Gym**    | Interactive Gymnasium environments where agents control robots by generating Python code that composes perception and control primitives. 39 tasks across Robosuite, LIBERO-PRO, and BEHAVIOR. |
| **CaP-Bench**  | Systematic benchmark evaluating coding agents across abstraction levels, interaction modes, and visual grounding modalities. 8 tiers (S1-S4 single-turn, M1-M4 multi-turn).                    |
| **CaP-Agent0** | Training-free agentic framework with multi-turn visual differencing, auto-synthesized skill libraries, and parallel ensembled reasoning.                                                       |
| **CaP-RL**     | Reinforcement learning on the coding agent via GRPO, using environment rewards to post-train language models. Transfers from sim to real with minimal gap.                                     |


---

## Repository Architecture / 仓库架构

本仓库基于原版 CaP-X，原生接入 LimX TRON2，并保留 Franka、R1Pro、Robosuite、LIBERO-PRO 和 BEHAVIOR 的原有支持。目标是在同一套 Code-as-Policy 框架中研究 VLM Agent Harness，而不是为每台机器人维护一套独立的 Agent。

- **共享 Harness**：任务调度、模型推理、代码执行流程、多轮反馈与评测产物。
- **可替换的机器人与工具接口**：不同机器人的控制能力、感知方式和 API 由任务配置选定。
- **独立的物理环境**：负责真实或仿真的机器人状态、观测、任务完成条件和 Reward。
- **代码与实验分离**：普通 Git clone 只维护正式项目；实验数据、模型权重、外部 SDK 和机器私有配置不提交到 Git。

### 1. 部署架构：Mac / 4090w / A800

```mermaid
flowchart TB
    Repo["GitHub: bcTiann/cap-x · main"]
    subgraph Mac["Mac · 开发与实验管理"]
        direction TB
        MC["Cap-X/ · 普通 clone"]
        MD["Cap-X-experiments/ · 配置、日志、录像"]
        ML["Launcher / Dashboard / Notebook"]
        MC --> ML
        ML --> MD
    end
    subgraph Sim["4090w · 仿真与控制"]
        direction TB
        SC["Cap-X/ · 普通 clone"]
        SR["MuJoCo / LimX Controller / SAM3 / CGN"]
        SD["Cap-X-experiments/ · 实验产物"]
        SC --> SR
        SR --> SD
    end
    subgraph Model["A800 · VLM 推理"]
        Q["Qwen3.8-27B / vLLM"]
        P["64K context · MTP5 · Native FlashInfer"]
        Q --- P
    end
    Repo --> MC
    Repo --> SC
    ML <-->|SSH 调度与事件回传| SR
    SR <-->|OpenAI-compatible API| Q
```

Mac 与 4090w 使用同一个正式仓库的独立 clone；实验开始前应对齐代码版本，启动器会检查并记录代码 provenance。A800 只负责模型推理，不是第三套 CaP-X 开发工作区。

```text
# Mac 用户主目录、4090w 工作目录
workspace/
├── Cap-X/                    # 唯一正式 Git checkout
│   ├── .git/
│   ├── capx/                 # Python package: import capx
│   └── ...
└── Cap-X-experiments/        # 独立的实验数据与机器配置
```

`Cap-X-experiments/` 默认位于 checkout 同级，可以通过 `CAPX_EXPERIMENTS` 修改。个人配置从 [configs/tron2.example.toml](configs/tron2.example.toml) 复制后填写，保存在仓库外；不需要嵌套的旧 CaP-X 或 tron2-sim 工作区。

### 2. 实际仓库结构

下面是合并 TRON2 后的精简目录树，省略资源文件、部分任务及辅助脚本。

```text
Cap-X/
├── capx/                         # 核心 Python package
│   ├── harness/                  # 共享评测 Harness
│   │   ├── runner.py             # 批量调度、超时、重试、服务管理
│   │   ├── trial.py              # 单次试验与 Agent Loop
│   │   └── settings.py           # TrialOptions、CameraLabels
│   ├── cli/                      # 跨机器实验启动与部署
│   │   ├── tron2.py              # Mac 启动器、续跑、SSH 调度
│   │   └── tron2_episode.py      # 远端单次 episode 启动器
│   ├── llm/
│   │   └── client.py             # 模型请求与回复处理
│   ├── integrations/             # 机器人、感知、运动工具 API
│   ├── envs/
│   │   ├── base.py               # 底层环境抽象与注册
│   │   ├── launch.py             # 通用评测入口
│   │   ├── configs/              # 加载与实例化配置
│   │   ├── simulators/           # 底层仿真/真实环境
│   │   └── tasks/                # Code-as-Policy 任务与执行环境
│   ├── assets/                   # 机器人及场景资源
│   ├── serving/                  # 感知与模型推理服务
│   ├── skills/                   # 技能库
│   ├── third_party/              # 第三方组件
│   ├── utils/                    # Prompt、记录、路径等通用工具
│   └── web/                      # Dashboard、Web 后端及静态资源
├── env_configs/                  # 任务与评测 YAML
│   ├── cube_lifting/
│   ├── cube_stack/
│   ├── libero/
│   ├── r1pro/
│   ├── tron2/
│   └── ...
├── configs/                      # 机器部署配置模板
├── scripts/                      # 启动、评测、训练与诊断脚本
│   ├── run_tron2_route2.sh
│   ├── run_tron2_model.py
│   └── tron2/
│       ├── start_a800.sh
│       └── stop_a800.py
├── tests/                        # 自动化测试
├── docs/                         # 开发与使用文档
├── web-ui/                       # 原有交互 Web 前端
├── verl_agent_reward/            # 原有 RL reward 接口
├── README.md
├── pyproject.toml
└── uv.lock
```

### 3. 共享 Harness、机器人接口与任务环境

```mermaid
flowchart TB
    VLM["VLM / Coding Agent"]
    LLM["llm/client.py · Model API"]
    subgraph H["Shared Harness · capx/harness/"]
        R["runner.py · 调度"]
        T["trial.py · Agent Loop"]
        S["settings.py · 配置"]
        R --> T
        S --> T
    end
    E["envs/tasks/ · Prompt / Python execution / observation"]
    I["integrations/ · 注册的机器人与感知 API"]
    B["envs/simulators/ · 物理环境与 Reward"]
    F["Franka · Robosuite / LIBERO / Real"]
    G["R1Pro · BEHAVIOR"]
    TR["TRON2 · MuJoCo + LimX Controller"]
    VLM <--> LLM
    LLM <--> T
    T <-->|env.step(code)| E
    E --> I
    E --> B
    I <--> B
    B --- F
    B --- G
    B --- TR
```

三个核心职责不应混淆：Harness 决定何时询问模型、执行代码和反馈；任务环境决定任务描述、API 集合和执行语义；机器人 integration 实现具体的感知与动作，底层环境提供状态及奖励。上图表示模块职责与交互关系，不是每个函数的精确调用图。

#### 3.1 [capx/harness/](capx/harness/)：Agent Loop

| 文件 | 职责 |
| --- | --- |
| [runner.py](capx/harness/runner.py) | 评测调度、批量/并行试次、服务管理、超时与重试 |
| [trial.py](capx/harness/trial.py) | 初始代码生成、逐代码块执行、多轮决策、视觉差分、日志与视频 |
| [settings.py](capx/harness/settings.py) | `TrialOptions`：超时、代码块预算、模型请求参数、相机标签、console feedback |

```mermaid
flowchart TD
    A["Reset environment"]
    B["Build initial prompt · task / API docs / observations"]
    C["Query VLM · extract Python code"]
    D["Execute one code block · env.step(code)"]
    E["Collect observations / stdout / stderr / reward"]
    F{"Multi-turn decision available within budget?"}
    G["Build feedback prompt · images or visual differencing if enabled"]
    H{"Model decision"}
    Z["Finalize trial · reward / code / logs / video"]
    A --> B --> C --> D --> E --> F
    F -->|Yes| G --> H
    H -->|REGENERATE| C2["Extract replacement code"] --> D
    H -->|FINISH or stop| Z
    F -->|No| J{"Any remaining executable code within budget?"}
    J -->|Yes| D
    J -->|No| Z
```

核心入口是 `_run_single_trial()`（`trial.py`）。模型的输出是 Python 代码，而不是直接的关节指令。具体 Prompt 组成及 Python 执行还分布在 `envs/tasks/base.py`、任务类和 `utils/launch_utils.py`；Harness 目录并不包含所有 Agent 逻辑。Oracle 评测可以跳过模型生成；超时、异常与输出截断也可能提前结束试次。

#### 3.2 [capx/integrations/](capx/integrations/)：机器人与工具 API

```text
integrations/
├── base_api.py
├── franka/
├── r1pro/
├── robosuite/
├── libero/
├── tron2/
├── vision/
│   ├── sam3.py
│   ├── sam2.py
│   ├── graspnet.py
│   ├── molmo.py
│   └── owlvit.py
└── motion/
    ├── pyroki.py
    ├── curobo.py
    └── ...
```

[base_api.py](capx/integrations/base_api.py) 定义 `ApiBase` 和 API 注册机制。各 API 类的 `functions()` 返回模型可直接调用的函数映射，`combined_doc()` 提供相应说明。任务配置通过 API 名称选择工具，不必修改共享 Agent Loop。

TRON2 RGB-D 模式使用 [Tron2RgbdNoCgnHighApi](capx/integrations/tron2/control_rgbd.py)，当前暴露：

| API | 用途 |
| --- | --- |
| `observe_object()` | SAM3 分割、深度反投影与 base-frame 可见表面测量 |
| `observe_wrist_object()` | 左腕 RGB 二维观测（相机可用时注册） |
| `make_grasp_pose()` | 将选定的夹指接触几何转换为 TCP 位姿 |
| `get_left_ee_pose()` | 当前测得的左臂 TCP 位姿 |
| `check_pose_left()` | 检查目标位姿的运动可行性 |
| `goto_pose_left()` | 执行到目标 TCP 的运动 |
| `open_gripper_left()` / `close_gripper_left()` | 控制夹爪 |

这里是 RGB-D、无 CGN 候选的路线；CGN 与 privileged/reduced 模式使用各自的 API 类。API 注册列表是模型的工具契约，不等于安全隔离边界。

#### 3.3 [capx/integrations/tron2/](capx/integrations/tron2/)：TRON2 控制技术栈

| 模块 | 职责 |
| --- | --- |
| `control_rgbd.py` / `control_cgn.py` / `control_privileged.py` / `control_reduced.py` | 不同感知及控制抽象层级 |
| `left_motion.py` | 共享左臂 TCP 运动入口、后端选择、测量验证 |
| `grasp_feasibility.py` / `grasp_quality.py` | 本地 IK、可行性检查、候选排序 |
| `servoj.py` / `servoj_trajectory.py` | 关节轨迹重采样、ServoJ 流式执行 |
| `official_client.py` | LimX 官方控制器通信 |
| `motor_sim.py` | SDK 电机命令、力矩计算、状态回传 |
| `collision_observer.py` | 可选碰撞观测与中断 |
| `cameras.py` / `tron2_camera_rig.json` | 相机模型与配置 |
| `model_feedback.py` / `trial_telemetry.py` | 模型反馈与试次遥测 |

默认运动后端为本地规划 + ServoJ（300 Hz）；MoveJ 和 MoveP 仍可通过配置选择。以下是默认后端的逻辑调用链：

```mermaid
flowchart TD
    A["goto_pose_left · control_rgbd.py"]
    B["left_motion.py · TCP target"]
    C["grasp_feasibility.py · local IK / path"]
    D["servoj.py + servoj_trajectory.py · resample at 300 Hz"]
    E["official_client.py · ServoJ"]
    F["LimX Controller"]
    G["motor_sim.py · motor command to torque"]
    H["MuJoCo · physics step"]
    A --> B --> C --> D --> E --> F --> G --> H
    H -. measured joint state .-> G
    G -. SDK feedback .-> F
    H -. measured TCP .-> B
```

TCP 位置采用 `base_Link` 坐标系（米），四元数采用 WXYZ 顺序。运动结束后验证测得的 TCP；可选碰撞 observer 可以中断流式执行。提方块、叠方块均使用各自试次内的单一 MuJoCo world，避免把控制与观测分到不同物理世界。

#### 3.4 [capx/envs/](capx/envs/)：物理环境与任务语义

```text
envs/
├── launch.py
├── base.py
├── configs/
│   ├── instantiate.py
│   └── loader.py
├── simulators/
│   ├── robosuite_cube_lift.py
│   ├── robosuite_cubes.py
│   ├── tron2_cube_lift.py
│   ├── tron2_cube_stack.py
│   └── ...
└── tasks/
    ├── base.py
    ├── franka/
    ├── r1pro/
    └── tron2/
        ├── rgbd_tasks.py
        ├── tron2_cube_lift.py
        ├── tron2_cube_lift_reduced.py
        └── tron2_cube_lift_visual.py
```

- `simulators/`：底层物理状态、reset、相机、控制、Reward 和完成条件。
- `tasks/`：任务 Prompt、API 选择、Python 执行和面向 Agent 的反馈。

[CodeExecutionEnvBase](capx/envs/tasks/base.py) 是共享任务执行基类，代码字符串就是 action：

```python
obs, reward, terminated, truncated, info = env.step(code)
```

执行器通过 Python `exec()` 执行代码，保留同一 episode 的执行命名空间，并捕获 stdout、stderr；新 episode 重置命名空间。Reward 由底层环境计算，而不是由 VLM 自评决定。这里的 Python 执行机制不是独立的安全沙箱。

#### 3.5 [capx/llm/](capx/llm/) 与 [capx/serving/](capx/serving/)：模型通信与服务

[llm/client.py](capx/llm/client.py) 负责模型请求、流式响应、参数、错误和 ensemble 等逻辑；[serving/](capx/serving/) 包含 SAM3、Contact-GraspNet、PyRoKi、cuRobo、vLLM/OpenRouter 等服务的启动或实现。A800 的专用 Qwen 启动配置在 [scripts/tron2/start_a800.sh](scripts/tron2/start_a800.sh)。

当前验证过的 A800 自启动 profile：

| 参数 | 配置 |
| --- | --- |
| Model / hardware | Qwen3.8-27B / 单张 A800 |
| Precision | BF16 |
| vLLM | 0.29.0 |
| Context | 65,536 tokens |
| Speculative decoding | MTP5 |
| Decode backend | Native FlashInfer |
| CUDA Graph | PIECEWISE |
| 自启动服务并发 | 1 |
| 冷启动等待上限 | 20 分钟 |

这些是部署 profile，不是 Harness 对模型或硬件的固有要求。

### 4. 任务配置与完整实验调用链

[env_configs/](env_configs/) 保留原版任务配置，并增加 [env_configs/tron2/](env_configs/tron2/)。例如 [TRON2 RGB-D 叠方块配置](env_configs/tron2/tron2_cube_stack_rgbd.yaml) 的核心部分：

```yaml
env:
  _target_: capx.envs.tasks.tron2.rgbd_tasks.Tron2CubeStackRgbdCodeEnv
  cfg:
    _target_: capx.envs.tasks.base.CodeExecEnvConfig
    low_level: tron2_cube_stack_onboard
    privileged: false
    enable_render: true
    apis:
      - Tron2RgbdNoCgnHighApi
```

这决定使用哪个任务、底层环境、特权观测设置和工具集。上面仅为节选，完整 YAML 还包含多轮 Prompt、感知服务和记录配置。

TRON2 RGB-D 当前支持 M1–M3：M1 使用 console feedback；M2 增加原始 RGB 图像反馈；M3 使用视觉差分文本。三种模式均可通过注册的 RGB-D 工具进行三维测量。V1/V2 Prompt、代码块预算及模型请求设置使用显式参数；不依赖运行时搜索并替换 Python 源代码。

```mermaid
flowchart TB
    subgraph Mac["Mac"]
        A["capx.cli.tron2 · run / resume"]
        D["capx.web.dashboard · live events / recordings"]
        Config["Site TOML · paths / hosts"]
        Config --> A
        A --> D
    end
    subgraph Sim["4090w"]
        B["capx.cli.tron2_episode"]
        C["scripts/run_tron2_route2.sh"]
        E["scripts/run_tron2_model.py"]
        H["Shared harness.runner / harness.trial"]
        P["TRON2 environment / controller / perception"]
        B --> C --> E --> H
        H <--> P
    end
    subgraph GPU["A800"]
        M["Qwen · OpenAI-compatible endpoint"]
    end
    F["Franka / R1Pro · envs/launch.py"]
    A -->|SSH launch| B
    B -->|events / artifacts| D
    H <--> M
    F --> H
```

Franka / R1Pro 使用通用 headless 入口 [envs/launch.py](capx/envs/launch.py)；TRON2 还需启动 LimX 控制器、隔离运行环境、GPU 调度和远端事件回传，因此保留专门 CLI。两条 headless 路径最终复用单次 trial 逻辑，并不需要重复的 Agent Harness。看板可以读取共享 Harness 产物；原交互 Web UI 与记录回放看板仍是不同入口。

Mac 启动 TRON2 M2 叠方块示例（先按部署文档准备机器配置）：

```bash
cd ~/Cap-X
python3 -m capx.cli.tron2 \
  --site-config ~/Cap-X-experiments/tron2.toml \
  --run-id tron2_stack_m2_01 \
  --task cube-stack \
  --conditions M2 \
  --seeds 3 \
  --max-code-blocks 8
```

默认看板端口为 8120。续跑使用同一批次 ID 和 `--resume`。完整安装、GPU 分配、M3 视觉差分、A800 配置与续跑说明见 [TRON2 Runner Guide](docs/tron2-runner.md)。

### 5. 开发与研究入口

| 想修改或研究什么 | 从哪里开始 |
| --- | --- |
| Agent Loop、上下文与多轮决策 | [harness/trial.py](capx/harness/trial.py)、[utils/launch_utils.py](capx/utils/launch_utils.py) |
| 代码执行与 API 注册 | [envs/tasks/base.py](capx/envs/tasks/base.py)、[integrations/base_api.py](capx/integrations/base_api.py) |
| TRON2 Prompt V1/V2 | [envs/tasks/tron2/rgbd_tasks.py](capx/envs/tasks/tron2/rgbd_tasks.py) |
| 机器人工具与感知方式 | [integrations/tron2/](capx/integrations/tron2/)、[integrations/vision/](capx/integrations/vision/) |
| IK、轨迹与 ServoJ | [grasp_feasibility.py](capx/integrations/tron2/grasp_feasibility.py)、[servoj.py](capx/integrations/tron2/servoj.py) |
| 电机与相机 | [motor_sim.py](capx/integrations/tron2/motor_sim.py)、[cameras.py](capx/integrations/tron2/cameras.py) |
| 增加任务、Reward 与评测配置 | [envs/simulators/](capx/envs/simulators/)、[envs/tasks/](capx/envs/tasks/)、[env_configs/](env_configs/) |
| 模型推理与部署 | [llm/client.py](capx/llm/client.py)、[serving/](capx/serving/)、[scripts/tron2/](scripts/tron2/) |
| 实时看板与结果回放 | [web/dashboard.py](capx/web/dashboard.py)、[web/dashboard_instrumentation.py](capx/web/dashboard_instrumentation.py) |
| 技能库与 RL 后训练 | [skills/](capx/skills/)、[verl_agent_reward/](verl_agent_reward/)、[RL training guide](docs/rl-training.md) |

建议首次阅读顺序：`harness/trial.py` → `envs/tasks/base.py` → `envs/tasks/tron2/rgbd_tasks.py` → `integrations/tron2/control_rgbd.py` → `integrations/tron2/left_motion.py`。先理解完整的 Agent Loop，再深入具体机器人控制实现。

### 6. 迁移验收基线

以下是 [PR #1](https://github.com/bcTiann/cap-x/pull/1) 记录的迁移验收结果（2026-12-01，merge commit `3af8c39`），用于区分软件回归与模型能力验证。

| 验收项目 | 结果 |
| --- | --- |
| Franka 原版回归 / 感知服务测试 | 通过 / 40 项通过 |
| Franka 共享 Harness 提方块（Oracle） | Reward 1.0 |
| TRON2 RGB-D 历史回复重放 | 提方块 11.53 cm、叠方块完成；Reward 均为 1.0 |
| TRON2 实时 A800 Qwen（M2, seed 3） | 提方块 14.02 cm、叠方块完成；Reward 均为 1.0 |
| CGN 新候选生成与固定候选回归 | 生成成功；固定候选迁移前后均 Reward 0.0 |
| Dashboard / 记录 | 通过 |

这些是特定验收试次，不是统计成功率。CGN 抓取失败仍需解决；保留原版 RL 组件不代表 TRON2 的强化学习后训练已经跑通。

---


## Installation

CaP-X uses [uv](https://docs.astral.sh/uv/) for dependency management. Requires **Python 3.10** and a **CUDA-capable GPU**.

```bash
git clone --recurse-submodules https://github.com/bcTiann/cap-x.git Cap-X
cd Cap-X
git remote add upstream https://github.com/capgym/cap-x.git

# Or if already cloned without --recurse-submodules:
git submodule update --init --recursive

# Install uv (if not present)
curl -LsSf https://astral.sh/uv/install.sh | sh

uv python install 3.10 && uv venv -p 3.10

# Base install
uv sync
```

### Simulator-specific setup

Pick **one** simulator family to install, as Robosuite (1.5.0) and LIBERO (`robosuite==1.4.0`) would be in conflict.

#### Robosuite

```bash
uv sync --extra robosuite
```

#### LIBERO-PRO

LIBERO requires a **separate virtual environment**.

```bash
uv venv .venv-libero --python 3.12
source .venv-libero/bin/activate
uv sync --active --extra libero --extra contactgraspnet
```

See [docs/libero-tasks.md](docs/libero-tasks.md) for running any of 130+ LIBERO tasks.

#### BEHAVIOR (Isaac Sim)

BEHAVIOR tasks run on NVIDIA Isaac Sim via OmniGibson. Requires Python 3.10 and CUDA 12.x.

```bash
cd capx/third_party/b1k
./uv_install.sh --dataset          # installs OmniGibson, Isaac Sim, BDDL, cuRobo, and downloads assets
cd ../../..                        # back to repo root

# Post-install fix — copy cuRobo JIT headers (run with b1k venv active)
source capx/third_party/b1k/.venv/bin/activate
cp capx/third_party/curobo/src/curobo/curobolib/cpp/*.h \
   $(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")/curobo/curobolib/cpp/
```

> The `--dataset` flag downloads robot assets, BEHAVIOR-1K scene/object assets, and 2025 challenge task instances. You will be prompted to accept the NVIDIA Isaac Sim EULA and BEHAVIOR dataset license. To auto-accept, add `--accept-dataset-tos`.

For headless servers:
```bash
sudo apt-get update && sudo apt-get install -y libegl1 libgl1
# Remove duplicate Vulkan ICD if present (causes segfault on multi-GPU systems)
sudo rm -f /usr/share/vulkan/icd.d/nvidia_icd.json
```

See [docs/behavior-tasks.md](docs/behavior-tasks.md) for task details and expected baselines.

### Optional extras

```bash
uv sync --extra verl             # RL training with VeRL/GRPO
uv sync --extra contactgraspnet  # Contact-GraspNet grasp planning
uv sync --extra curobo           # cuRobo GPU-accelerated IK & motion planning (requires CUDA)
```

## Quick Start

LimX TRON2 uses the same evaluation harness as Franka and R1Pro. See the
[TRON2 development and evaluation guide](docs/tron2.md) for controller setup,
RGB-D and CGN evaluations, and the dashboard.

Headless runs write to `Cap-X-experiments/` beside the checkout by default.
Set `CAPX_EXPERIMENTS` for a different experiment directory.

### 1. Perception servers (auto-launched)

Perception servers (SAM3, ContactGraspNet, PyRoKi) are **auto-launched** by the YAML config when you run an evaluation. No manual setup required for most configs.

> **SAM3 authentication:** SAM3 weights require HuggingFace access. Request access at the [SAM3 repo](https://github.com/facebookresearch/sam3), then authenticate locally with `huggingface-cli login`. Weights are cached after first download.

To pre-launch servers (e.g. for sharing across multiple eval runs):

```bash
# Start SAM3 + GraspNet + PyRoKi with automatic GPU allocation
uv run --no-sync --active capx/serving/launch_servers.py --profile default
```

Use `--dry-run` to preview the allocation. Other profiles:

```bash
--profile full      # All perception servers (SAM3, GraspNet, PyRoKi, OWL-ViT, SAM2)
--profile minimal   # PyRoKi only (for oracle/privileged evals)
```

### 2. Set up an LLM proxy

The evaluation harness queries an LLM through a local proxy that exposes an OpenAI-compatible API.

```bash
# OpenRouter (get a key at openrouter.ai/keys)
echo "sk-or-v1-your-key-here" > .openrouterkey
uv run --no-sync --active capx/serving/openrouter_server.py --key-file .openrouterkey --port 8110
```

> **Note:** `.openrouterkey` are git-ignored. The default server URL in configs is `http://127.0.0.1:8110/chat/completions`. 

See [docs/configuration.md](docs/configuration.md) for all provider options (OpenRouter, vLLM, custom).

### 3. Run evaluation

```bash
# Robosuite: single-turn benchmark (100 trials, 12 parallel workers)
uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml \
    --model "google/gemini-3.1-pro-preview"

# Robosuite: multi-turn with visual differencing
uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/cube_stack/franka_robosuite_cube_stack_multiturn_vdm.yaml \
    --model "google/gemini-3.1-pro-preview"

# LIBERO-PRO: spatial task (requires .venv-libero)
source .venv-libero/bin/activate
uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/libero/franka_libero_spatial_0.yaml \
    --model "google/gemini-3.1-pro-preview"

# BEHAVIOR: R1Pro radio pickup (20 trials) — requires b1k venv
source capx/third_party/b1k/.venv/bin/activate
OMNI_KIT_ACCEPT_EULA=YES OMNIGIBSON_HEADLESS=1 \
uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/r1pro/r1pro_pick_up_radio.yaml \
    --model "google/gemini-3.1-pro-preview"

# Interactive Web UI
uv run --no-sync --active capx/envs/launch.py \
    --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml \
    --web-ui True
# Open http://localhost:8200

# Regression tests
./scripts/regression_test.sh quick    # 10-trial smoke test (~30s)
./scripts/regression_test.sh test1    # Full single-turn (~3 min)
```

> **Tip (BEHAVIOR):** Isaac Sim uses `OMNIGIBSON_GPU_ID` (not `CUDA_VISIBLE_DEVICES`) to select the GPU. For best performance on multi-GPU systems, run perception servers on a separate GPU (e.g. `OMNIGIBSON_GPU_ID=0` for the eval, and pre-launch SAM3/GraspNet with `CUDA_VISIBLE_DEVICES=1`). Set `OMNI_KIT_ACCEPT_EULA=YES` and `OMNIGIBSON_HEADLESS=1` for headless evaluation.

---

## Documentation

| Guide | Contents |
| ----- | -------- |
| [TRON2 Development and Evaluation](docs/tron2.md) | TRON2 controller, assets, RGB-D and CGN evaluations |
| [TRON2 Runner Guide](docs/tron2-runner.md) | Mac launcher, 4090w, A800, dashboard and resume |
| [Adding Environments](docs/adding-environments.md) | Creating simulators, task environments, YAML configs |
| [Adding APIs](docs/adding-apis.md) | Implementing and registering new robot control APIs |
| [Configuration](docs/configuration.md) | YAML format, CLI flags, LLM provider setup |
| [LIBERO-PRO Tasks](docs/libero-tasks.md) | Setup, running any of 130+ LIBERO tasks, suite reference |
| [BEHAVIOR Tasks](docs/behavior-tasks.md) | Setup, R1Pro tasks, expected baselines, environment variables |
| [Development](docs/development.md) | Testing, linting, LIBERO/GraspNet setup, checkpoints, known issues |
| [Real-World Franka Panda Bringup](docs/real-franka.md) | Bringup with robots_realtime, real-robot QuickStart |
| [RL Training](docs/rl-training.md) | CaP-RL with GRPO/VeRL, sim-to-real transfer |
| [Skill Library Compilation](scripts/skill_library_compilation/README.md) | Analyze eval outputs, compile reusable skill libraries |

---

## Citation

```bibtex
@article{fu2025capx,
  title     = {{CaP-X}: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation},
  author    = {Fu, Max and Yu, Justin and El-Refai, Karim and Kou, Ethan and Xue, Haoru and Huang, Huang and Xiao, Wenli and Wang, Guanzhi and Li, Fei-Fei and Shi, Guanya and Wu, Jiajun and Sastry, Shankar and Zhu, Yuke and Goldberg, Ken and Fan, Jim},
  journal   = {arXiv preprint arXiv:2603.22435},
  year      = {2025},
  url       = {https://arxiv.org/abs/2603.22435}
}
```

## License

This project is released under the [MIT License](LICENSE).
