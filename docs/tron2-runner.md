# 从 Mac 启动 TRON2 评测

在 Mac 和 Linux 仿真机上检出同一提交。Mac 启动器只需要 Python 3.12 或更新版本，仿真机需要已安装 CaP-X 依赖的 Linux Python 环境。准备 LimX 控制器、SDK 和隔离的 `/opt` 配置，具体依赖见 [TRON2 开发文档](tron2.md)。

从仓库根目录复制机器配置示例，并填入本机和远端的实际位置。远端仓库、Python、控制器、SDK、配置和输出目录分别设置，可以放在各自的位置。

```bash
mkdir -p ~/Cap-X-experiments
cp configs/tron2.example.toml ~/Cap-X-experiments/tron2.toml
```

## 运行和续跑

```bash
python3 -m capx.cli.tron2 --site-config ~/Cap-X-experiments/tron2.toml \
  --run-id tron2_m2_01 --conditions M2 --seeds 3 --max-code-blocks 8
```

`M2` 是 `v2:M2` 的简写，默认任务为 `cube-lift`。执行叠方块时指定 `--task cube-stack`。M3 默认通过 Mac 上已登录的 Codex CLI 做视觉差分，可用 `CODEX_BIN` 选择其位置，也可用 `--vdm-backend qwen` 使用 A800 上的 Qwen。

```bash
python3 -m capx.cli.tron2 --site-config ~/Cap-X-experiments/tron2.toml \
  --run-id tron2_stack_m2_m3_01 --task cube-stack --conditions M2 M3 \
  --seeds 3 --max-code-blocks 8 --vdm-backend qwen --workers 2
```

默认按种子串行运行，`--workers 2` 最多并行两个仿真试次。显式指定 `--workers` 时，暂时拿不到卡的试次会等待空闲卡。所有试次共用一个 A800 服务，模型请求逐条处理。用 `--sim-gpu` 或 `--sim-gpus` 可以指定仿真卡。

新版批次看板默认在 [http://127.0.0.1:8120/](http://127.0.0.1:8120/)。启动器默认记录模型请求、回复、工具步骤、相机和录像，并打印定位到每次尝试的链接。用 `--dashboard-port` 选择端口，链接会沿用该端口。看板进程和评测独立，浏览器可随时关掉，服务重启后可继续查看同一尝试。评测期间保持 Mac 启动器和 SSH 连接运行。

`Ctrl+C` 停止当前运行的试次。继续同一批次时，使用原批次号。

```bash
python3 -m capx.cli.tron2 --site-config ~/Cap-X-experiments/tron2.toml \
  --resume tron2_m2_01
```

续跑使用批次记录的任务、档位、种子、代码预算和视觉差分后端。已有完整结果和录像的试次会跳过，其余试次从重置开始新 attempt。每次记录仿真代码的提交号和工作区改动。

## 输出与看板

Mac 上默认写入仓库同级的 `Cap-X-experiments/tron2_dashboard_runs/`。可以通过 `CAPX_EXPERIMENTS` 配置本机实验根目录，或通过 `--runs-dir` 直接指定看板批次目录。Linux 仿真机写入机器配置中的 `sim_runs`，包括下载回 Mac 所需的录像和日志。

从源码首次使用时先构建前端。单独启动看板时，使用与启动器相同的批次目录。

```bash
npm --prefix web-ui ci
npm --prefix web-ui run build
python3 -m capx.web.dashboard --runs-dir ~/Cap-X-experiments/tron2_dashboard_runs
```

打包 wheel 时，先运行上述前端构建，再运行 `uv build --wheel`。两个正式页面和显式回退所需的静态资源都会一起打包。

`GET /health` 返回协议和解析后的绝对批次目录。启动器用它判断当前端口上的服务是否可复用。如果根目录不同或端口已有其他服务，可以用 `--dashboard-port` 指定空闲端口。新版支持从旧 `?run=` 链接打开试次，也可以直接使用 `?attempt=` 链接定位一次具体重试。使用 `--archive-root` 可另外挂入只读历史目录。

需要回退时，先停止该端口对应的看板进程，再用显式参数启动旧版。再次切换回新版时，停止旧版并用上面的正式命令恢复。两次操作都使用同一批次目录。要同时打开旧版，可指定独立端口，例如 `--port 8122`。

```bash
python3 -m capx.web.dashboard --legacy --runs-dir ~/Cap-X-experiments/tron2_dashboard_runs
```

从启动器选用旧版时传 `--legacy-dashboard`。评测记录默认继续写入。需要对照结构化采集开启和关闭的行为时，使用 `--no-dashboard-recording`，录像和基础评测产物仍会保存。

单试次交互使用另一条入口，由 `--web-ui` 启动的服务默认监听 8200。

```bash
python -m capx.envs.launch --config-path /path/to/profile.yaml --web-ui True
```

看板也能打开共享 Harness 的 Franka 结果目录，或 Route 2 单独生成的 CGN 评测目录。传入包含 `summaries.txt` 或 `results.json` 的目录。

```bash
python3 -m capx.web.dashboard --evaluation-dir /path/to/evaluation --port 8120
```

## Qwen 推理服务

自启动服务使用 Qwen3.8-27B、单卡 BF16、vLLM 0.29.0、原生 FlashInfer 解码、PIECEWISE CUDA Graph 和 MTP5。默认上下文为 65,536 token，单并发、每批最多 8,192 token，支持四张 640×480 图。启动会校验模型上下文和实际解码后端。M2 和使用 Qwen 差分的 M3 会在开跑前用四张原分辨率图片做预检。批次的 `a800.json` 记录启动方式和模型上下文，自启动时也记录推理配置。

通过机器配置的 `a800_base` 或参数 `--a800-base` 指定推理主机上的工作目录。目录中需要 `pear_official_runtime/` 提供 CUDA 工具链、`models/Qwen3.8-27B/` 提供模型，以及 `capx-runtime/qwen27b-vllm029/` 提供独立的 vLLM 0.29.0 环境。实测环境使用 FlashInfer Python 和 cubin 0.6.18。可用 `--a800-gpu` 指定卡，或用 `--a800-max-model-len` 显式调整自启动服务的上下文。

冷启动需要加载权重并编译 CUDA 图，默认最多等待 20 分钟。

使用 `--a800-port` 可复用已有的回环端口。复用服务采用原启动者的配置，也需要通过图像预检。
