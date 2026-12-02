# CaP-X Web UI 迁移方案

**决策：复用原版 React + TypeScript 前端；保留现有实验调度和共享 Harness；只有一个 Web 服务入口。** 这不是把原生 JS 机械地翻译成 React，也不是把原版 Web 后端换回去。这里的“历史回放”指新版写出的实验。旧实验和文件原样保留，不导入、不补数据、不保留旧协议适配层。

审查基线：Mac checkout `3af8c39`；本地 `origin/main` 在 `cfa69f4`，两者之间没有 UI 或 Web 后端变化。以下是实施设计，不是已上线功能。

## 1. 现状与证据

| 路径 | 实际职责 | 迁移决定 |
|---|---|---|
| `web-ui/src/App.tsx`、`components/` | React/Vite 界面，有分屏、代码、图像、工具详情，也有默认 Franka 配置和单会话启动 | 复用 UI，不复用启动与会话状态 |
| `web-ui/src/hooks/useTrialState.ts`、`useWebSocket.ts`、`types/messages.ts` | 单个会话的 WebSocket 消息、恢复与命令；本地生成消息 ID | 换为按 attempt 寻址、有稳定顺序和断点续读的事件模型 |
| `capx/web/server.py` → `session_manager.py` → `async_trial_runner.py` | 原版 FastAPI、WS、Viser 代理；新 Session 会清理所有旧 Session；另跑了一遍代码生成、执行、多轮决策 | 只沿用 FastAPI 静态托管思路，不保留原 Web 运行路径 |
| `capx/web/dashboard.py`、`dashboard_history.py`、`dashboard_ui/` | 原生 JS 看板以轮询读取 manifest、事件和媒体。解析选中的 `active_attempt`，没有完整的重试选择。历史读取有固定指标白名单，前端再按任务及日志标记做特判 | 迁移有效交互及资产读取规则；删专用判断与旧前端 |
| `scripts/run_tron2_model.py`、`capx/web/dashboard_instrumentation.py` | 经 `ModelRequestOptions.post` 记录原始请求、回复、增量和错误；合并 Qwen streaming 成 Harness 期望的回复；另提供相机观察器 | 保持既有传输语义，把观察器迁到唯一记录路径；不能用开启 UI 来隐式切换是否 streaming |
| `capx/cli/tron2.py`、`capx/cli/tron2_episode.py` | Mac 发起并行/重试、维护 manifest，4090w 启动隔离进程并通过 SSH 回传，Mac 原子写入；A800 只做 Qwen 服务 | 保留调度、资源归属、租约、启动参数、取消及同步方式 |
| `capx/harness/runner.py`、`trial.py` | 真实执行入口及单试次循环：初始请求 → 执行代码块 → 多轮决策 → 保存/评测 | 保持唯一循环；加可选的观测接口，不重写环境、控制器、奖励或提示词 |
| `capx/utils/execution_logger.py`、`capx/integrations/base_api.py` | 工具日志 API 已有，支持步骤更新、文字和图片；现有执行上下文及回调是模块全局 | 重用 logger 与 hook；从测试确认隔离和传播，不引入第二个 logger。当前 `capx/web/execution_logger.py` 只是转发 |

实查基线：原看板的数据入口可读正式 TRON2 叠块验收记录（6 个请求、6 个回复、1,249 条 delta、31 条 note、合并录像）。它也能读有真实仿真执行但模型回复来自归档的重放记录。两者都不是“仅重放模型请求”，新 UI 必须区分这三种来源。旧记录只用于了解现有功能，不作为新协议的输入。

## 2. 前端复用清单

| 原版组件 | 复用方案 |
|---|---|
| Vite/TypeScript、Tailwind 主题、Logo，`App.tsx` 拖动代码 | 保留工程与视觉基础。将拖动逻辑抽为 `SplitPane`，支持鼠标、触控和键盘，不带原 App 默认配置或自动启动 |
| `CodeBlock.tsx`、`ThinkingSection.tsx` | 保留高亮、行号、复制、折叠；流式草稿不反复高亮，代码块完成再高亮。未知语言纯文本。推理区仅在响应实际包含时显示 |
| `ImageViewer.tsx` | 保留点击放大与 Escape；支持同源相对媒体 URL（原组件会把这类 URL 误当 base64），并补焦点返回 |
| `ExecutionDetailDropdown.tsx` | 保留折叠与图片网格；按 block 和 step 稳定 ID 关联；步骤更新覆盖自身而不是新增一步；原始文字用保留换行的文本呈现 |
| `ChatPanel`、`ChatMessage`、`MessageList` | 保留时间线布局与通用展示组件，替换单会话视图数据。任务说明单独显示；请求、回复、模型增量、stdout/stderr、工具日志、评测指标各自呈现；查看旧内容时不强制跟随最新 |
| `VisualizationPanel.tsx` | 复用右侧面板外壳；重做相机/录像源选择与跟随/固定视角。相机用描述符列表，今天即使只有一个源也不写死。Viser iframe 留作未来选定 run 的可选视图，不搬当前全局代理 |
| `ChatInput`、`ConfigStartControl` | 不接到普通监控页；输入组件可在 Debug Mode 重用，原启动表单不直接搬（它会提交模型、温度、URL 等独立默认值） |

新增实验浏览器：**当前评测 / 历史回放** → 批次 → 试次（seed）→ 第几次尝试。可按任务名、机器人、模型/档位、状态、日期与运行 ID 搜索筛选。回放标出“真实推理+执行 / 固定回复+仿真实跑 / 仅请求回放”，后者没有机器人结果就明确显示没有，不能判为评测失败。

## 3. 一份任务无关的事件协议

服务端以 Python 的有类型模型为源，在 CI 校验/导出 TypeScript 联合类型。首版只做一种 schema，不维护并行旧版。事件头：

```ts
type EventHeader = {
  version: 1;
  batchId: string; trialId: string; attemptId: string;
  seq: number;                  // 同一个 attempt 内递增；不是全系统时间顺序
  timestamp: string;            // UTC ISO 8601
  elapsedMs: number;            // attempt 自己的时钟，从开始到现在
  turn?: number; blockId?: string; requestId?: string;
};
type Metric = {
  key: string;
  value: number | boolean | string | null;
  unit?: string;
};
```

| kind | 内容与规则 |
|---|---|
| `attempt.state` | queued/running/finalizing/terminal 等状态、结束原因；另有 `stage.changed` 记录阶段开始（排队、初始化、模型、执行、保存），阶段名不按任务推断 |
| `model.request`、`model.delta`、`model.response` | 按 requestId 关联，区分 coding / visual-differencing；delta 区分 text/reasoning；最终回复作为权威版本，失败需显式标记，保留已收到的部分。请求/回复指向经脱敏的原始 JSON 工件及观测附件 |
| `execution.started`、`execution.finished`、`tool.step` | 按 blockId 关联源码、耗时、退出码、原样 stdout/stderr；按稳定 step ID 更新工具详情及附件，不生成解释性字幕 |
| `camera.frame`、`media.ready` | sourceId、媒体类型、时间及同源 assetId；帧使用独立资源，实时预览只保留最新帧；录像和指定观察图片可回放 |
| `metrics.recorded`、`log.message` | 指标按原键和值显示，单位由生产方传；缺值用空值，不猜单位或判分。保留原始日志与来源/级别（若源头提供） |

元数据单独记录环境、任务说明、只读实验配置、模式、开始/结束时间和可用媒体。事件接收和出产的时间不能混算：模型/执行阶段用该 attempt 的单调时钟；Mac 排队与同步另计。运行时显示总耗时和当前阶段秒数，结束冻结；回放展示记录里的时间，不用加载网页的时间冒充。每次重试单独计时。

HTTP 用三类读取：`GET /api/batches`、`GET /api/attempts/{id}`、`GET /api/attempts/{id}/events?after=<seq>&limit=<N>`，另有受限媒体路由。沿用小间隔游标轮询做第一版实时推送，跑现有千条级 delta 样本的负载测试；没有实际延迟问题就不加 WS/SSE。断线和切换时靠 attemptId + seq 恢复、去重；读录像只读已落盘内容，支持 Range。前端不解析目录，不执行模型代码。凭据在写盘前脱敏，日志按文本呈现，资产限定配置的根目录与同源，服务默认监听 Mac loopback。

## 4. 后端整合和目标树

- **仍由 Mac CLI 发起真实评测**：Mac 继续调度 4090w/A800、同步档案，4090w 只调用现有 Harness。Web 进程只读实验数据并服务 UI；浏览器开关、换试次或 Web 重启都不得取消评测。现有 `--dashboard-port` 切到唯一 Web 服务；探测接口验证对应实验根目录和协议，不再假设旧服务接口。
- 记录链一条：**Harness 的观测 hook / 既有模型传输和工具日志 → 每 attempt 的事件和工件 → Mac 持久化 → 一个 Web API**。新记录的元数据记录所有尝试，既有调度用的 `active_attempt` 可保留为当前指针，不再用它决定旧尝试不可见。不改实验根目录设置。旧数据可不参与索引。
- `env.step(code)` 周围开启/结束 logger 上下文，`finally` 确保异常时收尾。在同一时间只有一个试次的 worker 内接回调用处，并验证位置与作用域。若机器人复用子线程，同一进程内有并发，显式传递/隔离记录上下文；禁止多个试次共享模块全局回调。logger 输出只给观察端；不把新日志摘要追加到生成请求。
- 原 `--web-ui` 入口需要显式切到唯一 Web 启动路径或移除旧语义，不得悄悄退回旧 loop。未来 Debug Mode 用已选配置启动独立 worker，复用同一 `trial.py`，在代码块前后设计可选暂停和人工输入点；普通评测不启用、不接受注入，不复用原版线程强制中断或随意指定外部 URL 的启动接口。上线要求保留当前看板监控功能，不要求提前做 Debug 控制台、3D 服务或多相机拼图。

```text
web-ui/                          # 唯一前端
  src/
    App.tsx
    components/                  # SplitPane、CodeBlock、ImageViewer、工具详情
    experiments/                 # 批次 / 试次 / 尝试列表、筛选
    attempt/                     # 时间线、耗时、指标、相机与录像
    api/                         # 事件类型、API、游标状态
capx/
  harness/
    runner.py / trial.py        # 现有评测循环；新增可选观察点
    telemetry.py                # 事件定义、观察器接口与单 attempt 记录器
  utils/execution_logger.py      # 既有工具日志
  cli/tron2.py / tron2_episode.py # 现有调度及转发
  web/
    server.py                    # 唯一 Web 服务，API 与 React dist
    records.py                   # 新版实验索引、事件页和媒体定位
tests/                           # 协议、索引、行为对比
web-ui/tests/                    # 浏览器验收
```

## 5. 实施顺序与退出条件

1. **打通一个真实链路**：写新版协议与记录器；用现有配置、保存的固定回复和仿真/受控测试证明记录开关对请求、代码提取、执行顺序、reward、终止原因、重试无影响。同一配置下只比较开关观察器，新 UI 不自行重发或更改请求。模型和仿真测试即使没有前端也能跑。
2. **React 纵切**：同一试次在新 UI 可看原请求、流式回复、工具详情、相机、录像与耗时；再做批次、重试、筛选和回放。两个并行 attempt 同时采集，切换与重连时无串流、无缺失/重复；保存后重开浏览器仍能看。试一次失败重试、一次非 TRON2 任务和一次仅请求回放。用没有预知过的新指标名截图验收，无需改前端。
3. **正式路径验收及切换**：Mac 浏览器跑可拖动分屏、代码折叠/复制、图片全屏、视频拖动、错误显示、阶段耗时；对比同一试次里未更改的请求体（脱敏前在测试中比较）、Qwen 设置及完整执行结果。用当前 4090w/A800 配置跑真实 TRON2 流式评测，再用 Franka 固定回复或现成评测配置走同一记录入库路径。前后两条固定回复回归的 reward/终止条件一致；实时模型成功率不靠单次随机结果判断。失败、取消、页面刷新不改变进程归属或资源释放。
4. **验收通过才删除** `dashboard_ui/`、旧 dashboard 读/展示路径、单会话 `session_manager.py`、独立 `async_trial_runner.py`，以及不再引用的 Web 类型/WS 接口和 logger 转发层。同步清理 CLI 构建/启动、打包和 README；确认没有旧入口或隐式回退。保留整个历史数据目录、共享 Harness、机器人控制和任务配置。只有 `web-ui/` 是产品前端。

首个可交付不是全量大改，而是：**同一个新试次，从真实记录流走到 React 时间线和相机栏，且关闭采集与打开采集的行为对照一致。** 这个通过后再扩展批次交互。

## 本地预览：第一个可运行版本

目前只对显式带 `--web-ui-preview` 的**新** TRON2 尝试记录新协议，旧入口不变。Mac 和 4090w 的工作区必须先同步同一版本，再使用该标记。不要在运行中的批次上切换源码。

```sh
cd ~/Cap-X
(cd web-ui && npm ci && npm run build)
python3 -m capx.web.preview --port 8121
# 另一个终端：在原来的 python3 -m capx.cli.tron2 命令末尾加 --web-ui-preview
# 使用了非默认 --runs-dir 时，预览和 launcher 使用同一个目录。
```

预览以 Mac 接收时间排事件和记录 attempt 总耗时；不是 GPU 计时。相机为已有的一路实时缩略图、每个 attempt 附最终录像。模型请求仍走原传输；新观测仅复制既有事件、记录执行边界和原 logger 的步骤，不回流到模型。原版 Web 入口和生产 Dashboard 作为迁移前版本保留；预览不是第二套正式看板。

本阶段本地检查覆盖：固定模型 SSE 回放驱动真实共享循环（替身环境，不启动真机/仿真服务）、比较请求和执行结果、原样工具日志、游标分页和试次隔离、媒体 HTTP Range、Chrome 浏览器的分屏键盘交互/相机弹窗/工具详情/尝试切换。尚未验收：远端真实双机链路、完整阶段计时和回放时间轴、非 TRON2 正式录制入口、最终删除旧代码。
