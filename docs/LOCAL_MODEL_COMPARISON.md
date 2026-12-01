# F 盘本机模型对照

Qwen2.5-0.5B 是这台机器上更合适的日常配置。它和 1.5B 都能在发布 LoRA 并重启后无检索答对六条测试问法，训练与评估阶段的整卡采样峰值约低 4.9 GiB。1.5B 在本次官方冲突解决抽样中多答对一题，评估候选版本时有部分权重卸载到 CPU。

## 本机结果

| 模型 | 基础权重 | 热查询首 token 中位数 | 训练及评估 | 整卡显存峰值 | 重启后答对 | 重启后无检索答对 |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-360M-Instruct | 724 MB | 28.6 ms | 36.9 s | 5,761 MiB | 5/6 | 0/6 |
| Qwen2.5-0.5B-Instruct | 988 MB | 21.6 ms | 32.8 s | 6,670 MiB | 6/6 | 6/6 |
| Qwen2.5-1.5B-Instruct | 3.09 GB | 26.5 ms | 30.3 s | 11,670 MiB | 6/6 | 6/6 |

- 两个 Qwen 的目标事实无上下文命中均从 0/3 到 3/3，经门控发布。内置通用题上，0.5B 从 5/20 到 7/20，1.5B 为 10/20 到 10/20。
- SmolLM2 的目标事实无上下文命中为 0/3，内置通用题从 6/20 降到 4/20，门控拒绝发布。重启后继续用基础模型和检索。它在六条测例里把一条英文呼号的问题答成了另一条中文事实。
- 热查询的 HTTP 耗时中位数依次为 221.2、72.5 和 101.4 ms。整卡峰值包含原 0.5B 服务、桌面及其他后台负载。1.5B 训练峰值时剩余约 612 MiB 按卡总量计算。

## 官方样本

| 模型 | Conflict Resolution · Wake-Sleep | Pure RAG | Long-Context | Banking77 · Wake-Sleep 严格匹配 |
|---|---:|---:|---:|---:|
| SmolLM2-360M-Instruct | 4/8 | 6/8 | — | 0/8 |
| Qwen2.5-0.5B-Instruct | 7/8 | 2/8 | 3/8 | 0/8 |
| Qwen2.5-1.5B-Instruct | 8/8 | 3/8 | 3/8 | 0/8 |

同一官方数据文件和题目 ID 已逐项核验。SmolLM2 的 Conflict Resolution 上下文为 7,504 token，预留生成空间后超过其 8,192 token 的窗口。Banking77 的完整上下文超出三个模型的窗口，均跳过 Long-Context。三个模型的 Banking77 输出都带有 `label:` 前缀，严格匹配均为 0/8。样本规模为每个任务八题。

### 扩大样本复核（官方 Conflict Resolution 单跳 6k · 前 50 题）

在固定版官方 Parquet（`sha256: 24d5c3f09ce0ce15...`，上下文 6,888 Qwen token）上将评测扩大至前 50 题（报告留存于 `F:\WakeSleep\bench\conflict-qwen05b-50q.json` 与 `conflict-qwen15b-50q.json`）：

| 模型 | 方法 | Substring EM（50 题） | 平均 Prompt Token | 平均实测 TTFT |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | Long-Context Baseline | 20.0%（10/50） | 6,155.1 | 204.4 ms |
| Qwen2.5-0.5B-Instruct | Pure RAG Baseline | 38.0%（19/50） | 204.5 | 23.1 ms |
| **Qwen2.5-0.5B-Instruct** | **Wake-Sleep Memory Agent** | **82.0%（41/50）** | **218.5** | **22.5 ms** |
| Qwen2.5-1.5B-Instruct | Long-Context Baseline | 34.0%（17/50） | 6,155.1 | 584.6 ms |
| Qwen2.5-1.5B-Instruct | Pure RAG Baseline | 46.0%（23/50） | 204.5 | 27.2 ms |
| **Qwen2.5-1.5B-Instruct** | **Wake-Sleep Memory Agent** | **82.0%（41/50）** | **218.5** | **29.2 ms** |

两款 Qwen 真机模型上，Wake-Sleep 的冲突覆盖状态机均达到 **82.0%**（较 Long-Context 提升 **+48.0 ~ +62.0 pp**，较 Pure RAG 提升 **+36.0 ~ +44.0 pp**），同时将平均 Prompt Token 压缩 **96.5%**（6,155.1 → 218.5）、首 token 延迟降低 **89.0% ~ 95.0%**（Qwen2.5-1.5B 上由 584.6 ms 降至 29.2 ms）。

## 测试方法

在 RTX 4080 Laptop GPU（12,282 MiB）上使用本机 CUDA 运行环境，依次测试三个 BF16 模型。原有 0.5B 服务在后台运行。每个测试实例使用独立的 SQLite、Qdrant 和 LoRA 目录。

1. 通过 HTTP 写入英文和中文事实并提交纠正。记录六条预先固定的原问和改写问法。首 token 时间和 HTTP 耗时取训练前六条查询的中位数，两条先行查询用于预热。
2. 对同样三条当前事实训练 LoRA。每个模型完成 144 个优化步，使用 9 条情景训练样本、27 条回放样本和相同的新知识与通用能力门限。记录训练、评估和发布合计耗时。
3. 重启测试服务，核对版本、训练记录，以及六条查询的答案和检索条数。答案按包含预设值判定，星期三接受中文同义写法和 Wednesday。
4. 从固定版 MemoryAgentBench 的两个子集中，各取一个完整上下文的前八题。使用各模型的基础权重和官方打分。Wake-Sleep 在此步骤使用检索。上下文加上预留的 1,024 token 超出模型上下文窗口时，跳过 Long-Context。

## 原始记录与复验

- 模型文件及其上游校验清单位于 `F:\WakeSleep\models`。固定版本为 SmolLM2-360M `a10cc1512eabd3dde888204e902eca88bddb4951`、Qwen2.5-0.5B `7ae557604adf67be50417f59c2c2f167def9a775`、Qwen2.5-1.5B `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。[SmolLM2 模型卡](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) · [Qwen2.5-0.5B 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Qwen2.5-1.5B 模型卡](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- 报告和独立测试库位于 `F:\WakeSleep\bench\model-comparison-2026-12-01`。每个模型的两个数据集 JSON 包含原答复、题目 ID、官方分数和 Parquet 的 SHA-256。生命周期 JSON 包含每条 HTTP 回答、门控理由、重启状态和整卡显存采样。显存峰值取采样的最高读数，包含后台负载。

从项目根目录执行，使用新输出目录。脚本会启动本机测试服务，完成两次启动后关闭该测试服务。

```powershell
$env:PATH = 'D:\Users\27535\anaconda3\Library\bin;D:\Users\27535\anaconda3;' + $env:PATH
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
& 'F:\WakeSleep\runtime\Scripts\python.exe' -B -m scripts.test_local_model --model F:/WakeSleep/models/Qwen2.5-1.5B-Instruct --output F:/WakeSleep/bench/qwen15-repeat --port 8766
```
