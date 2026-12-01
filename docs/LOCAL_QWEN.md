# F 盘真实模型部署与验收

## 运行入口

打开 [本机控制台](http://127.0.0.1:8501) 或 [API 文档](http://127.0.0.1:8765/docs)。查询“北辰中继站的呼号是什么？”可以检查答案、检索条数和在线 LoRA 版本。控制台和 API 共享同一份记忆。

服务停止后，从项目根目录打开两个 PowerShell 窗口，分别运行 `.\scripts\start-local-qwen.ps1` 和 `.\scripts\start-local-console.ps1`。两者均监听本机回环地址。此部署手动启动，不注册系统自启任务。

## 部署清单

- 模型目录为 `F:\WakeSleep\models\Qwen2.5-0.5B-Instruct`。预训练权重文件共 988,097,824 字节，下载时按发布方的 SHA-256 校验。固定模型版本为 `7ae557604adf67be50417f59c2c2f167def9a775`。[官方模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- 服务使用 `F:\WakeSleep\runtime` 的 Python 3.11 环境，复用本机 `D:\Users\27535\anaconda3` 的 CUDA PyTorch 2.8.0+cu129。Transformers 4.49.0、PEFT 0.14.0。启动脚本使用本地权重和离线模型加载。控制台使用项目原有的 `.venv`。
- 设备为 RTX 4080 Laptop GPU，显存 12,282 MiB。第一次服务训练与评估期间，按约一秒间隔采样的整卡显存最高为 5,276 MiB，包含桌面及其他进程。该值是一次实测，不能作为所有输入长度的上界。
- SQLite 和本地 Qdrant 位于 `F:\WakeSleep\state`，候选与已发布权重位于 `F:\WakeSleep\adapters`。数据库记录发布版本、基础模型和权重路径，恢复时三者须配套保留。配置见 [本机配置](../configs/local-qwen.yaml)。

## 在线服务实测

第一次写入英文呼号 Amber，再纠正为 Cobalt。真实查询分别返回两个值。第一轮用 3 条情景样本和 9 条回放样本训练了 48 步，耗时约 22 秒（含评估）。无上下文答题增益为零，门控拒绝该版本，旧服务继续用检索答对。

第二轮包含三条当前事实，使用 9 条情景样本、27 条回放样本和同一套门限。训练样本中包含任务模板下的改写问法。训练及评估共约 34 秒，候选适配器文件大小为 4,350,392 字节。目标事实无上下文命中从 0/3 变成 3/3，20 道内置通用题从 5/20 变成 6/20。门控发布 `lora_cycle_2_r3`。这两轮的事实集和训练问法有变化，不能从两轮之差推断单项改动的收益。

发布后重启服务，三条原问和三条改写问法都答出预期值。答案为 Cobalt、白鹭、周三，六次查询的检索条数均为 0。另在隔离实例挂载同一适配器，先得到 Cobalt，写入新纠正后，检索一条记忆，回答变为 Vermilion。该测试没有更改在线演示事实。

原始记录位于 `F:\WakeSleep` 下的 `acceptance.json`、`second-cycle.json`、`published-restart.json`、`override-check.json`。

## 真实评测的边界

- 五轮实验使用项目自带的连续事实场景，所有方法均使用本机 Qwen。三个训练组每轮训练 1 个 epoch，与在线服务的 8 个 epoch 配置不同。第五轮有门控的两组均答对 9/10，两组候选分别为 0/5 通过，因此该结果来自在线情景记忆。无回放且跳过门控的参数记忆对照为 0/10，Long-Context 为 5/10，Pure RAG 为 2/10。配置与逐轮数据位于 `F:\WakeSleep\bench\five-cycle.yaml` 和 `five-cycle\wake_sleep_5cycle_metrics.json`。
- 官方数据固定为 `ai-hyz/MemoryAgentBench` 的 `7ea066982b140a19337e17e60d45d4076e042faf`。每个子集选取一个完整上下文的前八题，保留官方问题 ID、原始回答和官方打分。各方法共享预训练权重，Wake 方法在这次抽测中只用检索。Conflict Resolution 的单跳 6k 样本上，Wake 为 7/8，Long-Context 为 3/8，Pure RAG 为 2/8。
- Banking77 的完整上下文按本地模型分词为 113,041 token，超过 32,768 的模型窗口，未运行 Long-Context。修复官方语句和标签的配对后重跑同一组八题，Wake 和 Pure RAG 的官方严格精确匹配均为 0/8。部分输出形如 `label: 18`，标准答案为 `18`，严格评分会判错。原始输出保留在 `Test_Time_Learning.json`，修复前的结果单独保存。这些数字属于小样本抽测。[上游指标说明](https://github.com/HUST-AI-HYZ/MemoryAgentBench)
- 上述实验中的共享 prompt token 计数沿用项目适配器，不能等同于 Qwen 聊天模板实际输入长度。

官方数据和 JSON 报告都在 `F:\WakeSleep\bench`。复验时在项目根目录使用 F 盘运行环境，并沿用启动脚本的 PATH 与离线设置。以下命令只读取已下载的数据和基础模型，评测使用独立的内存库。

```powershell
$env:PATH = 'D:\Users\27535\anaconda3\Library\bin;D:\Users\27535\anaconda3;' + $env:PATH
$env:HF_HUB_OFFLINE = '1'
$py = 'F:\WakeSleep\runtime\Scripts\python.exe'
& $py -m scripts.eval_local_mab --parquet F:/WakeSleep/bench/Conflict_Resolution-00000-of-00001.parquet --queries 8 --output F:/WakeSleep/bench/conflict-repeat.json
& $py -m scripts.eval_local_mab --parquet F:/WakeSleep/bench/Test_Time_Learning-00000-of-00001.parquet --sub-dataset icl_banking77_5900shot_balance --queries 8 --output F:/WakeSleep/bench/ttl-repeat.json
```
