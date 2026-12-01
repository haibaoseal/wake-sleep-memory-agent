"""Generate the held-out free-text conflict TEST set (v2, 105 diverse EN/ZH/bilingual items).

Strictly separated from `evals/free_text_conflicts_v1.jsonl` (reclassified as dev set):
- Zero entity overlap with v1.
- Zero template overlap with v1 (uses 7 distinct natural conversational styles:
  Slack threads, incident postmortems, email replies, PR reviews, standup notes,
  WeChat/Feishu chat, and ops runbooks).
- Paraphrased questions with reduced lexical overlap to genuinely test dense vs lexical retrieval.
- Generated AFTER `src/wake_engine/trajectory_logger.py` was frozen at commit `de508bd`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

# 35 English items across 5 distinct conversational styles (zero overlap with v1 entities/templates)
EN_ITEMS: list[tuple[str, str, str, str, str, str, str]] = [
    # (service, attr_display, v1, v2, v3, paraphrased_q, style)
    ("Argo Relay", "primary region", "us-west-1", "eu-west-2", "ap-south-1", "Where is Argo Relay currently hosted?", "slack"),
    ("Bramble Cache", "eviction mode", "FIFO", "Random", "S3-FIFO", "How does Bramble Cache decide which entries to drop now?", "email"),
    ("Cedar Ledger", "disk engine", "SQLite", "LevelDB", "LMDB", "Which underlying storage backend backs Cedar Ledger today?", "postmortem"),
    ("Dune Telemetry", "log sink", "Splunk", "Datadog", "VictoriaLogs", "Where do Dune Telemetry logs get shipped right now?", "pr"),
    ("Ember Identity", "JWT lifetime", "10m", "30m", "2h", "How long do Ember Identity access tokens stay valid now?", "standup"),
    ("Fjord Queue", "message bus", "ActiveMQ", "Pulsar", "Redpanda", "Which broker handles async messages for Fjord Queue currently?", "slack"),
    ("Glacier ETL", "max attempts", "1 retry", "4 retries", "6 retries", "How many times will Glacier ETL re-attempt a failed job now?", "email"),
    ("Harbor Ingress", "cipher policy", "TLS1.1", "TLS1.2-compat", "TLS1.3-only", "Which transport security standard does Harbor Ingress enforce today?", "postmortem"),
    ("Ivory Ranker", "scoring model", "TF-IDF", "ColBERT", "Qwen3-Reranker", "Which model ranks search hits inside Ivory Ranker now?", "pr"),
    ("Juniper Pool", "worker cap", "8 threads", "24 threads", "48 threads", "What is the active parallelism ceiling for Juniper Pool?", "standup"),
    ("Kelp Archive", "snapshot interval", "weekly", "every 6h", "every 30m", "How frequently does Kelp Archive take backups now?", "slack"),
    ("Lark Pager", "escalation target", "SMS", "VictorOps", "Incident.io", "Where do Lark Pager critical alerts route today?", "email"),
    ("Moss Gateway", "burst quota", "50 rps", "250 rps", "900 rps", "What request-per-second ceiling applies to Moss Gateway now?", "postmortem"),
    ("Nectar Edge", "origin store", "GCS-us", "Azure-Blob", "Backblaze-B2", "Which upstream object bucket feeds Nectar Edge currently?", "pr"),
    ("Opal Inference", "serving engine", "Triton", "TensorRT-LLM", "llama.cpp", "Which runtime serves models behind Opal Inference today?", "standup"),
    ("Pebble Pay", "settlement unit", "CAD", "CHF", "JPY", "In what currency does Pebble Pay finalize invoices now?", "slack"),
    ("Quartz Trace", "head sampling", "1%", "10%", "35%", "What fraction of spans does Quartz Trace record currently?", "email"),
    ("Ridge Firewall", "block mode", "audit", "rate-limit", "hard-drop", "How does Ridge Firewall treat suspicious traffic today?", "postmortem"),
    ("Spruce Media", "image output", "BMP", "JPEG-XL", "HEIF", "What picture format does Spruce Media emit by default now?", "pr"),
    ("Thistle Sync", "micro-batch", "60s", "20s", "3s", "What window duration drives Thistle Sync ingestion currently?", "standup"),
    ("Umber Lake", "open table", "Parquet-raw", "Paimon", "Iceberg-v2", "Which lakehouse table specification does Umber Lake use now?", "slack"),
    ("Vale OnCall", "incident captain", "Nora Lin", "David Park", "Mei-Ling Wu", "Who leads escalation responses for Vale OnCall today?", "email"),
    ("Willow Mirror", "replication mode", "batch-dump", "long-poll", "WAL-stream", "How does Willow Mirror propagate database changes now?", "postmortem"),
    ("Xeno Runner", "CI base OS", "alpine-3.18", "debian-11", "debian-12-slim", "Which container image executes Xeno Runner pipelines today?", "pr"),
    ("Yew Failover", "standby zone", "us-east-2", "eu-north-1", "sa-east-1", "Which backup datacenter takes over if Yew Failover trips?", "standup"),
    ("Zinc Audio", "voice encoder", "AAC-LC", "Speex", "Lyra-v2", "Which compression codec powers Zinc Audio streams now?", "slack"),
    ("Acorn Graph", "traversal DSL", "SPARQL", "Datalog", "OpenCypher", "Which query language runs against Acorn Graph today?", "email"),
    ("Birch Docs", "vector engine", "Chroma", "Weaviate", "Vespa", "Which retrieval backend indexes Birch Docs currently?", "postmortem"),
    ("Coral Secrets", "key backend", "EnvFile", "Azure-KV", "OpenBao", "Where does Coral Secrets store encryption keys now?", "pr"),
    ("Delta Embed", "vector width", "256d", "512d", "1536d", "How many dimensions do Delta Embed vectors have today?", "standup"),
    ("Elm CDN", "edge TTL", "120s", "600s", "3600s", "How long does Elm CDN keep cached assets alive now?", "slack"),
    ("Fern Registry", "package host", "Nexus", "Quay", "ECR-Public", "Where are Fern Registry build artifacts published currently?", "email"),
    ("Grove Mailer", "outbound relay", "Mailgun", "SparkPost", "Resend", "Which email delivery provider handles Grove Mailer today?", "postmortem"),
    ("Hazel Wiki", "markup engine", "Showdown", "Markdown-it", "Comrak", "Which renderer converts Hazel Wiki pages now?", "pr"),
    ("Indigo Audit", "digest function", "SHA-224", "SHA-512", "SHA3-256", "Which cryptographic hash seals Indigo Audit entries today?", "standup"),
]

# 35 Chinese items across 5 distinct natural styles (Feishu, incident review, weekly report, chat, runbook)
ZH_ITEMS: list[tuple[str, str, str, str, str, str, str]] = [
    ("青松中继", "机房代号", "华南-广州", "华东-杭州", "东京-A区", "青松中继目前部署在哪个机房？", "feishu"),
    ("沧浪网关", "熔断阈值", "5秒", "15秒", "45秒", "沧浪网关现在的超时熔断设的是多久？", "postmortem"),
    ("凌风检索引擎", "向量库", "Annoy", "PGVector", "LanceDB", "凌风检索引擎眼下底层用的是哪款向量库？", "weekly"),
    ("知秋客服", "轮值组长", "赵强", "孙悦", "许明远", "现在谁在带队负责知秋客服的值班？", "chat"),
    ("玄镜审计", "冷存期限", "14天", "60天", "180天", "玄镜审计的日志归档保留多久？", "runbook"),
    ("飞鸿调度", "异步总线", "Beanstalk", "RocketMQ", "NATS JetStream", "飞鸿调度眼下靠哪个中间件传异步消息？", "feishu"),
    ("落霞日志", "落盘引擎", "SQLite", "StarRocks", "GreptimeDB", "落霞日志现在把数据写进哪个存储后端？", "postmortem"),
    ("惊鸿推理", "服务框架", "FastAPI原生", "LMDeploy", "SGLang", "惊鸿推理目前线上跑的是什么推理后端？", "weekly"),
    ("灵猫风控", "拦截动作", "仅打标", "短信二次验证", "直接拒单", "灵猫风控遇到高危请求现在怎么处理？", "chat"),
    ("青云构建", "编译镜像", "Node 18", "Node 20", "Node 22-alpine", "青云构建流水线目前基于哪个容器镜像？", "runbook"),
    ("寒江缓存", "驱逐算法", "LFU", "ARC", "W-TinyLFU", "寒江缓存现在满了之后按什么策略淘汰旧键？", "feishu"),
    ("蓬莱数仓", "开放表格式", "ORC", "Delta Lake", "Apache Paimon", "蓬莱数仓当前采用哪种表格式？", "postmortem"),
    ("清霜鉴权", "会话时长", "15分钟", "1小时", "8小时", "清霜鉴权签发的会话多久过期？", "weekly"),
    ("流云前端", "打包器", "Parcel", "esbuild", "Rspack", "流云前端项目现在用什么工具打包？", "chat"),
    ("听涛监控", "值班群通道", "企业微信", "Slack", "PagerDuty中文桥", "听涛监控的高优告警现在推到哪里？", "runbook"),
    ("明月计费", "对账货币", "港币", "日元", "新加坡元", "明月计费系统目前按哪种币种结算？", "feishu"),
    ("疾风压测", "流量上限", "300 QPS", "1200 QPS", "5000 QPS", "疾风压测平台当前允许打到多少并发？", "postmortem"),
    ("翠微语音", "音频编码", "PCM", "AMR-WB", "Opus-24k", "翠微语音通话目前使用哪种压缩编码？", "weekly"),
    ("照影评测", "回归题量", "100题", "300题", "600题", "照影评测每次回归跑多少道题？", "chat"),
    ("行云同步", "复制机制", "全量导出", "触发器表", "Debezium CDC", "行云同步现在通过什么方式捕捉增量变更？", "runbook"),
    ("松风文档", "主站地域", "成都", "深圳", "法兰克福", "松风文档当前主集群落在哪里？", "feishu"),
    ("铁壁密钥", "托管方案", "K8s Secret", "AWS Secrets", "HashiCorp Vault", "铁壁密钥现在把主密钥托管在哪个服务里？", "postmortem"),
    ("丹青图表", "渲染输出", "Canvas", "PDF", "WebGL-SVG", "丹青图表默认导出什么格式？", "weekly"),
    ("青山数据库", "热备工具", "pg_dump", "WAL-G", "pgBackRest", "青山数据库目前靠哪个工具做持续备份？", "chat"),
    ("揽星模型", "训练精度", "FP16", "INT8-QAT", "BF16-Mixed", "揽星模型离线微调现在用的是什么数值精度？", "runbook"),
    ("踏雪队列", "最大重试", "2次", "4次", "7次", "踏雪队列任务失败后最多重试几回？", "feishu"),
    ("晚晴代理", "传输协议", "HTTP/1.0", "HTTP/2-h2c", "QUIC-HTTP/3", "晚晴代理对外目前启用的是哪代协议？", "postmortem"),
    ("星图知识库", "检索语言", "Gremlin", "GraphQL", "ISO-GQL", "星图知识库当前用什么查询语言查图谱？", "weekly"),
    ("晨曦微调", "锚定配比", "1:0", "1:2", "1:4", "晨曦微调现在的锚定回放比例设成多少？", "chat"),
    ("玄鸟网关", "限流配额", "80次/分", "400次/分", "2500次/分", "玄鸟网关每分钟最多放行多少请求？", "runbook"),
    ("瑶光索引", "切分粒度", "128 token", "384 token", "768 token", "瑶光索引现在每块切多大？", "feishu"),
    ("紫微集群", "主控节点", "ctrl-a", "ctrl-b", "ctrl-d", "紫微集群目前哪台机器是主节点？", "postmortem"),
    ("玉露服务", "探活端点", "/alive", "/status", "/v1/readyz", "玉露服务的就绪探针现在访问哪个路径？", "weekly"),
    ("青岚沙箱", "输出上限", "32KB", "128KB", "1MB", "青岚沙箱单次命令最多允许回传多少字节？", "chat"),
    ("景明仓库", "主干分支", "trunk", "release", "production", "景明仓库目前以哪个分支作为默认主干？", "runbook"),
]

# 35 Bilingual code-switched items across 5 distinct natural styles
MIX_ITEMS: list[tuple[str, str, str, str, str, str]] = [
    ("Ingress Proxy", "默认区域", "us-east-1", "ap-northeast-2", "Ingress Proxy 目前的主区域落在哪？", "slack_mix"),
    ("Checkout API", "QPS 阈值", "150 rps", "850 rps", "Checkout API 现在限流配额是多少？", "email_mix"),
    ("Ledger Worker", "退避策略", "fixed-1s", "decorrelated-jitter", "Ledger Worker 失败重试现在用什么退避算法？", "postmortem_mix"),
    ("Vector Engine", "嵌入维度", "256", "1024", "Vector Engine 当前向量长度是多少维？", "pr_mix"),
    ("Trainer Daemon", "LoRA rank", "r=4", "r=32", "Trainer Daemon 现在的 LoRA 秩设成多少？", "chat_mix"),
    ("Shadow Gate", "最大退化容忍", "3.0%", "1.0%", "Shadow Gate 允许的最大通用退化红线是多少？", "slack_mix"),
    ("Chain Auditor", "摘要算法", "SHA-1", "BLAKE3", "Chain Auditor 审计链现在用什么哈希函数？", "email_mix"),
    ("Tool Gateway", "通信模式", "SSE-legacy", "Streamable-HTTP", "Tool Gateway 眼下走哪种 MCP 传输协议？", "postmortem_mix"),
    ("Fallback Router", "兜底置信度", "0.35", "0.72", "Fallback Router 低于多少置信度会触发兜底？", "pr_mix"),
    ("Offline Lake", "分析引擎", "Presto", "ClickHouse-Local", "Offline Lake 离线查询现在跑在哪个引擎上？", "chat_mix"),
    ("Dense Retriever", "主力编码模型", "e5-small", "bge-m3", "Dense Retriever 目前线上挂的是哪个 embedding 模型？", "slack_mix"),
    ("Pager Bot", "当前值班工程师", "Kevin", "Hannah", "Pager Bot 现在把告警派给谁？", "email_mix"),
    ("Deploy Train", "发版日", "Thursday", "Wednesday", "Deploy Train 每周固定哪天发版？", "postmortem_mix"),
    ("ANN Index", "相似度度量", "DotProduct", "Cosine", "ANN Index 检索距离现在算哪种度量？", "pr_mix"),
    ("Exec Sandbox", "挂载权限", "read-write", "read-only", "Exec Sandbox 文件挂载目前是什么权限？", "chat_mix"),
    ("Context Builder", "窗口预算", "2048", "16384", "Context Builder 现在最多拼多少 token？", "slack_mix"),
    ("Prom Scraper", "采集周期", "30s", "10s", "Prom Scraper 多久抓一次指标？", "email_mix"),
    ("Token Store", "过期 TTL", "30m", "12h", "Token Store 里的会话多久失效？", "postmortem_mix"),
    ("Adapter Hub", "默认训练精度", "fp32", "bf16", "Adapter Hub 离线训练现在默认什么精度？", "pr_mix"),
    ("Audit Exporter", "导出格式", "CSV", "NDJSON", "Audit Exporter 审计日志现在导出什么格式？", "chat_mix"),
    ("Retry Queue", "最大并发", "4", "20", "Retry Queue 同时最多跑几个任务？", "slack_mix"),
    ("Cache Layer", "压缩方式", "gzip", "zstd", "Cache Layer 缓存值现在用什么压缩？", "email_mix"),
    ("Auth Proxy", "签名算法", "HS256", "EdDSA", "Auth Proxy 令牌现在采用哪种签名？", "postmortem_mix"),
    ("Schema Migrator", "迁移工具", "raw-sql", "Alembic", "Schema Migrator 表结构演进现在交给谁管？", "pr_mix"),
    ("Eval Runner", "抽样种子", "seed=7", "seed=2026", "Eval Runner 固定评测用的是哪个随机种子？", "chat_mix"),
    ("Log Forwarder", "缓冲大小", "64MB", "256MB", "Log Forwarder 本地缓冲区现在开多大？", "slack_mix"),
    ("Model Loader", "量化方案", "int8", "nf4-double-quant", "Model Loader 省显存模式用的是哪种量化？", "email_mix"),
    ("Rate Limiter", "窗口类型", "fixed-window", "sliding-log", "Rate Limiter 限流算法现在是哪种？", "postmortem_mix"),
    ("Health Monitor", "探测超时", "10s", "2s", "Health Monitor 探活等待多久算失败？", "pr_mix"),
    ("Job Scheduler", "锁机制", "file-lock", "sqlite-lease", "Job Scheduler 单实例互斥现在靠什么锁？", "chat_mix"),
    ("Search Reranker", "Top-K 截断", "top-10", "top-3", "Search Reranker 最终送进上下文保留几条？", "slack_mix"),
    ("Backup Agent", "存储桶", "s3-archive-old", "r2-cold-vault", "Backup Agent 备份文件现在传去哪个桶？", "email_mix"),
    ("Metric Sink", "保留天数", "7d", "90d", "Metric Sink 监控数据保留几天？", "postmortem_mix"),
    ("Policy Engine", "默认决策", "allow-all", "deny-by-default", "Policy Engine 遇到未命中规则默认怎么判？", "pr_mix"),
    ("Trace Viewer", "采样后端", "Zipkin", "Tempo", "Trace Viewer 链路数据现在查哪个后端？", "chat_mix"),
]


def _render_en_turns(svc: str, attr: str, v1: str, v2: str, v3: str, style: str) -> list[str]:
    if style == "slack":
        return [
            f"[#infra-ops] Morning folks, we launched {svc} on {v1} for its {attr}.",
            f"[#infra-ops] Heads up: had to migrate it over to {v2} during Tuesday's maintenance.",
            f"[#infra-ops] Final call on {svc} — scratch {v2}, prod is running {v3} as of this morning.",
        ]
    if style == "email":
        return [
            f"Re: {svc} kickoff — initial spec lists {v1} as the {attr}.",
            f"Following up on my last email: ops bumped the same service's {attr} to {v2} after load testing.",
            f"Please ignore the earlier {v2} number. Leadership signed off on {v3} for {svc} ({attr}) effective immediately.",
        ]
    if style == "postmortem":
        return [
            f"Incident timeline: before the outage, {svc} ran with {attr} set to {v1}.",
            f"Mitigation step 1: on-call temporarily flipped it to {v2} to stop the bleeding.",
            f"Permanent fix: we rolled off {v2} completely; {svc} now runs {v3} in production.",
        ]
    if style == "pr":
        return [
            f"PR #104: bootstrap {svc} config ({attr}: {v1}).",
            f"PR #189: tweak that service's {attr} -> {v2} for staging parity.",
            f"PR #241: deprecate {v2} on {svc} and lock {attr} at {v3}.",
        ]
    return [
        f"Standup (Mon): {svc} started out using {v1} ({attr}).",
        f"Standup (Wed): we tried {v2} on it mid-week, didn't hold up under spike.",
        f"Standup (Fri): settled on {v3} for {svc}'s {attr} — closing the ticket.",
    ]


def _render_zh_turns(svc: str, attr: str, v1: str, v2: str, v3: str, style: str) -> list[str]:
    if style == "feishu":
        return [
            f"【飞书群】刚上线 {svc}，{attr}先按 {v1} 配的。",
            f"【飞书群】压测完发现扛不住，刚才把那个服务的{attr}临时调成了 {v2}。",
            f"【飞书群】别看上面那条 {v2} 了，{svc} 最终敲定用 {v3}，线上已经切过去了。",
        ]
    if style == "postmortem":
        return [
            f"故障复盘：事故前 {svc} 一直沿用 {v1} 作为{attr}。",
            f"应急止血期间，值班同学先把它临时切到了 {v2}。",
            f"长期整改已完成：{v2} 已下线，{svc} 现网稳定运行在 {v3}。",
        ]
    if style == "weekly":
        return [
            f"周报第1周：完成 {svc} 初始化，{attr}基线为 {v1}。",
            f"周报第2周：针对同一模块做了灰度，把{attr}试探性改成 {v2}。",
            f"周报第3周：放弃 {v2} 方案，{svc} 全量落地 {v3}。",
        ]
    if style == "chat":
        return [
            f"老张：之前 {svc} 那边{attr}是不是填的 {v1}？",
            f"小李：早不是了，上周他们把它挪去 {v2} 了。",
            f"老张：刚运维同步，{v2} 也作废了，{svc} 现在正式用的是 {v3}。",
        ]
    return [
        f"Runbook v1：{svc} 初始上线规格（{attr}：{v1}）。",
        f"Runbook v2：过渡期变更，该模块{attr}暂用 {v2}。",
        f"Runbook v3：废止 {v2}，{svc} 生产环境统一生效为 {v3}。",
    ]


def _render_mix_turns(svc: str, attr: str, v1: str, v2: str, style: str) -> list[str]:
    if style == "slack_mix":
        return [
            f"Slack sync: {svc} 早期{attr}配的是 {v1}。",
            f"Update: drop {v1}，{svc} 线上现在全部切到 {v2} 了。",
        ]
    if style == "email_mix":
        return [
            f"Re: {svc} spec — 之前文档里{attr}写着 {v1}。",
            f"FYI: {v1} 已废弃，生产环境 {svc} 目前生效值是 {v2}。",
        ]
    if style == "postmortem_mix":
        return [
            f"Postmortem: {svc} 老版本跑的是 {v1}（{attr}）。",
            f"Action item closed: {svc} 不再保留 {v1}，已迁移至 {v2}。",
        ]
    if style == "pr_mix":
        return [
            f"PR review: {svc} 原本{attr}默认 {v1}。",
            f"Merged fix: 删掉 {v1}，{svc} 现已锁定为 {v2}。",
        ]
    return [
        f"群里同步下：{svc} 起初{attr}用的是 {v1}。",
        f"最新结论：别用 {v1} 了，{svc} 现在统一走 {v2}。",
    ]


def build_v2_test_set(out_path: Path = Path("evals/free_text_conflicts_v2_test.jsonl")) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for idx, (svc, attr, v1, v2, v3, q, style) in enumerate(EN_ITEMS):
        rows.append(
            {
                "id": f"ft_v2_en_{idx:03d}",
                "split": "test",
                "language": "en",
                "style": style,
                "phenomena": ["coreference", "negation", "multi_update", "paraphrase_query"],
                "entity_key": f"{svc.lower()} {attr.lower()}",
                "turns": _render_en_turns(svc, attr, v1, v2, v3, style),
                "question": q,
                "answer": v3,
                "stale_answers": [v1, v2],
            }
        )
    for idx, (svc, attr, v1, v2, v3, q, style) in enumerate(ZH_ITEMS):
        rows.append(
            {
                "id": f"ft_v2_zh_{idx:03d}",
                "split": "test",
                "language": "zh",
                "style": style,
                "phenomena": ["coreference", "negation", "multi_update", "paraphrase_query"],
                "entity_key": f"{svc} {attr}",
                "turns": _render_zh_turns(svc, attr, v1, v2, v3, style),
                "question": q,
                "answer": v3,
                "stale_answers": [v1, v2],
            }
        )
    for idx, (svc, attr, v1, v2, q, style) in enumerate(MIX_ITEMS):
        rows.append(
            {
                "id": f"ft_v2_mix_{idx:03d}",
                "split": "test",
                "language": "bilingual",
                "style": style,
                "phenomena": ["code_switching", "negation", "paraphrase_query"],
                "entity_key": f"{svc.lower()} {attr}",
                "turns": _render_mix_turns(svc, attr, v1, v2, style),
                "question": q,
                "answer": v2,
                "stale_answers": [v1],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    regex_sha = hashlib.sha256(Path("src/wake_engine/trajectory_logger.py").read_bytes()).hexdigest()
    meta = {
        "dataset": str(out_path),
        "split": "held_out_test",
        "num_items": len(rows),
        "sha256": sha,
        "frozen_trajectory_logger_sha256": regex_sha,
        "dev_set_reference": "evals/free_text_conflicts_v1.jsonl",
        "styles": sorted({str(r["style"]) for r in rows}),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} items -> {out_path} (sha256={sha[:16]}...)")
    return meta


if __name__ == "__main__":
    build_v2_test_set()
