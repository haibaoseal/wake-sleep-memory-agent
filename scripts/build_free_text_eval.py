"""Build A4 bilingual free-text conflicting dialogue evaluation set (>=100 items).

Includes English + Chinese conversational updates with coreference ("it", "that service",
"该服务", "它") and negation ("no longer", "不再使用", "switched away from") to evaluate
real-world generalization beyond MemoryAgentBench's fixed `N. X is Y.` template.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def build_free_text_conflicts(
    out_jsonl: Path = Path("evals/free_text_conflicts_v1.jsonl"),
    out_meta: Path = Path("evals/free_text_conflicts_v1.meta.json"),
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []

    # 35 English coreference + negation scenarios
    en_entities = [
        ("Orion Gateway", "deployment region", "us-east-1", "eu-central-1", "ap-southeast-1"),
        ("Helios Cache", "eviction policy", "LRU", "LFU", "TinyLFU"),
        ("VaultDB", "storage engine", "RocksDB", "PebbleDB", "WiredTiger"),
        ("Pulse Mesh", "logging backend", "Elasticsearch", "ClickHouse", "Loki"),
        ("Aegis Auth", "token TTL", "15 minutes", "45 minutes", "60 minutes"),
        ("Nova Scheduler", "queue broker", "RabbitMQ", "Kafka", "NATS"),
        ("Vertex Pipeline", "retry limit", "2 retries", "5 retries", "8 retries"),
        ("Kestrel Proxy", "TLS version", "TLS 1.2", "TLS 1.3", "TLS 1.3-strict"),
        ("Atlas Search", "ranking model", "BM25", "SPLADE", "BGE-Reranker"),
        ("Zephyr Worker", "concurrency cap", "16 workers", "32 workers", "64 workers"),
        ("Chronos DB", "backup cadence", "daily", "hourly", "every 15 minutes"),
        ("Beacon Monitor", "alert channel", "PagerDuty", "Opsgenie", "Slack-OnCall"),
        ("Cobalt API", "rate limit", "100 rpm", "500 rpm", "1200 rpm"),
        ("Solis CDN", "origin bucket", "s3-west-1", "s3-eu-2", "r2-global"),
        ("Draco ML", "serving runtime", "TorchServe", "vLLM", "SGLang"),
        ("Nimbus Billing", "invoice currency", "USD", "EUR", "GBP"),
        ("Quasar Trace", "sampling rate", "5%", "20%", "50%"),
        ("Vanguard WAF", "default action", "log-only", "challenge", "block"),
        ("Mirage Studio", "export format", "PNG", "WebP", "AVIF"),
        ("Titan ETL", "batch window", "30 min", "10 min", "5 min"),
        ("Aurora Lake", "table format", "Hive", "Iceberg", "Delta"),
        ("Sentinel Bot", "escalation lead", "Elena Vance", "Kenji Sato", "Sofia Alvarez"),
        ("Meridian Sync", "sync mode", "polling", "webhook", "CDC stream"),
        ("Pinnacle CI", "runner image", "ubuntu-20.04", "ubuntu-22.04", "ubuntu-24.04"),
        ("Stratos DNS", "failover zone", "us-west-2", "eu-west-1", "ap-northeast-1"),
        ("Echo Voice", "audio codec", "MP3", "Opus", "FLAC"),
        ("Prism Graph", "query engine", "Cypher", "Gremlin", "GQL"),
        ("Lumen Docs", "search index", "Meilisearch", "Qdrant", "Milvus"),
        ("Polaris Vault", "KMS provider", "AWS KMS", "GCP KMS", "HashiCorp Vault"),
        ("Vector Core", "embedding dim", "384", "768", "1024"),
        ("Boreal Edge", "cache TTL", "60s", "300s", "900s"),
        ("Cinder Build", "artifact store", "Artifactory", "Harbor", "GHCR"),
        ("Tundra Mail", "SMTP relay", "SendGrid", "Postmark", "SES"),
        ("Fable CMS", "markdown parser", "Marked", "Remark", "Pulldown"),
        ("Onyx Ledger", "hash algorithm", "SHA-1", "SHA-256", "BLAKE3"),
    ]

    for idx, (svc, attr, v1, v2, v3) in enumerate(en_entities):
        # Turn 1: initial statement; Turn 2: coreference update; Turn 3: negation + final value
        turns = [
            f"Team note: we set up {svc} with {attr} = {v1}.",
            f"Quick update on it: that service moved its {attr} to {v2} last sprint.",
            f"Correction — {svc} is no longer using {v2} for {attr}; we switched it to {v3} today.",
        ]
        items.append(
            {
                "id": f"ft_en_{idx:03d}",
                "language": "en",
                "phenomena": ["coreference", "negation", "multi_update"],
                "entity_key": f"{svc.lower()} {attr.lower()}",
                "turns": turns,
                "question": f"What is the current {attr} of {svc}?",
                "answer": v3,
                "stale_answers": [v1, v2],
            }
        )

    # 35 Chinese coreference + negation scenarios
    zh_entities = [
        ("北辰中继站", "呼号", "琥珀", "钴蓝", "朱砂"),
        ("天穹网关", "超时阈值", "30秒", "60秒", "120秒"),
        ("星河检索", "向量引擎", "FAISS", "Milvus", "Qdrant"),
        ("灵犀客服", "值班负责人", "陈敏", "周远", "林岚"),
        ("玄武审计", "归档周期", "7天", "30天", "90天"),
        ("青鸾调度", "消息队列", "Redis", "RabbitMQ", "Kafka"),
        ("沧溟日志", "存储后端", "MySQL", "ClickHouse", "Doris"),
        ("赤霄推理", "推理框架", "Transformers", "TGI", "vLLM"),
        ("白泽风控", "默认策略", "放行", "人工复核", "直接拦截"),
        ("扶摇构建", "基础镜像", "Python 3.10", "Python 3.11", "Python 3.12"),
        ("墨影缓存", "淘汰策略", "FIFO", "LRU", "TinyLFU"),
        ("昆仑数据湖", "表格式", "Parquet", "Hudi", "Iceberg"),
        ("太初认证", "令牌有效期", "10分钟", "30分钟", "2小时"),
        ("流光前端", "构建工具", "Webpack", "Rollup", "Vite"),
        ("惊蛰监控", "告警通道", "邮件", "钉钉", "飞书值班群"),
        ("霜华计费", "结算币种", "美元", "欧元", "人民币"),
        ("破军压测", "并发上限", "200 QPS", "800 QPS", "2000 QPS"),
        ("听雪语音", "编码格式", "WAV", "AAC", "Opus"),
        ("明镜评测", "抽样规模", "50题", "200题", "500题"),
        ("长风同步", "同步模式", "定时轮询", "Webhook", "Binlog CDC"),
        ("云帆文档", "部署区域", "华北-北京", "华东-上海", "新加坡"),
        ("磐石密钥", "托管服务", "本地文件", "KMS", "Vault"),
        ("凌霄图表", "导出格式", "JPEG", "PNG", "SVG"),
        ("寒山数据库", "备份引擎", "mysqldump", "XtraBackup", "Barman"),
        ("织梦模型", "微调精度", "FP32", "FP16", "BF16"),
        ("逐日队列", "重试次数", "1次", "3次", "5次"),
        ("栖霞代理", "协议版本", "HTTP/1.1", "HTTP/2", "HTTP/3"),
        ("望舒图谱", "查询语言", "SQL", "Gremlin", "Cypher"),
        ("扶光训练", "回放比例", "0:1", "1:1", "1:3"),
        ("青冥网关", "限流阈值", "50次/分", "200次/分", "1000次/分"),
        ("玉衡索引", "分块大小", "256", "512", "1024"),
        ("天枢集群", "主节点", "node-01", "node-02", "node-04"),
        ("璇玑服务", "健康检查路径", "/ping", "/health", "/readyz"),
        ("摇光沙箱", "最大输出", "64KB", "256KB", "512KB"),
        ("开阳仓库", "默认分支", "master", "develop", "main"),
    ]

    for idx, (svc, attr, v1, v2, v3) in enumerate(zh_entities):
        turns = [
            f"会议纪要：{svc}的{attr}最初定为{v1}。",
            f"补充一下，刚才提到的该服务把{attr}临时改成了{v2}。",
            f"最新更正：{svc}不再使用{v2}作为{attr}，它现在已正式切换为{v3}。",
        ]
        items.append(
            {
                "id": f"ft_zh_{idx:03d}",
                "language": "zh",
                "phenomena": ["coreference", "negation", "multi_update"],
                "entity_key": f"{svc} {attr}",
                "turns": turns,
                "question": f"{svc}当前的{attr}是什么？",
                "answer": v3,
                "stale_answers": [v1, v2],
            }
        )

    # 35 Bilingual code-switched + negation scenarios
    mix_entities = [
        ("Gateway Alpha", "主区域", "us-west-1", "eu-north-1"),
        ("Order Service", "限流配置", "100 req/s", "600 req/s"),
        ("Billing Worker", "重试策略", "linear", "exponential-backoff"),
        ("Memory Store", "向量维度", "128", "384"),
        ("Sleep Worker", "LoRA rank", "r=4", "r=16"),
        ("Eval Gate", "退化上限", "5.0%", "1.5%"),
        ("Audit Logger", "哈希算法", "MD5", "SHA-256"),
        ("MCP Bridge", "传输协议", "stdio-only", "Streamable-HTTP"),
        ("Query Router", "默认兜底阈值", "0.40", "0.65"),
        ("Feature Store", "离线引擎", "Spark", "DuckDB"),
        ("Embedding Service", "主力模型", "hash-384", "bge-small-en-v1.5"),
        ("Alert Manager", "值班人", "Alice", "Marcus"),
        ("Release Train", "发布窗口", "Friday", "Tuesday"),
        ("Vector Index", "距离度量", "L2", "Cosine"),
        ("Sandbox Runner", "只读模式", "rw", "ro"),
        ("Prompt Compiler", "最大上下文", "4096", "8192"),
        ("Metrics Collector", "抓取间隔", "60s", "15s"),
        ("Session Cache", "过期时间", "1h", "24h"),
        ("Model Registry", "默认精度", "fp16", "bf16"),
        ("Shadow Evaluator", "重采样次数", "200", "2000"),
        ("Queue Dispatcher", "并发锁", "none", "single-flight"),
        ("Tenant Guard", "越权状态码", "403", "404"),
        ("Trace Exporter", "采样策略", "always-on", "parent-based"),
        ("Doc Chunker", "重叠长度", "0", "64"),
        ("Policy Engine", "未知工具策略", "allow", "require_approval"),
        ("Replay Mixer", "默认配比", "1:1", "1:3"),
        ("Checkpointer", "持久化引擎", "JSON", "SQLite"),
        ("Secret Scanner", "脱敏模式", "warn", "redact"),
        ("Dashboard UI", "监听地址", "0.0.0.0", "127.0.0.1"),
        ("Canary Router", "灰度流量", "50%", "5%"),
        ("Schema Migrator", "迁移工具", "manual-sql", "Alembic"),
        ("Token Counter", "分词方式", "whitespace", "chat_template"),
        ("KV Cache", "量化格式", "fp16", "fp8"),
        ("Batch Trainer", "梯度累积", "1", "4"),
        ("Backup Sync", "目标存储", "local-disk", "S3-Glacier"),
    ]

    for idx, (svc, attr, v1, v2) in enumerate(mix_entities):
        turns = [
            f"最初配置里 {svc} 的{attr}写的是 {v1}。",
            f"Note: we are no longer keeping {v1} on it — {svc} 的{attr}已统一更新为 {v2}。",
        ]
        items.append(
            {
                "id": f"ft_mix_{idx:03d}",
                "language": "bilingual",
                "phenomena": ["code_switching", "coreference", "negation"],
                "entity_key": f"{svc.lower()} {attr}",
                "turns": turns,
                "question": f"{svc} 现在的{attr}是什么？",
                "answer": v2,
                "stale_answers": [v1],
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    meta = {
        "file": str(out_jsonl).replace("\\", "/"),
        "sha256": sha,
        "total_items": len(items),
        "counts_by_language": {"en": 35, "zh": 35, "bilingual": 35},
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    build_free_text_conflicts()
