"""Streamlit console backed by the running Wake-Sleep HTTP service."""

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("WAKE_SLEEP_API_URL", "http://127.0.0.1:8080").rstrip("/")
st.set_page_config(page_title="Wake-Sleep 记忆服务", layout="wide")


def request(path: str, body: dict[str, Any] | None = None) -> Any:
    token = st.session_state.get("service_token", "").strip()
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        if body is None:
            response = httpx.get(API_URL + path, headers=headers, timeout=10, trust_env=False)
        else:
            response = httpx.post(API_URL + path, headers=headers, json=body, timeout=900, trust_env=False)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        st.error(f"服务返回 {exc.response.status_code} · {exc.response.text}")
    except httpx.RequestError as exc:
        st.error(f"无法连接 {API_URL} · {exc}")
    st.stop()


def main() -> None:
    st.title("Wake-Sleep 记忆服务")
    st.link_button("打开推理工作台与异步任务记录", API_URL + "/console")
    st.sidebar.text_input("服务令牌（启用鉴权时填写）", type="password", key="service_token")
    health = request("/health")
    st.caption(f"{health['backend']} · {health['model']} · {health['active_lora_version']}")
    wake, sleep = st.tabs(["查询与纠正", "训练与发布"])
    with wake:
        with st.form("query"):
            question = st.text_input("问题")
            if st.form_submit_button("查询") and question.strip():
                result = request("/wake/query", {"question": question})
                st.write(result["answer"])
                st.caption(f"首 token {result['ttft_ms']:.1f} ms · 检索 {result['retrieved_count']} 条 · {result['active_lora_version']}")
        with st.form("ingest"):
            key = st.text_input("事实名称", placeholder="例如，北辰中继站的呼号")
            value = st.text_input("当前值")
            if st.form_submit_button("写入或纠正") and key.strip() and value.strip():
                result = request("/wake/ingest", {"entity_key": key, "text": f"{key}：{value}", "fact_value": value})
                st.success(f"已写入，替换了 {len(result['deprecated_ids'])} 条旧记录。")
        memories = request("/memories")["memories"]
        if memories:
            st.dataframe([{k: row[k] for k in ("entity_key", "fact_value", "status", "consolidation_cycle")}
                          for row in memories], hide_index=True)
    with sleep:
        if st.button("训练并评估候选 LoRA", disabled=not request("/health")["memory_status_counts"]["active"]):
            with st.spinner("训练及评估中"):
                decision = request("/sleep/trigger", {})["decision"]
                st.write(decision["reason"])
        history = request("/sleep/history")
        if history:
            st.dataframe(history, hide_index=True)
        else:
            st.caption("尚无训练决策。")


if __name__ == "__main__":
    main()
