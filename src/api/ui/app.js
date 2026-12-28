"use strict";
const $ = (id) => document.getElementById(id);
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const fmt = (n, d = 0) =>
  n == null
    ? "—"
    : Number(n).toLocaleString("zh-CN", { minimumFractionDigits: d, maximumFractionDigits: d });
let key = "",
  page = "",
  sample = [],
  records = [],
  bench,
  tab = "decode",
  epoch = 0,
  refreshing = false;
function note(text = "") {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}
function table(id, heads, rows, empty = "没有记录") {
  const t = node("table"),
    tr = t.createTHead().insertRow(),
    b = t.createTBody();
  for (const col of heads) tr.append(node("th", col));
  for (const row of rows) {
    const r = b.insertRow();
    for (const value of row)
      r.insertCell().append(value instanceof Node ? value : document.createTextNode(value ?? "—"));
  }
  $(id).replaceChildren(rows.length ? t : node("p", empty, "empty"));
}
function numbers(id, items) {
  $(id).replaceChildren(
    ...items.map(([label, val, unit]) => {
      const cell = node("div");
      cell.append(node("span", label), node("strong", val), node("small", unit));
      return cell;
    }),
  );
}
async function api(url, body) {
  const headers = {};
  if (key) headers.Authorization = "Bearer " + key;
  if (body) headers["Content-Type"] = "application/json";
  const r = await fetch("/v1/" + url, {
    method: body ? "POST" : "GET",
    cache: "no-store",
    headers,
    body: body ? JSON.stringify(body) : undefined,
    redirect: "error",
    signal: AbortSignal.timeout(90000),
  });
  const value = await r.json();
  if (!r.ok)
    throw new Error(
      r.status === 401
        ? "需要有效的服务令牌。请打开连接设置。"
        : r.status + " · " + (value.error?.message || value.detail || "请求失败"),
    );
  return value;
}
function task(fn) {
  return async (event) => {
    event?.preventDefault();
    const token = epoch,
      btn = event?.submitter || event?.currentTarget;
    if (btn) btn.disabled = true;
    note();
    try {
      await fn(event);
    } catch (e) {
      if (token === epoch) note(e.message || "请求失败，请检查连接。");
    } finally {
      if (btn) btn.disabled = false;
    }
  };
}
function draw(label, rows, title, unit) {
  const high = Math.max(...rows.map((r) => r[1])),
    step = Math.pow(10, Math.floor(Math.log10(high)) - 1);
  const max = Math.ceil(high / (4 * step)) * 4 * step,
    plot = $("plot"),
    head = node("div", null, "plotrow head");
  const axis = node("div", null, "tick");
  for (let i = 0; i <= 4; i++) axis.append(node("span", fmt((max * i) / 4, max < 50 ? 1 : 0)));
  head.append(node("span", label), axis, node("span", title + " / " + unit));
  plot.replaceChildren(head);
  for (const [name, x, active] of rows) {
    const row = node("div", null, "plotrow" + (active ? " focus" : "")),
      track = node("div", null, "track"),
      bar = node("div", null, "bar");
    bar.style.width = (x / max) * 100 + "%";
    track.append(bar);
    row.append(node("span", name), track, node("span", fmt(x, 2)));
    plot.append(row);
  }
}
function plot() {
  if (!bench) return;
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => b.setAttribute("aria-pressed", String(tab === b.dataset.tab)));
  $("shape").hidden = tab !== "decode";
  if (tab === "decode") {
    const sel = bench.cases[Number($("shape").value)],
      u = sel.us;
    $("plotName").textContent = "解码耗时";
    const names = {
      repeat: "分页 · 复制 KV 头",
      gather_gqa: "分页 · 原生 GQA",
      gather_fold: "分页 · 查询头重排",
      per_head: "分页 · 逐头 Triton",
      grouped: "分页 · 分组 Triton",
      dense_gqa: "连续 · 原生 GQA",
      dense_fold: "连续 · 查询头重排",
    };
    numbers("numbers", [
      ["分组 Triton", fmt(u.grouped, 2), "µs / 单层 P50"],
      ["对比分页重排", fmt(u.gather_fold / u.grouped, 2) + "×", "同一分页布局"],
      ["对比连续重排", fmt(u.dense_fold / u.grouped, 2) + "×", "已连续存储的 KV"],
    ]);
    draw(
      "计算路径",
      Object.keys(names).map((m) => [names[m], u[m], m === "grouped"]),
      "P50",
      "µs",
    );
    $("method").textContent =
      "每条路径使用相同的输入，轮换计时顺序。每轮预热 20 次、计时 80 次，取 7 轮 P50 的中位数。连续布局不计分页转连续的成本。";
    table(
      "raw",
      ["计算路径", ...sel.trials.map((_, i) => "第 " + (i + 1) + " 轮")],
      Object.keys(names).map((m) => [names[m], ...sel.trials.map((r) => fmt(r[m], 2))]),
    );
  } else {
    const m = bench.metrics;
    $("plotName").textContent = "共享前缀缓存";
    numbers("numbers", [
      ["吞吐变化", "+" + fmt(m.throughput_gain_pct, 1) + "%", "各轮吞吐的中位数"],
      ["HTTP P95 降幅", fmt(m.p95_reduction_pct, 1) + "%", "各轮 P95 的中位数"],
      ["输出一致", fmt(m.paired_answers), "对配对请求"],
    ]);
    draw(
      "配对次序",
      bench.pairs.flatMap((p, i) =>
        ["A", "B"].map((k) => [
          "第 " + (i + 1) + " 组 · " + (k === "B" ? "开启" : "关闭"),
          p[k].qps,
          k === "B",
        ]),
      ),
      "吞吐",
      "req/s",
    );
    $("method").textContent =
      "本地 Qwen2.5-1.5B，每组 16 并发、64 个带编号请求，共享约 512 词系统前缀。预热后清空 KV 缓存。A 关闭缓存、B 开启缓存。";
    table(
      "raw",
      ["顺序", "关闭 P95 / ms", "开启 P95 / ms", "前缀命中", "答案差异"],
      bench.pairs.map((p) => [
        p.order,
        p.A.http_ms.p95,
        p.B.http_ms.p95,
        p.B.prefix_hits + "/64",
        p.changed_answers,
      ]),
    );
  }
}
async function loadBench() {
  if (!bench) {
    const r = await fetch("/console/bench.json", { cache: "no-store" });
    if (!r.ok) throw new Error("归档数据暂不可用，请刷新重试。");
    bench = await r.json();
    bench.cases.forEach((c, i) =>
      $("shape").add(new Option("批量 " + c.batch + "  /  序列 " + fmt(c.length), String(i))),
    );
    $("shape").selectedIndex = bench.cases.length - 1;
  }
  plot();
}
function series() {
  const live = sample.filter((x) => x.rate !== null);
  if (!live.length) {
    $("series").replaceChildren(node("p", "等待下一次采样，形成请求速率曲线。", "empty"));
    return;
  }
  const max = Math.max(1, ...live.map((x) => x.rate));
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 720 150");
  svg.setAttribute("preserveAspectRatio", "none");
  const line = document.createElementNS(svg.namespaceURI, "polyline");
  line.setAttribute("stroke", "#224fc3");
  line.setAttribute("stroke-width", "2");
  line.setAttribute("fill", "none");
  line.setAttribute(
    "points",
    "0,142 " +
      live
        .map((s, i) => [((i + 1) * 720) / live.length, 142 - (130 * s.rate) / max].join(","))
        .join(" "),
  );
  svg.append(line);
  $("series").replaceChildren(
    svg,
    node(
      "span",
      "最近 " +
        live.length +
        " 个区间，当前 " +
        fmt(live.at(-1).rate, 2) +
        " req/s，峰值 " +
        fmt(Math.max(...live.map((x) => x.rate)), 2) +
        " req/s",
      "hint",
    ),
  );
}
async function summary(token) {
  const d = await api("ops/summary");
  if (token !== epoch) return;
  const q = d.queries,
    s = d.scheduler,
    e = d.engine;
  $("live").textContent = s?.draining
    ? "排空中"
    : d.backend === "mock"
      ? "模拟后端"
      : "已连接 · " + d.backend;
  $("live").dataset.status = s?.draining ? "error" : "ok";
  if (page === "observe") {
    const now = Date.now(),
      last = sample.at(-1);
    if (last && (q.queries < last.n || now - last.at > 15000)) sample = [];
    if (!sample.length || now - last.at >= 1000)
      sample.push({
        n: q.queries,
        at: now,
        rate: sample.length ? (1000 * (q.queries - last.n)) / (now - last.at) : null,
      });
    sample = sample.slice(-60);
    series();
    $("scope").textContent = [
      d.backend === "mock" ? "模拟后端" : d.model,
      "版本 " + (d.version || "基础模型"),
      "进程启动以来",
      new Date().toLocaleTimeString(),
    ].join("　/　");
    numbers("stats", [
      ["完成请求", fmt(q.queries), "检索 " + fmt(q.retrieved) + " 条记忆"],
      ["平均首 token", fmt(q.mean_ttft_ms, 1), "ms"],
      ["平均端到端", fmt(q.mean_e2e_ms, 1), "ms"],
    ]);
    table(
      "scheduler",
      ["监控项", "当前值", "口径"],
      s
        ? [
            ["在途 / 排队", s.inflight + " / " + s.queued, "请求数"],
            ["活动 / 缓存页", s.pages + " / " + s.cached_pages, e.page_size + " tokens / 页"],
            ["前缀命中", s.prefix_hits + " / " + s.prefix_queries, e.prefix_caching ? "开启" : "关闭"],
            ["过载拒绝 / 排队超时", s.rejected + " / " + s.expired, "累计"],
            ["批次失败 / 静态回退", s.failed_batches + " / " + s.fallbacks, "累计"],
            ["批量上限", e.batch_size, e.batch_token_budget + " tokens / 批"],
          ]
        : [],
      "当前后端未启用批调度，暂无页池指标。",
    );
  }
  if (page === "sleep") {
    const active = d.memory.active || 0;
    $("trainState").textContent = "生效记忆 " + active + " 条　·　" + d.backend;
    $("train").disabled = !active;
  }
}
function showRecords() {
  const term = $("search").value.toLocaleLowerCase();
  const shown = records.filter((x) => x.entity_key?.toLocaleLowerCase().includes(term) || !term);
  $("memoryTitle").textContent = "最近记录　" + shown.length + " / " + records.length;
  table(
    "memories",
    ["实体", "当前值 / 历史值", "状态", "训练轮次"],
    shown.map((r) => [r.entity_key, r.fact_value, r.status, r.consolidation_cycle]),
    term ? "没有匹配的实体。" : "尚未写入记忆。",
  );
}
async function refresh() {
  const token = epoch;
  await summary(token);
  if (token !== epoch) return;
  if (page === "memory") {
    const r = await api("memories?limit=500");
    if (token === epoch) {
      records = r.memories;
      showRecords();
    }
  }
  if (page === "sleep") {
    const [jobs, history] = await Promise.all([api("sleep/jobs"), api("sleep/history")]);
    if (token !== epoch) return;
    table(
      "jobs",
      ["任务", "创建时间", "状态", "操作"],
      jobs.map((j) => {
        let action = "—";
        if (["running", "queued"].includes(j.status)) {
          $("train").disabled = true;
          action = node("button", "取消任务");
          action.onclick = () =>
            confirmAction("取消训练", j.job_id, () =>
              api("sleep/jobs/" + encodeURIComponent(j.job_id) + "/cancel", {}),
            );
        }
        return [
          j.job_id.slice(0, 10),
          new Date(j.created_at * 1000).toLocaleString(),
          j.status,
          action,
        ];
      }),
      "尚无训练任务。",
    );
    table(
      "history",
      ["轮次", "决策依据"],
      history.map((h, i) => [h.cycle ?? i + 1, h.reason ?? JSON.stringify(h)]),
      "尚无发布记录。",
    );
  }
}
function confirmAction(title, what, operation) {
  $("confirmTitle").textContent = title;
  $("confirmText").textContent = what;
  const token = epoch;
  $("commit").onclick = task(async () => {
    $("confirm").close();
    if (token !== epoch) return;
    await operation();
    if (token === epoch) await refresh();
  });
  $("confirm").showModal();
}
function visit() {
  epoch++;
  page = ["query", "observe", "memory", "sleep"].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "bench";
  document.querySelectorAll("main>section").forEach((el) => (el.hidden = el.id !== page));
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  note();
  const token = epoch;
  if (page === "bench") loadBench().catch((e) => note(e.message));
  refresh().catch((e) => {
    if (epoch === token) {
      $("live").textContent = "未连接";
      $("live").dataset.status = "error";
      if (page !== "bench") note(e.message);
    }
  });
}
function credentials(next) {
  key = next;
  records = [];
  sample = [];
  ["question", "entity", "value", "apiKey", "search"].forEach((id) => ($(id).value = ""));
  $("confirmText").textContent = "";
  $("commit").onclick = null;
  $("memoryTitle").textContent = "最近记录";
  [
    "ingested",
    "memories",
    "jobs",
    "history",
    "stats",
    "scope",
    "scheduler",
    "series",
    "answer",
    "qMeta",
    "trainState",
    "qStats",
  ].forEach((id) => $(id).replaceChildren());
  $("reply").hidden = true;
  $("train").disabled = true;
  $("connect").close();
  visit();
}
$("connectForm").onsubmit = (e) => {
  e.preventDefault();
  credentials($("apiKey").value.trim());
};
$("auth").onclick = () => $("connect").showModal();
$("connect").onclose = () => ($("apiKey").value = "");
$("forget").onclick = () => credentials("");
document.querySelectorAll(".close").forEach((b) => (b.onclick = () => b.closest("dialog").close()));
document.querySelectorAll("[data-tab]").forEach(
  (b) =>
    (b.onclick = () => {
      tab = b.dataset.tab;
      plot();
    }),
);
$("shape").onchange = plot;
$("refresh").onclick = $("reloadJobs").onclick = $("reloadMemory").onclick = task(refresh);
$("search").oninput = showRecords;
$("queryForm").onsubmit = task(async () => {
  const token = epoch,
    question = $("question").value.trim();
  if (!question) throw new Error("请输入问题。");
  $("reply").hidden = true;
  const q = await api("wake/query", { question, use_parametric_bridge: $("bridge").checked });
  if (token !== epoch) return;
  $("answer").textContent = q.answer;
  numbers("qStats", [
    ["首 token", fmt(q.ttft_ms, 1), "ms"],
    ["端到端", fmt(q.e2e_ms, 1), "ms"],
    ["排队", fmt(q.queue_ms, 1), "ms"],
  ]);
  $("qMeta").textContent =
    "批量 " +
    q.batch_size +
    "　检索 " +
    q.retrieved_count +
    " 条　版本 " +
    (q.active_lora_version || "基础模型");
  $("reply").hidden = false;
});
$("ingestForm").onsubmit = (e) => {
  e.preventDefault();
  const entity_key = $("entity").value.trim(),
    fact_value = $("value").value.trim(),
    token = epoch;
  if (!entity_key || !fact_value) {
    note("实体名和当前值均不能为空。");
    return;
  }
  confirmAction("写入或纠正事实", entity_key + " → " + fact_value, async () => {
    const r = await api("wake/ingest", {
      entity_key,
      fact_value,
      text: entity_key + "：" + fact_value,
    });
    if (token !== epoch) return;
    $("ingested").textContent =
      "已写入 " + r.inserted_ids.length + " 条，替换 " + r.deprecated_ids.length + " 条。";
    $("ingestForm").reset();
  });
};
$("train").onclick = () =>
  confirmAction("启动异步训练", "任务会占用本机计算资源。是否继续？", () => api("sleep/jobs", {}));
setInterval(async () => {
  if (refreshing || document.hidden || !["observe", "sleep"].includes(page)) return;
  const token = epoch;
  refreshing = true;
  try {
    await refresh();
    if (token === epoch) note();
  } catch (e) {
    if (token === epoch) {
      note(e.message);
      $("live").textContent = "采样失败";
      $("live").dataset.status = "error";
    }
  } finally {
    refreshing = false;
  }
}, 5000);
window.addEventListener("hashchange", visit);
visit();
