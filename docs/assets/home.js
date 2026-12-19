/* Home: the standard gauge × interlocking signal box. Every number on the
   board, the order strip, the ribbon and the register is returned by the
   compiled moononnx library in docs/engine/moononnx.js (probe on four
   specimens); this file only renders that JSON and handles selection. */
const $ = (id) => document.getElementById(id);
const T = (en, zh) => MoonSite.t(en, zh);
const SVG_NS = "http://www.w3.org/2000/svg";
const esc = (value) =>
  String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);

const SAMPLES = [
  { key: "linear_relu" },
  { key: "gemm_softmax" },
  { key: "matmul_tanh_transpose" },
  { key: "bad_matmul" },
];
const DTYPES = { FLOAT: "f32", DOUBLE: "f64", FLOAT16: "f16", BFLOAT16: "bf16", INT32: "i32", INT64: "i64", INT8: "i8", UINT8: "u8", BOOL: "bool" };
const shortDtype = (name) => DTYPES[name] || String(name || "?").toLowerCase();
const nodeWord = (n) => T(`${n} node${n === 1 ? "" : "s"}`, `${n} 个节点`);

let index = 0;
let loaded = false;
let engineError = null;
let probeFn = null;
const cache = new Map();

/* ————— loading the compiled library ————— */
import("../engine/moononnx.js")
  .then((mod) => {
    probeFn = mod.probe;
    loaded = true;
    render();
  })
  .catch((error) => {
    engineError = error && error.message ? error.message : String(error);
    loaded = true;
    render();
  });

function resultFor(sample) {
  if (!probeFn) return null;
  if (!cache.has(sample)) cache.set(sample, JSON.parse(probeFn(sample, 7, 24)));
  return cache.get(sample);
}

/* ————— protobuf wire slicing: the real encoded bytes, measured to scale ————— */
const SEG_TEXT = {
  header: ["header", "模型头"],
  nodes: ["nodes", "节点"],
  names: ["labels", "名称"],
  weights: ["weights", "权重"],
  signatures: ["signatures", "签名"],
  frame: ["frame", "帧"],
  opset: ["opset", "算子集"],
  metadata: ["metadata", "元数据"],
  other: ["other", "其他"],
  model: ["model", "模型"],
};
const segLabel = (key) => T(...(SEG_TEXT[key] || SEG_TEXT.other));

function readVarint(bytes, i) {
  let shift = 0;
  let value = 0;
  while (i < bytes.length) {
    const b = bytes[i++];
    value += (b & 0x7f) * Math.pow(2, shift);
    if ((b & 0x80) === 0) return [value, i];
    shift += 7;
    if (shift > 63) throw new Error("varint too long");
  }
  throw new Error("truncated varint");
}

function scanFields(bytes, start, end) {
  const fields = [];
  let i = start;
  while (i < end) {
    const at = i;
    const [tag, next] = readVarint(bytes, i);
    i = next;
    const field = Math.floor(tag / 8);
    const wireType = tag % 8;
    let payloadStart = i;
    let payloadEnd = i;
    if (wireType === 0) {
      const [, after] = readVarint(bytes, i);
      i = after;
    } else if (wireType === 1) {
      i += 8;
    } else if (wireType === 2) {
      const [len, after] = readVarint(bytes, i);
      payloadStart = after;
      payloadEnd = after + len;
      i = payloadEnd;
    } else if (wireType === 5) {
      i += 4;
    } else {
      throw new Error("unsupported wire type " + wireType);
    }
    if (i > end) throw new Error("field overruns its message");
    fields.push({ field, wireType, size: i - at, payloadStart, payloadEnd });
  }
  return fields;
}

function wireSegments(result) {
  const hex = result.wire_hex || "";
  const total = result.wire_len || 0;
  if (!hex || hex.length !== total * 2) return [{ key: "model", bytes: total }];
  const bytes = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    bytes[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  const segments = [];
  const push = (key, count) => {
    if (count <= 0) return;
    const last = segments[segments.length - 1];
    if (last && last.key === key) last.bytes += count;
    else segments.push({ key, bytes: count });
  };
  const graphKeys = { 1: "nodes", 2: "names", 5: "weights", 10: "names", 11: "signatures", 12: "signatures", 13: "signatures" };
  for (const top of scanFields(bytes, 0, total)) {
    if (top.field === 7 && top.wireType === 2) {
      let inner = 0;
      for (const sub of scanFields(bytes, top.payloadStart, top.payloadEnd)) {
        push(graphKeys[sub.field] || "other", sub.size);
        inner += sub.size;
      }
      push("frame", top.size - inner);
    } else if (top.field === 8) {
      push("opset", top.size);
    } else if (top.field === 14) {
      push("metadata", top.size);
    } else {
      push("header", top.size);
    }
  }
  const sum = segments.reduce((acc, seg) => acc + seg.bytes, 0);
  return sum === total ? segments : [{ key: "model", bytes: total }];
}

/* ————— the consist ribbon ————— */
const wireRibbon = $("wire-ribbon");
const wireRule = $("wire-rule");
const wireReadout = $("wire-readout");
const wireFile = $("wire-file");
const wireSize = $("wire-size");
const wireLegend = $("wire-legend");
let wireState = { sample: "", total: 0, segments: [], preview: -1, selected: -1 };

function paintWireReadout() {
  if (!wireReadout || !wireState.segments.length) return;
  const { sample, total, segments, preview, selected } = wireState;
  const at = preview >= 0 ? preview : selected;
  if (at >= 0 && segments[at]) {
    const seg = segments[at];
    const label = segLabel(seg.key);
    const pct = total ? Math.round((seg.bytes / total) * 100) : 0;
    wireReadout.innerHTML = T(
      `<b>${esc(label)}</b> · ${seg.bytes} bytes · ${pct}% of the ${esc(sample)}.onnx consist`,
      `<b>${esc(label)}</b> · ${seg.bytes} 字节 · 占 ${esc(sample)}.onnx 编组的 ${pct}%`
    );
    return;
  }
  wireReadout.innerHTML = T(
    `<b>${esc(sample)}.onnx</b> · ${total} bytes in ${segments.length} parts — hover or tap a part to measure it`,
    `<b>${esc(sample)}.onnx</b> · ${total} 字节，共 ${segments.length} 段——悬停或点按任意一段查看占比`
  );
}

function toggleWireSegment(i) {
  wireState.preview = -1;
  wireState.selected = wireState.selected === i ? -1 : i;
  applyWireSelection();
  paintWireReadout();
}

function applyWireSelection() {
  if (wireRibbon) {
    wireRibbon.querySelectorAll(".wseg").forEach((el, i) => {
      const on = i === wireState.selected;
      el.classList.toggle("is-on", on);
      el.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }
  if (wireLegend) {
    wireLegend.querySelectorAll(".wlegend-item").forEach((el, i) => {
      const on = i === wireState.selected;
      el.classList.toggle("is-on", on);
      el.setAttribute("aria-pressed", on ? "true" : "false");
    });
  }
}

/* Labels adapt to measured pixel width: full tag, vertical label or — on
   phones, where the inline labels are hidden — the legend chips below. */
function fitWireLabels() {
  if (!wireRibbon) return;
  wireRibbon.querySelectorAll(".wseg").forEach((el) => {
    const px = el.getBoundingClientRect().width;
    const label = (el.querySelector(".wseg-tag b")?.textContent || "").trim();
    const bytes = (el.querySelector(".wseg-tag span")?.textContent || "").trim();
    const need = Math.max(label.length * 5.7, bytes.length * 5.4) + 6;
    const tiny = px < 22;
    el.classList.toggle("tiny", tiny);
    el.classList.toggle("narrow", !tiny && px < need);
  });
}
addEventListener("resize", () => {
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(fitWireLabels);
});

function clearWire(message) {
  wireState = { sample: SAMPLES[index].key, total: 0, segments: [], preview: -1, selected: -1 };
  if (wireFile) wireFile.textContent = SAMPLES[index].key + ".onnx";
  if (wireSize) wireSize.textContent = "";
  if (wireRule) wireRule.innerHTML = "";
  if (wireLegend) wireLegend.innerHTML = "";
  if (wireRibbon) {
    wireRibbon.classList.add("is-empty");
    wireRibbon.textContent = message;
  }
  if (wireReadout) wireReadout.textContent = message;
}

function paintWire(result) {
  if (!wireRibbon || !wireRule || !wireFile || !wireSize) return;
  const specimen = SAMPLES[index];
  const total = result.wire_len;
  const segments = wireSegments(result);
  wireFile.textContent = specimen.key + ".onnx";
  wireSize.textContent = T(
    `${total} bytes · ${result.graph.node_count} nodes · ${result.graph.initializers.length} weights`,
    `${total} 字节 · ${result.graph.node_count} 个节点 · ${result.graph.initializers.length} 个权重`
  );
  wireState = { sample: specimen.key, total, segments, preview: -1, selected: -1 };
  wireRibbon.classList.remove("is-empty");
  wireRibbon.innerHTML = "";
  if (wireRule) wireRule.innerHTML = "";
  if (wireLegend) wireLegend.innerHTML = "";
  segments.forEach((seg, i) => {
    const share = total ? seg.bytes / total : 0;
    const label = segLabel(seg.key);
    const aria = T(
      `${label} · ${seg.bytes} bytes · ${Math.round(share * 100)}% of the consist`,
      `${label} · ${seg.bytes} 字节 · 占编组 ${Math.round(share * 100)}%`
    );
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "wseg";
    btn.dataset.key = seg.key;
    btn.style.setProperty("--grow", String(seg.bytes));
    btn.setAttribute("aria-label", aria);
    btn.setAttribute("aria-pressed", "false");
    btn.innerHTML = `<span class="bar"><span class="bar-label">${esc(label)}</span></span><span class="wseg-tag"><b>${esc(label)}</b><span>${seg.bytes} B</span></span>`;
    btn.addEventListener("mouseenter", () => { wireState.preview = i; paintWireReadout(); });
    btn.addEventListener("focus", () => { wireState.preview = i; paintWireReadout(); });
    btn.addEventListener("click", () => toggleWireSegment(i));
    wireRibbon.appendChild(btn);
    if (wireLegend) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "wlegend-item";
      chip.dataset.key = seg.key;
      chip.setAttribute("aria-label", aria);
      chip.setAttribute("aria-pressed", "false");
      chip.innerHTML = `<i aria-hidden="true"></i><b>${esc(label)}</b><small>${seg.bytes} B</small>`;
      chip.addEventListener("mouseenter", () => { wireState.preview = i; paintWireReadout(); });
      chip.addEventListener("focus", () => { wireState.preview = i; paintWireReadout(); });
      chip.addEventListener("click", () => toggleWireSegment(i));
      wireLegend.appendChild(chip);
    }
  });
  fitWireLabels();
  wireRibbon.onmouseleave = () => { wireState.preview = -1; paintWireReadout(); };
  wireRibbon.onfocusout = (event) => {
    if (!wireRibbon.contains(event.relatedTarget)) {
      wireState.preview = -1;
      paintWireReadout();
    }
  };
  [0, 0.25, 0.5, 0.75, 1].forEach((pos, i) => {
    const tick = document.createElement("span");
    tick.className = "wtick";
    tick.style.left = (pos * 100).toFixed(2) + "%";
    tick.textContent = i === 4 ? `${total} B` : String(Math.round(total * pos));
    wireRule.appendChild(tick);
  });
  paintWireReadout();
}

/* ————— the register: what arrived, what was switched and returned ————— */
const probeRead = $("probe-read");
const probeWind = $("probe-wind");
const probeLive = $("probe-live");

function prow(label, value, tone) {
  return `<div class="prow"><span>${esc(label)}</span><b${tone ? ` class="${tone}"` : ""}>${esc(value)}</b></div>`;
}
function krow(name, middle, tail) {
  return `<div class="krow"><b>${esc(name)}</b><span>${esc(middle)}</span><i>${esc(tail)}</i></div>`;
}
function psec(text) {
  return `<div class="psec">${esc(text)}</div>`;
}
function verdict(kind, badge, text) {
  return `<div class="probe-verdict ${kind}"><b>${esc(badge)}</b>${esc(text)}</div>`;
}

function paintProbe(result) {
  if (!probeRead || !probeWind) return;
  const g = result.graph;
  const v = result.verify;
  const l = result.lower;
  if (probeLive) probeLive.classList.remove("bad");

  let read = "";
  read += prow("model", g.name);
  read += prow("wire", T(`${result.wire_len} bytes · protobuf`, `${result.wire_len} 字节 · protobuf`));
  read += prow("ir_version", String(g.ir_version));
  read += prow("opset", (g.opset || []).map((o) => `${o.domain} ${o.version}`).join(" · "));
  read += prow("nodes", `${g.node_count} · ${(g.nodes || []).map((n) => n.op).join(" → ")}`);
  read += prow("inputs", (g.inputs || []).map((x) => `${x.name} ${x.dims}`).join(" · "));
  read += prow("outputs", (g.outputs || []).map((x) => `${x.name} ${x.dims}`).join(" · "));
  if (v.ok) {
    read += verdict(
      "ok",
      T("CLEARED", "已放行"),
      T(
        `ir ${g.ir_version} · opset ${v.opset} · ${v.node_count} nodes · ${v.shapes.length} shapes inferred`,
        `ir ${g.ir_version} · opset ${v.opset} · ${v.node_count} 个节点 · 推断 ${v.shapes.length} 个形状`
      )
    );
    read += psec(T(`inferred shapes · ${v.shapes.length}`, `推断出的形状 · ${v.shapes.length}`));
    for (const sh of v.shapes || []) read += krow(sh.name, shortDtype(sh.dtype), sh.dims);
  } else {
    read += verdict("bad", T("LOCKED", "已锁闭"), v.error || T("unknown error", "未知错误"));
    read += psec(T(`consist under lock · ${nodeWord(g.node_count)}`, `锁闭中的编组 · ${nodeWord(g.node_count)}`));
    for (const n of g.nodes || []) {
      read += krow(n.op, `${(n.inputs || []).join(" + ")} → ${(n.outputs || []).join(", ")}`, "—");
    }
  }
  probeRead.innerHTML = read;

  let wind = "";
  if (l.ok && l.ggml) {
    const gg = l.ggml;
    const back = l.back || {};
    const model = back.model || {};
    const again = back.verify || {};
    const re = back.relowered || {};
    wind += prow("to_ggml", T(`${gg.node_count} ggml nodes`, `${gg.node_count} 个 ggml 节点`));
    wind += psec(T("lowered graph · ggml", "下降后的图 · ggml"));
    for (const n of gg.nodes || []) {
      wind += krow(
        n.op,
        `${(n.src || []).join(" + ")} → ${n.dst ? n.dst.name : "?"}`,
        n.dst ? `${n.dst.shape} ${n.dst.dtype}` : ""
      );
    }
    wind += psec(T("returned · from_ggml", "绕回 · from_ggml"));
    wind += prow(
      T("verify again", "再次校验"),
      again.ok ? T(`verified · ${nodeWord(again.node_count)}`, `通过 · ${nodeWord(again.node_count)}`) : T("not verified", "未通过"),
      again.ok ? "ok" : "bad"
    );
    wind += prow("onnx nodes", `${model.node_count ?? "—"} · ${(model.ops || []).join(" → ")}`);
    wind += prow(
      "re-lowered",
      re.ok ? `${re.node_count} · ${(re.ops || []).join(" → ")}` : re.error || "—",
      re.ok ? "ok" : "bad"
    );
  } else {
    wind += verdict(
      "idle",
      T("ROUTE LOCKED", "进路锁闭"),
      T(
        "A refused consist never reaches the transfer siding: verify_model must clear the route before to_ggml is called.",
        "被拒绝的编组不会进入换装线：必须先由 verify_model 放行进路，才会调用 to_ggml。"
      )
    );
    wind += prow("to_ggml", T("not called", "未调用"), "bad");
    wind += prow("from_ggml", T("not called", "未调用"), "bad");
  }
  probeWind.innerHTML = wind;
}

/* ————— the signal box: plates, lamps, order strip ————— */
function paintBoard(result) {
  const s = SAMPLES[index];
  const g = result.graph;
  const v = result.verify;
  const l = result.lower;
  const clear = Boolean(v.ok);
  const backOk = clear && l.ok && l.back && l.back.verify && l.back.verify.ok;
  const nodes = clear ? v.node_count : g.node_count;

  $("g-opset").textContent = String(g.opset && g.opset[0] ? g.opset[0].version : "—");
  $("g-nodes").textContent = String(nodes).padStart(2, "0");
  $("g-out").textContent = clear ? shortDtype(g.outputs && g.outputs[0] && g.outputs[0].dtype) : "err";
  $("p-out").classList.toggle("bad", !clear);

  const tower = $("tower");
  if (tower) tower.classList.toggle("danger", !clear);
  const board = $("board-svg");
  if (board) board.classList.toggle("is-danger", !clear);
  const signal = $("signal");
  if (signal) signal.setAttribute("class", "signal " + (clear ? "clear" : "danger"));
  $("t-bytes").textContent = `${result.wire_len} B`;
  const loweredOk = clear && l.ok && l.ggml;
  $("t-ggml").textContent = loweredOk
    ? T(`${l.ggml.node_count} nodes`, `${l.ggml.node_count} 节点`)
    : clear
      ? T("refused", "拒绝")
      : T("route", "进路");
  $("t-ggml-note").textContent = loweredOk ? T(" · cleared", " · 已放行") : T(" · locked", " · 锁闭");
  const service = $("service");
  if (service) service.style.display = clear ? "" : "none";
  if (clear) {
    const motion = $("service-motion");
    if (motion && motion.beginElement) {
      try { motion.beginElement(); } catch (err) { /* ignore */ }
    }
  }

  const order = $("order");
  if (order) order.classList.toggle("danger", !clear);
  $("order-serial").textContent = "NO. 0" + (index + 1);
  $("order-file").textContent = `${s.key}.onnx · ${result.wire_len} B · ${nodeWord(nodes)}`;
  $("order-state").textContent = clear ? T("CLEAR", "已放行") : T("DANGER", "已锁闭");
  const ggmlCount = l.ggml ? l.ggml.node_count : 0;
  $("order-text").textContent = clear
    ? (backOk
        ? T(
            `verified opset ${v.opset} · ${v.node_count} nodes · lowered to ${ggmlCount} ggml nodes · round-trip verified`,
            `校验通过 opset ${v.opset} · ${v.node_count} 个节点 · 下降为 ${ggmlCount} 个 ggml 节点 · 回环校验通过`
          )
        : T(
            `verified opset ${v.opset} · ${v.node_count} nodes · lowered to ${ggmlCount} ggml nodes`,
            `校验通过 opset ${v.opset} · ${v.node_count} 个节点 · 下降为 ${ggmlCount} 个 ggml 节点`
          ))
    : T(`refused — ${v.error}`, `已拒绝 — ${v.error}`);

  document.querySelectorAll("button[data-home-sample]").forEach((btn) => {
    const on = btn.dataset.homeSample === s.key;
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    if (btn.classList.contains("lever")) btn.parentElement.classList.toggle("active", on);
  });
}

/* ————— empty / loading / error states ————— */
function paintState() {
  const specimen = SAMPLES[index];
  const msg = engineError
    ? T(`the compiled engine is not available (${engineError})`, `编译引擎不可用（${engineError}）`)
    : T("reading the compiled library…", "正在读取编译库…");
  if (probeLive) probeLive.classList.toggle("bad", Boolean(engineError));
  if (!$("order-serial")) return;
  $("order-serial").textContent = "NO. 0" + (index + 1);
  $("order-file").textContent = `${specimen.key}.onnx`;
  $("order-state").textContent = engineError ? T("OFFLINE", "离线") : T("READING", "读取中");
  $("order-text").textContent = msg;
  const order = $("order");
  if (order) order.classList.toggle("danger", Boolean(engineError));
  if (probeRead) probeRead.innerHTML = verdict(engineError ? "bad" : "idle", T("reading", "读取中"), msg);
  if (probeWind) probeWind.innerHTML = verdict("idle", T("waiting", "等待"), T("for verify_model to clear the route…", "等待 verify_model 放行进路…"));
  clearWire(msg);
  document.querySelectorAll("button[data-home-sample]").forEach((btn) => {
    const on = btn.dataset.homeSample === specimen.key;
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    if (btn.classList.contains("lever")) btn.parentElement.classList.toggle("active", on);
  });
}

/* ————— master render ————— */
function render() {
  const specimen = SAMPLES[index];
  let result = null;
  if (loaded && !engineError) {
    try {
      result = resultFor(specimen.key);
    } catch (error) {
      engineError = error && error.message ? error.message : String(error);
    }
  }
  if (!result) {
    paintState();
    return;
  }
  paintBoard(result);
  paintWire(result);
  paintProbe(result);
}

function select(key) {
  const next = SAMPLES.findIndex((s) => s.key === key);
  if (next < 0) return;
  index = next;
  render();
}

document.querySelectorAll("button[data-home-sample]").forEach((btn) => {
  if (btn.classList.contains("lever")) {
    btn.addEventListener("click", () => select(btn.dataset.homeSample));
  } else {
    btn.addEventListener("click", () => select(btn.dataset.homeSample));
  }
});
const driveBtn = $("drive-btn");
if (driveBtn) driveBtn.addEventListener("click", () => select(SAMPLES[(index + 1) % SAMPLES.length].key));

MoonSite.onLang(() => render());
render();
