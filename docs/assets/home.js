/* Home: the two-faced watch, the wire ribbon and the live probe. The library
   compiled into docs/engine/moononnx.js does every decode, verify, lowering and
   round trip; this file only slices the bytes it returns and lays out the JSON. */
const SVG_NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);
const t = (en, zh) => MoonSite.t(en, zh);
const esc = (value) =>
  String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);

/* ————— dial chapter ring: all 18 opset marks 7..24 ————— */
const ticks = $("dial-ticks");
if (ticks) {
  for (let i = 0; i < 18; i++) {
    const angle = (i / 18) * Math.PI * 2 - Math.PI / 2;
    const line = document.createElementNS(SVG_NS, "line");
    line.setAttribute("x1", 200 + Math.cos(angle) * 133);
    line.setAttribute("y1", 200 + Math.sin(angle) * 133);
    line.setAttribute("x2", 200 + Math.cos(angle) * 144);
    line.setAttribute("y2", 200 + Math.sin(angle) * 144);
    line.setAttribute("stroke", "currentColor");
    line.setAttribute("stroke-width", i === 14 ? "2.2" : "1");
    ticks.appendChild(line);
    const text = document.createElementNS(SVG_NS, "text");
    text.setAttribute("x", 200 + Math.cos(angle) * 119);
    text.setAttribute("y", 200 + Math.sin(angle) * 119 + 3);
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("class", "dial-num");
    text.style.fontSize = "8.2px";
    text.textContent = String(7 + i);
    ticks.appendChild(text);
  }
}

/* ————— teeth for the four gear wheels ————— */
function addTeeth(id, count, radius, width) {
  const group = $(id);
  if (!group) return;
  for (let i = 0; i < count; i++) {
    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", -width / 2);
    rect.setAttribute("y", -(radius + 4));
    rect.setAttribute("width", width);
    rect.setAttribute("height", 8);
    rect.setAttribute("rx", "1");
    rect.setAttribute("fill", "#d9b36a");
    rect.setAttribute("transform", `rotate(${(i / count) * 360})`);
    group.appendChild(rect);
  }
}
addTeeth("teeth1", 28, 50, 5);
addTeeth("teeth2", 20, 36, 4.4);
addTeeth("teeth3", 14, 26, 3.8);
addTeeth("teeth4", 10, 18, 3.2);

/* ————— turning the watch ————— */
const watch = $("watch");
const flipNote = $("flip-note");
let showingBack = false;
function setSide(back) {
  showingBack = back;
  if (watch) watch.classList.toggle("flipped", back);
  if (flipNote) {
    flipNote.textContent = back
      ? t("Caseback · moonggml movement · to_ggml / from_ggml", "底盖侧 · moonggml 机芯 · to_ggml / from_ggml")
      : t("Dial side · ONNX ModelProto · decoded and verified", "表盘侧 · ONNX ModelProto · 已解码并校验");
  }
}
if (watch) {
  watch.addEventListener("click", () => setSide(!showingBack));
  watch.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      setSide(!showingBack);
    }
  });
}
const flipBtn = $("flip-btn");
if (flipBtn) flipBtn.addEventListener("click", () => setSide(!showingBack));

/* ————— specimens through the compiled library ————— */
const SPECIMENS = [
  { key: "linear_relu", ops: "MatMul → Add → Relu" },
  { key: "gemm_softmax", ops: "Gemm → Softmax" },
  { key: "matmul_tanh_transpose", ops: "MatMul → Tanh → Transpose" },
  { key: "bad_matmul", ops: "refused: inner dimension" },
];
let specimenIndex = 0;
let lastResult = null;
let lastError = null;
let engineLoaded = false;
let engineDown = false;

const readout = $("watch-readout");
const hourHand = $("hour-hand");
const minuteHand = $("minute-hand");
const dialNodes = $("dial-nodes");
const dialDate = $("dial-date");

const DTYPES = { FLOAT: "f32", DOUBLE: "f64", FLOAT16: "f16", BFLOAT16: "bf16", INT32: "i32", INT64: "i64", INT8: "i8", UINT8: "u8", BOOL: "bool" };
const shortDtype = (name) => DTYPES[name] || String(name || "?").toLowerCase();

/* ————— dial readout ————— */
function paintReadout() {
  if (!readout) return;
  const specimen = SPECIMENS[specimenIndex];
  if (lastError) {
    readout.classList.add("bad");
    readout.textContent = t("Specimen ", "样品 ") + specimen.key + " · " + lastError;
    return;
  }
  if (!lastResult) return;
  const { graph, verify, lower } = lastResult;
  if (verify && verify.ok) {
    readout.classList.remove("bad");
    const backOk = lower && lower.ok && lower.back && lower.back.verify && lower.back.verify.ok;
    readout.textContent = t(
      `${specimen.key} · verified opset ${verify.opset} · ${verify.node_count} nodes · lowered to ${lower.ggml.node_count} ggml nodes${backOk ? " · round-trip verified" : ""}`,
      `${specimen.key} · 校验通过 opset ${verify.opset} · ${verify.node_count} 个节点 · 下降为 ${lower.ggml.node_count} 个 ggml 节点${backOk ? " · 回环校验通过" : ""}`
    );
  } else {
    readout.classList.add("bad");
    readout.textContent = t(
      `${specimen.key} · refused: ${(verify && verify.error) || "unknown error"}`,
      `${specimen.key} · 已拒绝：${(verify && verify.error) || "未知错误"}`
    );
  }
}

function paintDial() {
  if (!lastResult) {
    if (readout && lastError) paintReadout();
    return;
  }
  const { graph, verify } = lastResult;
  const opset = graph.opset && graph.opset[0] ? graph.opset[0].version : 21;
  const tickIndex = Math.max(0, Math.min(17, opset - 7));
  if (hourHand) hourHand.style.transform = `rotate(${tickIndex * 20}deg)`;
  const nodes = verify && verify.ok ? verify.node_count : graph.node_count;
  if (dialNodes) dialNodes.textContent = String(nodes).padStart(2, "0");
  if (minuteHand) minuteHand.style.transform = `rotate(${210 + nodes * 15}deg)`;
  const out = graph.outputs && graph.outputs[0];
  if (dialDate) {
    dialDate.textContent = verify && verify.ok ? (DTYPES[out && out.dtype] || "f32") : "err";
  }
  paintReadout();
}

/* ————— the wire ribbon: actual protobuf bytes, sliced to scale ————— */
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
const segLabel = (key) => t(...(SEG_TEXT[key] || SEG_TEXT.other));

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

const wireRibbon = $("wire-ribbon");
const wireRule = $("wire-rule");
const wireReadout = $("wire-readout");
const wireFile = $("wire-file");
const wireSize = $("wire-size");
const wireLegend = $("wire-legend");
let wireState = { sample: "", total: 0, segments: [], preview: -1, selected: -1 };

function toggleWireSegment(index) {
  wireState.preview = -1;
  wireState.selected = wireState.selected === index ? -1 : index;
  applyWireSelection();
  paintWireReadout();
}

function applyWireSelection() {
  if (wireRibbon) {
    wireRibbon.querySelectorAll(".wseg").forEach((el, i) => {
      el.classList.toggle("is-on", i === wireState.selected);
      el.setAttribute("aria-pressed", i === wireState.selected ? "true" : "false");
    });
  }
  if (wireLegend) {
    wireLegend.querySelectorAll(".wlegend-item").forEach((el, i) => {
      el.classList.toggle("is-on", i === wireState.selected);
      el.setAttribute("aria-pressed", i === wireState.selected ? "true" : "false");
    });
  }
}

/* Labels adapt to the measured segment width: full tag, vertical label, or
   only the bar (the legend below the ribbon carries the names on phones). */
function fitWireLabels() {
  if (!wireRibbon) return;
  wireRibbon.querySelectorAll(".wseg").forEach((el) => {
    const px = el.getBoundingClientRect().width;
    const label = (el.querySelector(".wseg-tag b")?.textContent || "").trim();
    const bytes = (el.querySelector(".wseg-tag span")?.textContent || "").trim();
    const need = Math.max(label.length * 5.7, bytes.length * 5.4) + 6;
    const tiny = px < 13;
    el.classList.toggle("tiny", tiny);
    el.classList.toggle("narrow", !tiny && px < need);
  });
}
addEventListener("resize", () => {
  if (typeof requestAnimationFrame === "function") requestAnimationFrame(fitWireLabels);
});

function paintWireReadout() {
  if (!wireReadout) return;
  const { sample, total, segments, preview, selected } = wireState;
  const index = preview >= 0 ? preview : selected;
  if (segments.length === 0) return;
  if (index >= 0 && segments[index]) {
    const seg = segments[index];
    const label = segLabel(seg.key);
    const pct = total ? Math.round((seg.bytes / total) * 100) : 0;
    wireReadout.innerHTML = t(
      `<b>${esc(label)}</b> · ${seg.bytes} bytes · ${pct}% of the ${esc(sample)}.onnx wire`,
      `<b>${esc(label)}</b> · ${seg.bytes} 字节 · 占 ${esc(sample)}.onnx 线格式的 ${pct}%`
    );
    return;
  }
  wireReadout.innerHTML = t(
    `<b>${esc(sample)}.onnx</b> · ${total} bytes in ${segments.length} parts — hover or tap a part to measure it`,
    `<b>${esc(sample)}.onnx</b> · ${total} 字节，共 ${segments.length} 段——悬停或点按某一段查看占比`
  );
}

function paintWire() {
  if (!wireRibbon || !wireRule || !wireFile || !wireSize) return;
  const specimen = SPECIMENS[specimenIndex];
  wireFile.textContent = specimen.key + ".onnx";
  wireState = { sample: specimen.key, total: 0, segments: [], preview: -1, selected: -1 };
  wireRule.innerHTML = "";
  if (wireLegend) wireLegend.innerHTML = "";
  if (!lastResult || !lastResult.wire_hex) {
    wireRibbon.classList.add("is-empty");
    wireRibbon.innerHTML = "";
    wireSize.textContent = "";
    wireFile.textContent = specimen.key + ".onnx";
    wireRibbon.textContent = lastError
      ? lastError
      : t("reading the wire through the compiled library…", "正在由编译库读取线格式…");
    if (wireReadout) wireReadout.textContent = lastError || t("reading the wire…", "正在读取线格式…");
    return;
  }
  wireRibbon.classList.remove("is-empty");
  const result = lastResult;
  const total = result.wire_len;
  const segments = wireSegments(result);
  wireState = { sample: specimen.key, total, segments, preview: -1, selected: -1 };
  wireSize.textContent = t(
    `${total} bytes · ${result.graph.node_count} nodes · ${result.graph.initializers.length} weights`,
    `${total} 字节 · ${result.graph.node_count} 个节点 · ${result.graph.initializers.length} 个权重`
  );
  wireRibbon.innerHTML = "";
  if (wireLegend) wireLegend.innerHTML = "";
  segments.forEach((seg, index) => {
    const share = total ? seg.bytes / total : 0;
    const label = segLabel(seg.key);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "wseg";
    btn.dataset.key = seg.key;
    btn.setAttribute("aria-pressed", "false");
    btn.style.setProperty("--grow", String(seg.bytes));
    btn.setAttribute("aria-label", t(
      `${label} · ${seg.bytes} bytes · ${Math.round(share * 100)}% of the model`,
      `${label} · ${seg.bytes} 字节 · 占模型 ${Math.round(share * 100)}%`
    ));
    btn.innerHTML = `<span class="bar"><span class="bar-label">${esc(label)}</span></span><span class="wseg-tag"><b>${esc(label)}</b><span>${seg.bytes} B</span></span>`;
    btn.addEventListener("mouseenter", () => { wireState.preview = index; paintWireReadout(); });
    btn.addEventListener("focus", () => { wireState.preview = index; paintWireReadout(); });
    btn.addEventListener("click", () => toggleWireSegment(index));
    wireRibbon.appendChild(btn);
    if (wireLegend) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "wlegend-item";
      chip.dataset.key = seg.key;
      chip.setAttribute("aria-pressed", "false");
      chip.setAttribute("aria-label", t(
        `${label} · ${seg.bytes} bytes · ${Math.round(share * 100)}% of the model`,
        `${label} · ${seg.bytes} 字节 · 占模型 ${Math.round(share * 100)}%`
      ));
      chip.innerHTML = `<i aria-hidden="true"></i><b>${esc(label)}</b><small>${seg.bytes} B</small>`;
      chip.addEventListener("mouseenter", () => { wireState.preview = index; paintWireReadout(); });
      chip.addEventListener("focus", () => { wireState.preview = index; paintWireReadout(); });
      chip.addEventListener("click", () => toggleWireSegment(index));
      wireLegend.appendChild(chip);
    }
  });
  fitWireLabels();
  wireRibbon.onmouseleave = () => { wireState.preview = -1; paintWireReadout(); };
  wireRibbon.onfocusout = (event) => {
    if (!wireRibbon.contains(event.relatedTarget)) { wireState.preview = -1; paintWireReadout(); }
  };
  [0, 0.25, 0.5, 0.75, 1].forEach((pos, index) => {
    const tick = document.createElement("span");
    tick.className = "wtick";
    tick.style.left = (pos * 100).toFixed(2) + "%";
    tick.textContent = index === 4 ? `${total} B` : String(Math.round(total * pos));
    wireRule.appendChild(tick);
  });
  paintWireReadout();
}

/* ————— the live probe: what was read, what was wound ————— */
const probeRead = $("probe-read");
const probeWind = $("probe-wind");
const probeLive = $("probe-live");

function prow(label, value, tone) {
  const cls = tone ? ` class="${tone}"` : "";
  return `<div class="prow"><span>${esc(label)}</span><b${cls}>${esc(value)}</b></div>`;
}
function krow(name, middle, tail) {
  return `<div class="krow"><b>${esc(name)}</b><span>${esc(middle)}</span><i>${esc(tail)}</i></div>`;
}
function verdict(kind, badge, text) {
  return `<div class="probe-verdict ${kind}"><b>${esc(badge)}</b>${esc(text)}</div>`;
}

function paintProbe() {
  if (!probeRead || !probeWind) return;
  const specimen = SPECIMENS[specimenIndex];
  if (!lastResult) {
    if (probeLive) probeLive.classList.toggle("bad", Boolean(lastError));
    const msg = lastError || t("waiting for the compiled engine…", "等待编译引擎…");
    probeRead.innerHTML = verdict(lastError ? "bad" : "idle", lastError ? t("engine unavailable", "引擎不可用") : t("reading", "读取中"), msg);
    probeWind.innerHTML = verdict("idle", t("waiting", "等待"), t("for verify_model to clear the graph…", "verify_model 正在审图…"));
    return;
  }
  const result = lastResult;
  const graph = result.graph || {};
  const verify = result.verify || {};
  const lower = result.lower || {};
  if (probeLive) probeLive.classList.remove("bad");

  let read = "";
  read += prow("model", graph.name || specimen.key);
  read += prow("wire", t(`${result.wire_len} bytes · protobuf`, `${result.wire_len} 字节 · protobuf`));
  read += prow("ir_version", String(graph.ir_version));
  read += prow("opset", (graph.opset || []).map((o) => `${o.domain} ${o.version}`).join(" · "));
  read += prow("nodes", `${graph.node_count} · ${(graph.nodes || []).map((n) => n.op).join(" → ")}`);
  read += prow("inputs", (graph.inputs || []).map((v) => `${v.name} ${v.dims}`).join(" · "));
  read += prow("outputs", (graph.outputs || []).map((v) => `${v.name} ${v.dims}`).join(" · "));
  if (verify.ok) {
    read += verdict("", t("verified", "通过"), t(
      `ir ${graph.ir_version} · opset ${verify.opset} · ${verify.node_count} nodes · ${verify.shapes.length} shapes inferred`,
      `ir ${graph.ir_version} · opset ${verify.opset} · ${verify.node_count} 个节点 · 推断出 ${verify.shapes.length} 个形状`
    ));
    read += `<div class="psec">${esc(t(`inferred shapes · ${verify.shapes.length}`, `推断出的形状 · ${verify.shapes.length}`))}</div>`;
    for (const s of verify.shapes || []) {
      read += krow(s.name, shortDtype(s.dtype), s.dims);
    }
  } else {
    read += verdict("bad", t("refused", "已拒绝"), verify.error || t("unknown error", "未知错误"));
    read += `<div class="psec">${esc(t(`graph nodes · ${graph.node_count}`, `计算图节点 · ${graph.node_count}`))}</div>`;
    for (const n of graph.nodes || []) {
      read += krow(n.op, `${(n.inputs || []).join(" + ")} → ${(n.outputs || []).join(", ")}`, "");
    }
  }
  probeRead.innerHTML = read;

  let wind = "";
  if (lower.ok && lower.ggml) {
    const gg = lower.ggml;
    const back = lower.back || {};
    const model = back.model || {};
    const again = back.verify || {};
    const re = back.relowered || {};
    wind += prow("to_ggml", t(`${gg.node_count} ggml nodes`, `${gg.node_count} 个 ggml 节点`));
    wind += `<div class="psec">${esc(t("lowered graph · ggml", "下降后的图 · ggml"))}</div>`;
    for (const n of gg.nodes || []) {
      wind += krow(n.op, `${(n.src || []).join(" + ")} → ${n.dst ? n.dst.name : "?"}`, n.dst ? n.dst.shape : "");
    }
    wind += `<div class="psec">${esc(t("wound back · from_ggml", "绕回 · from_ggml"))}</div>`;
    wind += prow("verify again", again.ok ? t("verified", "通过") : t("not verified", "未通过"), again.ok ? "ok" : "bad");
    wind += prow("onnx nodes", `${model.node_count ?? "—"} · ${(model.ops || []).join(" → ")}`);
    wind += prow("wire", t(`${back.wire_len ?? "—"} bytes`, `${back.wire_len ?? "—"} 字节`));
    wind += prow("re-lower", re.ok ? `${re.node_count} · ${(re.ops || []).join(" → ")}` : (re.error || "—"), re.ok ? "ok" : "bad");
  } else {
    wind += verdict("idle", t("lowering skipped", "未下降"), t(
      "a refused model never reaches the lathe. Fix the graph and wind it again.",
      "被拒绝的模型不会上机床。先修好计算图，再上链。"
    ));
    wind += prow("to_ggml", t("not called", "未调用"));
    wind += prow("from_ggml", t("not called", "未调用"));
  }
  probeWind.innerHTML = wind;
}

function syncTabs() {
  const key = SPECIMENS[specimenIndex].key;
  document.querySelectorAll("[data-home-sample]").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.getAttribute("data-home-sample") === key ? "true" : "false");
  });
}

function paintAll() {
  paintDial();
  paintWire();
  paintProbe();
  syncTabs();
}

/* ————— loading the compiled engine ————— */
let probeFn = null;
const engineReady = import("../engine/moononnx.js")
  .then((mod) => {
    probeFn = mod.probe;
    engineLoaded = true;
    return probe();
  })
  .catch(() => {
    engineDown = true;
    lastError = t(
      "compiled engine is not built yet (docs/engine/moononnx.js)",
      "编译引擎尚未生成（docs/engine/moononnx.js）"
    );
    paintAll();
    return null;
  });

function probe() {
  if (!probeFn) return null;
  const specimen = SPECIMENS[specimenIndex];
  try {
    lastResult = JSON.parse(probeFn(specimen.key, 7, 24));
    lastError = null;
  } catch (error) {
    lastResult = null;
    lastError = String(error && error.message ? error.message : error);
  }
  paintAll();
  return lastResult;
}

function selectSpecimen(key) {
  const index = SPECIMENS.findIndex((s) => s.key === key);
  if (index < 0 || index === specimenIndex) return;
  specimenIndex = index;
  lastResult = null;
  lastError = null;
  if (!engineLoaded) {
    if (readout) {
      readout.classList.remove("bad");
      readout.textContent = t("Loading specimen " + SPECIMENS[specimenIndex].key + "…", "正在装填样品 " + SPECIMENS[specimenIndex].key + "…");
    }
    paintWire();
    paintProbe();
    syncTabs();
  }
  if (probeFn) probe();
  else if (!engineDown) engineReady.then(() => { if (probeFn) probe(); });
}

function cycleSpecimen(event) {
  if (event) event.stopPropagation();
  selectSpecimen(SPECIMENS[(specimenIndex + 1) % SPECIMENS.length].key);
}
const crown = $("crown");
if (crown) crown.addEventListener("click", cycleSpecimen);
const cycleBtn = $("cycle-sample");
if (cycleBtn) cycleBtn.addEventListener("click", cycleSpecimen);
document.querySelectorAll("[data-home-sample]").forEach((btn) => {
  btn.addEventListener("click", () => selectSpecimen(btn.getAttribute("data-home-sample")));
});

MoonSite.onLang(() => {
  paintReadout();
  setSide(showingBack);
  paintWire();
  paintProbe();
  syncTabs();
});
