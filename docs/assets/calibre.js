/* Calibre bench: every number comes from probe() in the compiled moononnx
   library. This file only renders the returned JSON. */
const $ = (id) => document.getElementById(id);
const T = (en, zh) => MoonSite.t(en, zh);
const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  sample: "linear_relu",
  min: 7,
  max: 24,
  data: null,
  error: null,
  engineError: null,
  ready: false,
};

let probe = null;
try {
  const engine = await import("../engine/moononnx.js");
  probe = engine.probe;
} catch (error) {
  state.engineError = error && error.message ? error.message : String(error);
}

const minInput = $("min-opset");
const maxInput = $("max-opset");
const minOut = $("min-opset-out");
const maxOut = $("max-opset-out");

function paintRange(input) {
  const low = Number(input.min);
  const high = Number(input.max);
  const value = Number(input.value);
  const pct = ((value - low) / (high - low)) * 100;
  input.style.setProperty("--p", `${pct}%`);
  input.setAttribute("aria-valuetext", String(value));
}
function paintRanges() {
  minInput.value = String(state.min);
  maxInput.value = String(state.max);
  minOut.textContent = String(state.min);
  maxOut.textContent = String(state.max);
  paintRange(minInput);
  paintRange(maxInput);
}

document.querySelectorAll("[data-sample]").forEach((button) => {
  button.addEventListener("click", () => {
    state.sample = button.getAttribute("data-sample");
    document.querySelectorAll("[data-sample]").forEach((other) => {
      other.setAttribute("aria-pressed", other === button ? "true" : "false");
    });
    run();
  });
});
minInput.addEventListener("input", () => {
  state.min = Number(minInput.value);
  if (state.min > state.max) state.max = state.min;
  paintRanges();
  run();
});
maxInput.addEventListener("input", () => {
  state.max = Number(maxInput.value);
  if (state.max < state.min) state.min = state.max;
  paintRanges();
  run();
});

/* ————— small DOM helpers ————— */
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}
function setStatus(id, kind, tag, message) {
  const box = $(id);
  box.className = "status-banner" + (kind ? " " + kind : "");
  const label = element("b", null, tag);
  const text = element("span", null, message);
  box.replaceChildren(label, text);
}
function fillBody(id, rows, emptyText) {
  const body = $(id);
  if (!rows.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.setAttribute("colspan", "3");
    td.textContent = emptyText;
    tr.appendChild(td);
    body.replaceChildren(tr);
    return;
  }
  const frag = document.createDocumentFragment();
  rows.forEach((cells) => {
    const tr = document.createElement("tr");
    cells.forEach(([text, className]) => {
      const td = element("td", className || "", text);
      tr.appendChild(td);
    });
    frag.appendChild(tr);
  });
  body.replaceChildren(frag);
}
function setChips(id, items) {
  const box = $(id);
  const frag = document.createDocumentFragment();
  items.forEach(({ label, value, tone }) => {
    const chip = element("span", "chip" + (tone ? " " + tone : ""));
    if (label) chip.appendChild(element("b", null, label));
    chip.appendChild(document.createTextNode(value));
    frag.appendChild(chip);
  });
  box.replaceChildren(frag);
}
function svgEl(tag, attrs, text) {
  const node = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, String(value)));
  if (text != null) node.textContent = text;
  return node;
}
function shapeText(dims) {
  const parts = [...dims].reverse();
  return "[" + parts.join(", ") + "]";
}

/* ————— topology drawing from the decoded graph ————— */
let topoCompact = null;

function renderTopology(graph, verify) {
  const box = $("topo");
  const nodes = graph.nodes;
  /* On a phone column the 564-unit drawing would need a sideways scroll;
     redraw it with tighter plates so the whole route stays in view. */
  const compact = box.clientWidth > 0 && box.clientWidth < 470;
  topoCompact = compact;
  const boxW = compact ? 82 : 128, boxH = compact ? 48 : 54;
  const colW = boxW + (compact ? 12 : 36);
  const startX = compact ? 8 : 22, baseY = compact ? 58 : 64;
  const lead = compact ? 10 : 24, textGap = compact ? 8 : 10;
  const lastIndex = nodes.length - 1;
  const outX = lastIndex >= 0 ? startX + lastIndex * colW + boxW : startX;
  const width = compact
    ? outX + lead + 4 + textGap + 46
    : Math.max(470, startX * 2 + nodes.length * colW + 28);
  const height = compact ? 126 : 152;
  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": T("Decoded ONNX graph topology", "解码得到的 ONNX 计算图拓扑"),
  });
  const producer = new Map();
  nodes.forEach((node, index) => node.outputs.forEach((name) => producer.set(name, index)));
  const shapeOf = new Map();
  if (verify && verify.ok) verify.shapes.forEach((entry) => shapeOf.set(entry.name, entry.dims));
  const nodeX = (index) => startX + index * colW;

  /* external sources: graph inputs and initializers that no node produces */
  const externalSources = new Map();
  const addExternal = (name, label) => {
    if (!producer.has(name)) externalSources.set(name, label);
  };
  graph.inputs.forEach((input) => addExternal(input.name, `${input.name} ${input.dims}`));
  graph.initializers.forEach((init) => addExternal(init.name, `${init.name} ${init.dims}`));

  const consumers = new Map();
  nodes.forEach((node, index) => {
    node.inputs.forEach((name) => {
      if (producer.has(name)) {
        const from = producer.get(name);
        if (!consumers.has(index)) consumers.set(index, []);
        consumers.get(index).push({ from, name });
      }
    });
  });

  /* edges between nodes */
  for (const [to, incoming] of consumers) {
    incoming.forEach(({ from }) => {
      const x1 = nodeX(from) + boxW;
      const y1 = baseY + boxH / 2;
      const x2 = nodeX(to);
      const y2 = baseY + boxH / 2;
      const mid = (x1 + x2) / 2;
      svg.appendChild(svgEl("path", {
        class: "topo-edge",
        d: `M ${x1} ${y1} C ${mid} ${y1}, ${mid} ${y2}, ${x2} ${y2}`,
      }));
    });
  }

  /* external feeds into each node, fanned above the box */
  const feedGap = compact ? 24 : 34;
  nodes.forEach((node, index) => {
    const feeds = node.inputs.filter((name) => !producer.has(name) && externalSources.has(name));
    feeds.forEach((name, k) => {
      const cx = nodeX(index) + boxW / 2 + (k - (feeds.length - 1) / 2) * feedGap;
      svg.appendChild(svgEl("path", { class: "topo-edge", d: `M ${cx} 32 V ${baseY}` }));
      svg.appendChild(svgEl("text", { x: cx, y: 24, "text-anchor": "middle", class: "topo-io" }, name));
      const info = externalSources.get(name);
      const dims = info.slice(name.length).trim();
      if (dims) svg.appendChild(svgEl("text", { x: cx, y: 14, "text-anchor": "middle", class: "topo-edge-label" }, dims));
    });
  });

  /* node plates */
  nodes.forEach((node, index) => {
    const x = nodeX(index);
    const group = svgEl("g", { class: "topo-node" });
    group.appendChild(svgEl("rect", { x, y: baseY, width: boxW, height: boxH, rx: 1 }));
    group.appendChild(svgEl("text", { x: x + boxW / 2, y: baseY + (compact ? 21 : 23), "text-anchor": "middle", class: "op" }, node.op));
    const out = node.outputs[0] || "";
    const dims = shapeOf.get(out) || "";
    group.appendChild(svgEl("text", { x: x + boxW / 2, y: baseY + (compact ? 36 : 39), "text-anchor": "middle", class: "sub" }, `${out}${dims ? " " + dims : ""}`));
    svg.appendChild(group);
  });

  /* output terminal */
  if (lastIndex >= 0) {
    const outName = graph.outputs[0] ? graph.outputs[0].name : "";
    const outDims = graph.outputs[0] ? graph.outputs[0].dims : "";
    svg.appendChild(svgEl("path", { class: "topo-edge", d: `M ${outX} ${baseY + boxH / 2} H ${outX + lead}` }));
    svg.appendChild(svgEl("circle", { cx: outX + lead + 4, cy: baseY + boxH / 2, r: 3.2, fill: "var(--gold)" }));
    svg.appendChild(svgEl("text", { x: outX + lead + 4 + textGap, y: baseY + boxH / 2 - 6, class: "topo-io" }, outName));
    svg.appendChild(svgEl("text", { x: outX + lead + 4 + textGap, y: baseY + boxH / 2 + 9, class: "topo-edge-label" }, outDims));
  }
  box.replaceChildren(svg);
}

addEventListener("resize", () => {
  if (!state.data || !state.data.ok) return;
  const box = $("topo");
  const compactNow = box.clientWidth > 0 && box.clientWidth < 470;
  if (compactNow !== topoCompact) renderTopology(state.data.graph, state.data.verify);
});

/* ————— JSON log with light syntax colouring ————— */
function paintJson(value) {
  const pre = $("log-json");
  if (value == null) {
    pre.textContent = T("No response yet.", "尚无回执。");
    return;
  }
  const text = JSON.stringify(value, null, 2)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(?:\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g, (match) => {
      let cls = "n";
      if (/^"/.test(match)) cls = /:$/.test(match) ? "k" : "s";
      else if (/^(true|false|null)$/.test(match)) cls = "b";
      return `<span class="${cls}">${match}</span>`;
    });
  pre.innerHTML = text;
}

/* ————— render the probe response ————— */
function render() {
  const engine = $("engine-state");
  if (state.engineError) {
    engine.className = "engine-state bad";
    engine.replaceChildren(element("i"), element("span", null, T("Compiled engine unavailable", "编译引擎不可用")));
    setStatus("graph-status", "bad", T("Engine", "引擎"), state.engineError);
    paintJson(null);
    return;
  }
  if (state.error) {
    engine.className = "engine-state bad";
    engine.replaceChildren(element("i"), element("span", null, T("Probe failed", "探针失败")));
    setStatus("graph-status", "bad", T("Error", "错误"), state.error);
    paintJson(null);
    return;
  }
  const data = state.data;
  if (!data) return;
  engine.className = "engine-state ok";
  engine.replaceChildren(element("i"), element("span", null, T("Compiled engine · live", "编译引擎 · 运行中")));

  if (!data.ok) {
    setStatus("graph-status", "bad", T("Decode refused", "解码拒绝"), data.reason || "unknown reason");
    paintJson(data);
    return;
  }

  const graph = data.graph;
  const verify = data.verify;
  const lower = data.lower;

  /* 01 dial side */
  $("graph-meta").textContent = T(`${graph.node_count} nodes · ${data.wire_len} bytes`, `${graph.node_count} 个节点 · ${data.wire_len} 字节`);
  const opset = graph.opset && graph.opset[0] ? graph.opset[0].version : "?";
  setStatus(
    "graph-status", "good", T("Decoded", "已解码"),
    T(
      `ModelProto · IR v${graph.ir_version} · opset ${opset} · ${data.wire_len} wire bytes · producer “${graph.producer || "—"}”`,
      `ModelProto · IR v${graph.ir_version} · opset ${opset} · 线格式 ${data.wire_len} 字节 · 生产方 “${graph.producer || "—"}”`
    )
  );
  renderTopology(graph, verify);
  const graphChips = [];
  graph.inputs.forEach((input) => graphChips.push({ label: T("input", "输入"), value: `${input.name} ${input.dims}` }));
  graph.initializers.forEach((init) => graphChips.push({ label: T("init", "初始化"), value: `${init.name} ${init.dims}` }));
  graphChips.push({ label: T("output", "输出"), value: `${graph.outputs[0].name} ${graph.outputs[0].dims}` });
  graphChips.push({ label: T("graph", "图"), value: graph.name });
  setChips("graph-chips", graphChips);

  /* 02 escapement */
  if (verify.ok) {
    $("verify-meta").textContent = `ok · opset ${verify.opset}`;
    setStatus(
      "verify-status", "good", T("Verified", "校验通过"),
      T(
        `opset ${verify.opset} inside [${state.min}, ${state.max}] · ${verify.node_count} nodes · ${verify.shapes.length} values inferred`,
        `opset ${verify.opset} 位于 [${state.min}, ${state.max}] · ${verify.node_count} 个节点 · 推断出 ${verify.shapes.length} 个值`
      )
    );
    const rows = [...verify.shapes]
      .sort((a, b) => a.name.localeCompare(b.name))
      .map((entry) => [[entry.name, "op"], [entry.dtype], [entry.dims]]);
    fillBody("shapes-body", rows, "");
  } else {
    $("verify-meta").textContent = T("refused", "已拒绝");
    setStatus("verify-status", "bad", T("Refused", "已拒绝"), verify.error || "unknown error");
    fillBody("shapes-body", [], T("No shapes were inferred for this specimen.", "该样品未推断出任何形状。"));
  }

  /* 03 caseback */
  if (lower.skipped) {
    $("lower-meta").textContent = T("skipped", "跳过");
    setStatus("lower-status", "idle", T("Not lowered", "未下降"), T("to_ggml runs only on a model that passes verification.", "to_ggml 只对通过校验的模型执行。"));
    fillBody("ggml-body", [], T("Lowering skipped after refusal.", "校验拒绝后跳过下降。"));
    setChips("ggml-chips", []);
  } else if (!lower.ok) {
    $("lower-meta").textContent = T("refused", "已拒绝");
    setStatus("lower-status", "bad", T("to_ggml refused", "to_ggml 已拒绝"), lower.error || "unknown error");
    fillBody("ggml-body", [], T("The graph could not be lowered.", "该计算图无法下降。"));
    setChips("ggml-chips", []);
  } else {
    const ggml = lower.ggml;
    $("lower-meta").textContent = `${ggml.node_count} ggml ${T("nodes", "个节点")}`;
    setStatus(
      "lower-status", "good", T("Lowered", "已下降"),
      T(
        `${ggml.node_count} moonggml nodes built by to_ggml · ${ggml.named_outputs.length} named output(s)`,
        `to_ggml 构建了 ${ggml.node_count} 个 moonggml 节点 · ${ggml.named_outputs.length} 个具名输出`
      )
    );
    const rows = ggml.nodes.map((node) => [
      [node.op, "op"],
      [`${node.src.join(" + ")} → ${node.dst.name}`],
      [`${node.dst.shape} ${node.dst.dtype}`],
    ]);
    fillBody("ggml-body", rows, "");
    const chips = [];
    ggml.named_inputs.forEach((input) => chips.push({ label: T("in", "入"), value: `${input.name} ${input.shape} ${input.dtype}` }));
    ggml.named_outputs.forEach((output) => chips.push({ label: T("out", "出"), value: `${output.name} ${output.shape} ${output.dtype}` }));
    setChips("ggml-chips", chips);
  }

  /* 04 turn it over */
  if (lower.skipped) {
    $("back-meta").textContent = "—";
    setStatus("back-status", "idle", T("Waiting", "等待"), T("A verified lowering is needed before from_ggml can run.", "需要先通过校验并完成下降，from_ggml 才能运行。"));
    fillBody("back-body", [], T("No round-trip yet.", "尚无回环结果。"));
    setChips("back-chips", []);
  } else if (!lower.ok) {
    $("back-meta").textContent = "—";
    setStatus("back-status", "idle", T("Waiting", "等待"), T("Lowering did not produce a graph to export.", "下降没有产出可导出的计算图。"));
    fillBody("back-body", [], T("No round-trip yet.", "尚无回环结果。"));
    setChips("back-chips", []);
  } else if (!lower.back || lower.back.ok === false) {
    const back = lower.back || {};
    $("back-meta").textContent = T("refused", "已拒绝");
    setStatus("back-status", "bad", T("from_ggml refused", "from_ggml 已拒绝"), back.error || "unknown error");
    fillBody("back-body", [], T("The lowered graph could not be exported.", "下降后的计算图无法导出。"));
    setChips("back-chips", []);
  } else {
    const back = lower.back;
    const model = back.model;
    const backVerify = back.verify || { ok: false, error: "missing verify result" };
    const backOk = backVerify.ok;
    $("back-meta").textContent = T(`${model.node_count} ONNX nodes · ${back.wire_len} bytes`, `${model.node_count} 个 ONNX 节点 · ${back.wire_len} 字节`);
    if (backOk) {
      setStatus(
        "back-status", "good", T("Exported & verified", "已导出并校验"),
        T(
          `from_ggml → ${model.name} · IR v${model.ir_version} · opset ${model.opset[0].version} · ${back.wire_len} wire bytes · re-lowered to ${back.relowered.node_count} ggml nodes`,
          `from_ggml → ${model.name} · IR v${model.ir_version} · opset ${model.opset[0].version} · 线格式 ${back.wire_len} 字节 · 再次下降得 ${back.relowered.node_count} 个 ggml 节点`
        )
      );
    } else {
      setStatus("back-status", "bad", T("Exported, verification refused", "已导出但校验拒绝"), backVerify.error || "unknown error");
    }
    const rows = model.nodes.map((node) => {
      const attrs = node.attrs && node.attrs.length ? node.attrs.map((a) => `${a.name}=${a.value}`).join(", ") : "—";
      return [[node.op, "op"], [`${node.inputs.join(", ")} → ${node.outputs.join(", ")}`], [attrs]];
    });
    fillBody("back-body", rows, "");
    const chips = [];
    chips.push({ label: T("verify", "校验"), value: backOk ? T("passed", "通过") : T("refused", "拒绝"), tone: backOk ? "good" : "bad" });
    const originalOut = graph.outputs[0];
    const backOut = model.outputs[0];
    const same = backOk && originalOut && backOut && originalOut.dims === backOut.dims && originalOut.dtype === backOut.dtype;
    chips.push({
      label: T("output", "输出"),
      value: `${originalOut.name} ${originalOut.dims} → ${backOut.name} ${backOut.dims}`,
      tone: same ? "good" : "bad",
    });
    chips.push({ label: T("re-lowered", "再下降"), value: back.relowered.ok ? `${back.relowered.node_count} ggml · ${back.relowered.ops.join(", ")}` : T("refused", "拒绝"), tone: back.relowered.ok ? "good" : "bad" });
    chips.push({ label: T("props", "属性"), value: model.ops.join(" · ") });
    setChips("back-chips", chips);
  }

  paintJson(data);
}

function run() {
  if (!probe) {
    render();
    return;
  }
  try {
    const raw = probe(state.sample, state.min, state.max);
    state.data = JSON.parse(raw);
    state.error = null;
  } catch (error) {
    state.data = null;
    state.error = error && error.message ? error.message : String(error);
  }
  render();
}

paintRanges();
run();
MoonSite.onLang(() => {
  render();
  if (state.engineError) {
    $("engine-state").querySelector("span").textContent = T("Compiled engine unavailable", "编译引擎不可用");
  }
});
