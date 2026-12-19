/* Home: the two-faced watch. The dial reports what the compiled library says
   about one specimen; the caseback shows the silicon-escapement movement. */
const SVG_NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);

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
      ? MoonSite.t("Caseback · moonggml movement · to_ggml / from_ggml", "底盖侧 · moonggml 机芯 · to_ggml / from_ggml")
      : MoonSite.t("Dial side · ONNX ModelProto · decoded and verified", "表盘侧 · ONNX ModelProto · 已解码并校验");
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

/* ————— real probe: sample specimens through the compiled library ————— */
const SPECIMENS = [
  { key: "linear_relu", note: ["MatMul → Add → Relu", "MatMul → Add → Relu"] },
  { key: "gemm_softmax", note: ["Gemm → Softmax", "Gemm → Softmax"] },
  { key: "matmul_tanh_transpose", note: ["MatMul → Tanh → Transpose", "MatMul → Tanh → Transpose"] },
  { key: "bad_matmul", note: ["refused: inner dimension", "拒绝：内维不匹配"] },
];
let specimenIndex = 0;
let lastResult = null;
let lastError = null;
const readout = $("watch-readout");
const hourHand = $("hour-hand");
const minuteHand = $("minute-hand");
const dialNodes = $("dial-nodes");
const dialDate = $("dial-date");

const DTYPES = { FLOAT: "f32", DOUBLE: "f64", FLOAT16: "f16", BFLOAT16: "bf16", INT32: "i32", INT64: "i64", INT8: "i8", UINT8: "u8", BOOL: "bool" };

function paintReadout() {
  if (!readout) return;
  const specimen = SPECIMENS[specimenIndex];
  if (lastError) {
    readout.classList.add("bad");
    readout.textContent = MoonSite.t("Specimen ", "样品 ") + specimen.key + " · " + lastError;
    return;
  }
  if (!lastResult) return;
  const { graph, verify, lower } = lastResult;
  if (verify && verify.ok) {
    readout.classList.remove("bad");
    const backOk = lower && lower.ok && lower.back && lower.back.verify && lower.back.verify.ok;
    const text = MoonSite.t(
      `${specimen.key} · verified opset ${verify.opset} · ${verify.node_count} nodes · lowered to ${lower.ggml.node_count} ggml nodes${backOk ? " · round-trip verified" : ""}`,
      `${specimen.key} · 校验通过 opset ${verify.opset} · ${verify.node_count} 个节点 · 下降为 ${lower.ggml.node_count} 个 ggml 节点${backOk ? " · 回环校验通过" : ""}`
    );
    readout.textContent = text;
  } else {
    readout.classList.add("bad");
    readout.textContent = MoonSite.t(
      `${specimen.key} · refused: ${(verify && verify.error) || "unknown error"}`,
      `${specimen.key} · 已拒绝：${(verify && verify.error) || "未知错误"}`
    );
  }
}

function paintDial() {
  const specimen = SPECIMENS[specimenIndex];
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

let probeFn = null;
const engineReady = import("../engine/moononnx.js")
  .then((mod) => {
    probeFn = mod.probe;
    return probe();
  })
  .catch(() => {
    lastError = MoonSite.t(
      "compiled engine is not built yet (docs/engine/moononnx.js)",
      "编译引擎尚未生成（docs/engine/moononnx.js）"
    );
    paintReadout();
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
  paintDial();
  return lastResult;
}

function cycleSpecimen(event) {
  if (event) event.stopPropagation();
  specimenIndex = (specimenIndex + 1) % SPECIMENS.length;
  lastResult = null;
  lastError = null;
  if (readout && !probeFn) {
    readout.classList.remove("bad");
    readout.textContent = MoonSite.t("Loading specimen " + SPECIMENS[specimenIndex].key + "…", "正在装填样品 " + SPECIMENS[specimenIndex].key + "…");
  }
  if (probeFn) probe();
  else engineReady.then(() => { if (probeFn) probe(); });
}
const crown = $("crown");
if (crown) crown.addEventListener("click", cycleSpecimen);
const cycleBtn = $("cycle-sample");
if (cycleBtn) cycleBtn.addEventListener("click", cycleSpecimen);

MoonSite.onLang(() => {
  paintReadout();
  setSide(showingBack);
});
