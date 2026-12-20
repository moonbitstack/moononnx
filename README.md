<p align="center">
  <a href="https://moonbitstack.github.io/moononnx/">
    <img src="docs/assets/logo.svg" alt="moononnx" width="92" height="92">
  </a>
</p>

<h1 align="center">moononnx</h1>

<p align="center">
  <strong>Standard gauge for ONNX models.</strong><br>
  Read and write ONNX <code>ModelProto</code> protobuf, verify opsets and tensor shapes,
  and switch the graph across to <code>moonggml</code> — and back — without loss.
</p>

<p align="center">
  <a href="https://moonbitstack.github.io/moononnx/"><strong>Gauge</strong> · home</a>
  &nbsp;|&nbsp;
  <a href="https://moonbitstack.github.io/moononnx/guide.html"><strong>Manual</strong> · guide</a>
  &nbsp;|&nbsp;
  <a href="https://moonbitstack.github.io/moononnx/api.html"><strong>Spec</strong> · API reference</a>
  &nbsp;|&nbsp;
  <a href="https://moonbitstack.github.io/moononnx/calibre.html"><strong>Bench</strong> · live bench</a>
  &nbsp;|&nbsp;
  <a href="https://mooncakes.io/docs/moonbitstack/moononnx"><strong>mooncakes</strong> · package</a>
</p>

---

## Install

```bash
moon add moonbitstack/moononnx
```

Add the packages you call in `moon.pkg`:

<!-- nocheck -->
```moonbit
import {
  "moonbitstack/moononnx/proto",
  "moonbitstack/moononnx/verify",
  "moonbitstack/moononnx/lower",
  "moonbitstack/moonggml/tensor",
  "moonbitstack/moonggml/sched",
  "moonbitstack/moonggml/cpu",
}
```

## Quick start

Build a graph, encode it to ONNX protobuf, decode it, verify it, lower it to
`moonggml`, run it, and switch the lowered graph back to ONNX:

```moonbit
let w = @proto.TensorProto::from_f32(
  name="w",
  dims=[3L, 2L],
  data=[1.0F, 0.0F, 0.0F, 1.0F, 1.0F, -1.0F],
)
let b = @proto.TensorProto::from_f32(name="b", dims=[2L], data=[0.5F, -0.5F])
let gp : @proto.GraphProto = {
  ..@proto.GraphProto::empty(name="linear_relu"),
  node: [
    @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["mm"]),
    @proto.NodeProto::new(op_type="Add", input=["mm", "b"], output=["add"]),
    @proto.NodeProto::new(op_type="Relu", input=["add"], output=["y"]),
  ],
  initializer: [w, b],
  input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
  output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
  value_info: [
    @proto.ValueInfoProto::tensor("mm", @proto.Float, [2L, 2L]),
    @proto.ValueInfoProto::tensor("add", @proto.Float, [2L, 2L]),
  ],
}
let wire = @proto.encode_model(@proto.ModelProto::new(graph=gp))
let decoded = @proto.decode_model(wire[:])
let report = @verify.verify_model(decoded)
assert_eq(report.opset, 21L)
assert_eq(report.shapes["y"].dims, [2L, 2L])

let x = @tensor.Tensor::from_f32(
  ne=[3, 2],
  data=[1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F],
  name="x",
)
let lowered = @lower.to_ggml(decoded, runtime_inputs=Map([("x", x)]))
let sched = @sched.Sched::fresh(backends=[@cpu.cpu])
sched.compute(graph=lowered.graph)
assert_eq(lowered.outputs["y"].ne(), [2, 2])

let back = @lower.from_ggml(lowered.graph, name="roundtrip")
let roundtrip = @proto.decode_model(@proto.encode_model(back)[:])
let again = @verify.verify_model(roundtrip)
assert_eq(roundtrip.graph.unwrap().node.length(), 4)
```

## Packages

| Package | Responsibility |
|:--|:--|
| `moononnx` | Facade re-exporting the public types of `proto`, `verify` and `lower` |
| `proto` | `ModelProto` / `GraphProto` / `NodeProto` / `TensorProto` / attributes on protobuf wire |
| `verify` | Opset range, SSA order, and static dtype and shape inference |
| `lower` | `to_ggml` and `from_ggml` lowering with the open `OpLowerer` seam |
| `laws` | Formally proved invariants checked with `moon prove src/laws` |

## Gauge and interlock

- **Gauge — read and check.** `decode_model` parses standard ONNX protobuf under a
  configurable depth limit; `verify_model` audits IR version, opset bounds (7–24 by
  default), unique SSA outputs, and infers shapes and dtypes for every value.
- **Transfer and return — switch both ways.** `to_ggml` lowers a verified model into a
  `moonggml` graph for CPU, WebGPU or WebNN execution; `from_ggml` exports a `moonggml`
  graph as an ONNX `ModelProto`. Custom ONNX domains extend lowering through
  `OpLowerer`.

## Operators

`MatMul`, `Gemm` (with `alpha`, `beta`, `transA`, `transB`), `Add`, `Sub`, `Mul`, `Div`,
`Relu`, `Exp`, `Log`, `Tanh`, `Neg`, `Sqrt`, `Gelu`, `Silu`, `Softmax`,
`LayerNormalization`, `RmsNormalization`, `Transpose`, `Reshape`, `ReduceSum`, `ArgMax`,
`Gather`, `Identity`.

## Specification

| Property | Value |
|:--|:--|
| Format | ONNX `ModelProto` (protobuf wire) |
| IR version | 3 and newer |
| Opset window | 7–24 |
| Tensor dtypes | 17 ONNX `TensorProto.DataType` codes |
| Targets | `wasm`, `wasm-gc`, `js`, `native` |
| Licence | Apache-2.0 |

## Companions

moononnx is the standard gauge; [moonggml](https://moonbitstack.github.io/moonggml/) is
the silicon wafer it switches to, and [moongguf](https://moonbitstack.github.io/moongguf/)
is the specimen sheet that stores GGUF files. The three share one page grammar — eyebrow,
plate, ribbon, numbered sections — each in its own material: ivory enamel, blackened
steel, brass and ruby signal lamps on the
[home page](https://moonbitstack.github.io/moononnx/), silicon and oxide on the wafer,
paper and ink on the specimen sheet. The home page works one interlocking signal box:
pull a lever, and the route either clears or locks with the library's own verdict.

## Conformance

Automated verification runs across `ubuntu-26.04`, `macos-26`, and `windows-2025` for all four targets, alongside a parallel `conformance` workflow covering `moon prove src/laws` formal invariants and ONNX round-trip checks.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
