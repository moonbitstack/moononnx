# moononnx

Bidirectional ONNX `ModelProto` protobuf codec, Opset and shape verifier, and lossless lowering to/from `moonggml` graphs for MoonBit.

## Install

```bash
moon add moonbitstack/moononnx
```

## Quick start

```mbt
let w = @proto.TensorProto::from_f32(
  name="w",
  dims=[3L, 2L],
  data=[1.0F, 0.0F, 0.0F, 1.0F, 1.0F, -1.0F],
)
let gp : @proto.GraphProto = {
  ..@proto.GraphProto::empty(name="demo"),
  node: [
    @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["mm"]),
    @proto.NodeProto::new(op_type="Relu", input=["mm"], output=["y"]),
  ],
  initializer: [w],
  input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
  output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
}
let wire = @proto.encode_model(@proto.ModelProto::new(graph=gp))
let decoded = @proto.decode_model(wire[:])
let report = @verify.verify_model(decoded)
assert_eq(report.node_count, 2)

let x = @tensor.Tensor::from_f32(
  ne=[3, 2],
  data=[1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F],
  name="x",
)
let lowered = @lower.to_ggml(decoded, runtime_inputs=Map([("x", x)]))
assert_eq(lowered.outputs["y"].ne(), [2, 2])
```

## Packages

| Package | Responsibility |
|:--|:--|
| `moononnx` | Facade re-exporting `proto`, `verify`, and `lower` |
| `proto` | `ModelProto` / `GraphProto` / `NodeProto` / `TensorProto` wire codec (`moonproto/wire`) |
| `verify` | Opset range validation, SSA order checks, and static shape/dtype inference |
| `lower` | Bidirectional `to_ggml` / `from_ggml` lowering with open `OpLowerer` custom seam |
| `laws` | Formally proved invariants (`moon prove src/laws`) |

## Conformance

- ONNX protobuf IR, operator set validation, and graph laws proved in `src/laws` (`moon prove src/laws`) and checked against `scripts/gen_ort_corpus.py`.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
