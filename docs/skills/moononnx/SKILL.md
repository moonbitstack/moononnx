---
name: moononnx
description: "Bidirectional ONNX ModelProto protobuf codec, Opset/shape verifier, and lossless lowering to/from moonggml computation graphs for MoonBit. Use when loading .onnx model bytes, verifying ONNX opsets and tensor shapes, lowering ONNX graphs to moonggml for CPU/WebGPU/WebNN execution, or exporting moonggml graphs to ONNX."
---

# moononnx

Decode, verify, and lower standard ONNX models to `moonggml` graphs (and export back via `from_ggml`).

```bash
moon add moonbitstack/moononnx
```

## Decode, verify, and lower to moonggml

```mbt
let w = @proto.TensorProto::from_f32(
  name="w",
  dims=[2L, 2L],
  data=[1.0F, 0.0F, 0.0F, 1.0F],
)
let gp : @proto.GraphProto = {
  ..@proto.GraphProto::empty(name="id"),
  node: [@proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["y"])],
  initializer: [w],
  input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [1L, 2L])],
  output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [1L, 2L])],
}
let model = @proto.decode_model(@proto.encode_model(@proto.ModelProto::new(graph=gp))[:])
let report = @verify.verify_model(model)
assert_eq(report.opset, 21L)
let lowered = @lower.to_ggml(model)
assert_eq(lowered.graph.len(), 2)
```

## Custom operator lowering

Implement `@lower.OpLowerer` (`supports` and `lower`) and pass `[my_lowerer]` to `@lower.to_ggml(..., custom=...)` to handle custom ONNX domains without modifying `moononnx`.
