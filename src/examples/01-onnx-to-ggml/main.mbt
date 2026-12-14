// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
#coverage.skip
fn main raise {
  let w = @proto.TensorProto::from_f32(name="w", dims=[3L, 2L], data=[
    1.0F,
    0.0F,
    0.0F,
    1.0F,
    1.0F,
    -1.0F,
  ])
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
  }
  let model = @proto.ModelProto::new(graph=gp)
  let wire = @proto.encode_model(model)
  let decoded = @proto.decode_model(wire[:])
  let report = @verify.verify_model(decoded)
  println("verified opset=\{report.opset} nodes=\{report.node_count}")

  let x = @tensor.Tensor::from_f32(
    ne=[3, 2],
    data=[1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F],
    name="x",
  )
  let lowered = @lower.to_ggml(decoded, runtime_inputs=Map([("x", x)]))
  let cpu : &@backend.Backend = @cpu.cpu
  let sched = @sched.Sched::fresh(backends=[cpu])
  sched.compute(graph=lowered.graph)
  let out_len = lowered.outputs["y"].to_f32().length()
  println("output: \{out_len} floats")
}
