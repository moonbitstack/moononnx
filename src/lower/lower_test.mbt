// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
priv struct CustomScale {}

///|
impl @lower.OpLowerer for CustomScale with fn supports(_self, op_type, domain) {
  op_type == "DoubleScale" && domain == "custom.test"
}

///|
impl @lower.OpLowerer for CustomScale with fn lower(_self, _node, inputs, ctx) {
  let y = ctx.scale(inputs[0], scale=2.0F) catch {
    e => raise @proto.Refused(Show::to_string(e))
  }
  [y]
}

///|
test "custom OpLowerer and bidirectional from_ggml export roundtrip" {
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="custom"),
    node: [
      @proto.NodeProto::new(
        op_type="DoubleScale",
        input=["x"],
        output=["y"],
        domain="custom.test",
      ),
    ],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 2L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
  }
  let x = @tensor.Tensor::from_f32(
    ne=[2, 2],
    data=[1.0F, 2.0F, 3.0F, 4.0F],
    name="x",
  )
  let lowered = @lower.to_ggml(
    @proto.ModelProto::new(graph~),
    runtime_inputs=Map([("x", x)]),
    custom=[CustomScale::{ }],
  )
  let sched = @sched.Sched::fresh(backends=[@cpu.cpu])
  sched.compute(graph=lowered.graph)
  assert_eq(lowered.outputs["y"].to_f32(), [2.0F, 4.0F, 6.0F, 8.0F])

  // Bidirectional export: build a moonggml graph -> from_ggml -> encode -> decode -> verify
  let ctx = @graph.Ctx::new()
  let gx = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 2], data=Array::make(6, 1.0F), name="gx"),
  )
  let gw = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 4], data=Array::make(12, 0.5F), name="gw"),
  )
  let _ = ctx.output(ctx.relu(ctx.mul_mat(gw, gx)))
  let exported = @lower.from_ggml(ctx.graph(), name="exported")
  let wire = @proto.encode_model(exported)
  let decoded = @proto.decode_model(wire[:])
  let report = @verify.verify_model(decoded)
  assert_eq(report.node_count, 2)
  let out_name = decoded.graph.unwrap().output[0].name
  assert_eq(report.shapes[out_name].dims, [2L, 4L])
}
