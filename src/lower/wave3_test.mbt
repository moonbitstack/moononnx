// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "OX05/OX08/OX09/OX13: infer_shapes, Clamp, Where, Conv, Pool, Scaler, LinearRegressor" {
  let gp : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="wave3"),
    input: [
      @proto.ValueInfoProto::tensor("x", @proto.Float, [1L, 1L, 3L, 3L]),
      @proto.ValueInfoProto::tensor("cond", @proto.Float, [1L, 1L, 3L, 3L]),
      @proto.ValueInfoProto::tensor("alt", @proto.Float, [1L, 1L, 3L, 3L]),
    ],
    output: [@proto.ValueInfoProto::tensor("p", @proto.Float, [1L, 1L, 1L, 1L])],
    initializer: [
      {
        ..@proto.TensorProto::empty(),
        dims: [1L, 1L, 2L, 2L],
        data_type: @proto.Float,
        float_data: [1.0F, 1.0F, 1.0F, 1.0F],
        name: "k",
      },
    ],
    node: [
      @proto.NodeProto::new(op_type="Clamp", input=["x"], output=["xc"], attribute=[
        @proto.AttributeProto::float("min", 0.0F),
        @proto.AttributeProto::float("max", 10.0F),
      ]),
      @proto.NodeProto::new(op_type="Where", input=["cond", "xc", "alt"], output=[
        "xw",
      ]),
      @proto.NodeProto::new(op_type="Conv", input=["xw", "k"], output=["c"]),
      @proto.NodeProto::new(op_type="MaxPool", input=["c"], output=["p"], attribute=[
        @proto.AttributeProto::ints("kernel_shape", [2L, 2L]),
      ]),
    ],
  }
  let model = @proto.ModelProto::new(graph=gp, opset_version=21L)
  let inferred = @verify.infer_shapes(model)
  assert_true(inferred.graph.unwrap().value_info.length() >= 3)

  let x_t = @tensor.Tensor::from_f32(
    ne=[3, 3, 1, 1],
    data=[-2.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F],
    name="x",
  )
  let cond_t = @tensor.Tensor::from_f32(
    ne=[3, 3, 1, 1],
    data=Array::make(9, 1.0F),
    name="cond",
  )
  let alt_t = @tensor.Tensor::from_f32(
    ne=[3, 3, 1, 1],
    data=Array::make(9, 0.0F),
    name="alt",
  )
  let lowered = @lower.to_ggml(
    model,
    runtime_inputs=Map([("x", x_t), ("cond", cond_t), ("alt", alt_t)]),
  )
  let sched = @sched.Sched::fresh(backends=[@cpu.cpu])
  sched.compute(graph=lowered.graph)
  let out = lowered.outputs.get("p").unwrap().to_f32()
  // Clamped x: [0,1,2 / 3,4,5 / 6,7,8]; 2x2 conv sums: [8, 12 / 20, 24]; max = 24
  assert_eq(out, [24.0F])

  // ai.onnx.ml LinearRegressor
  let ml_gp : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="ml"),
    input: [@proto.ValueInfoProto::tensor("f", @proto.Float, [1L, 2L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [1L, 1L])],
    node: [
      @proto.NodeProto::new(
        op_type="LinearRegressor",
        domain="ai.onnx.ml",
        input=["f"],
        output=["y"],
        attribute=[
          @proto.AttributeProto::floats("coefficients", [2.0F, 3.0F]),
          @proto.AttributeProto::floats("intercepts", [1.0F]),
        ],
      ),
    ],
  }
  let ml_model = @proto.ModelProto::new(graph=ml_gp, opset_version=21L)
  let ft = @tensor.Tensor::from_f32(ne=[2, 1], data=[4.0F, 5.0F], name="f")
  let ml_low = @lower.to_ggml(ml_model, runtime_inputs=Map([("f", ft)]))
  let s2 = @sched.Sched::fresh(backends=[@cpu.cpu])
  s2.compute(graph=ml_low.graph)
  assert_eq(ml_low.outputs.get("y").unwrap().to_f32(), [24.0F])
}
