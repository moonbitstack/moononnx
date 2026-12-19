// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "Gemm with transB and bias lowers, executes and exports back to ONNX" {
  let weight = @proto.TensorProto::from_f32(name="weight", dims=[2L, 3L], data=[
    1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,
  ])
  let bias = @proto.TensorProto::from_f32(name="bias", dims=[2L], data=[
    0.5F,
    -0.5F,
  ])
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="gemm_bias"),
    node: [
      @proto.NodeProto::new(
        op_type="Gemm",
        input=["x", "weight", "bias"],
        output=["y"],
        attribute=[
          @proto.AttributeProto::int("transB", 1L),
          @proto.AttributeProto::float("alpha", 1.0F),
          @proto.AttributeProto::float("beta", 1.0F),
        ],
      ),
    ],
    initializer: [weight, bias],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
  }
  let model = @proto.ModelProto::new(graph~)
  let x = @tensor.Tensor::from_f32(
    ne=[3, 2],
    data=[1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F],
    name="x",
  )
  let lowered = @lower.to_ggml(model, runtime_inputs=Map([("x", x)]))
  assert_eq(lowered.graph.len(), 2)
  let sched = @sched.Sched::fresh(backends=[@cpu.cpu])
  sched.compute(graph=lowered.graph)
  assert_eq(lowered.outputs["y"].to_f32(), [1.5F, 1.5F, 4.5F, 4.5F])

  let exported = @lower.from_ggml(lowered.graph, name="gemm_back")
  let wire = @proto.encode_model(exported)
  let decoded = @proto.decode_model(wire[:])
  let report = @verify.verify_model(decoded)
  let back_graph = decoded.graph.unwrap()
  assert_eq(back_graph.node.length(), 2)
  assert_eq(back_graph.node[0].op_type, "Gemm")
  let out_name = back_graph.output[0].name
  assert_eq(report.shapes[out_name].dims, [2L, 2L])
}

///|
test "to_ggml refuses unsupported operators and from_ggml refuses unsupported ggml ops" {
  let unsupported : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="sin"),
    node: [@proto.NodeProto::new(op_type="Sin", input=["x"], output=["y"])],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L])],
  }
  let lowered : Result[@lower.LoweredGraph, String] = Ok(
    @lower.to_ggml(@proto.ModelProto::new(graph=unsupported)),
  ) catch {
    e => Err(Show::to_string(e))
  }
  match lowered {
    Err(msg) => assert_eq(msg.contains("unsupported ONNX op \"Sin\""), true)
    Ok(_) => assert_eq(false, true)
  }

  let ctx = @graph.Ctx::new()
  let gx = ctx.input(
    @tensor.Tensor::from_f32(
      ne=[2, 2],
      data=[1.0F, 2.0F, 3.0F, 4.0F],
      name="gx",
    ),
  )
  let reshaped = ctx.reshape(gx, ne=[4, 1])
  let _ = ctx.output(reshaped)
  let exported : Result[@proto.ModelProto, String] = Ok(
    @lower.from_ggml(ctx.graph()),
  ) catch {
    e => Err(Show::to_string(e))
  }
  match exported {
    Err(msg) => assert_eq(msg.contains("does not export moonggml op"), true)
    Ok(_) => assert_eq(false, true)
  }
}
