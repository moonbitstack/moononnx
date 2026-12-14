// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "verify_model infers MatMul/Add/Relu shapes and refuses bad opset or mismatched MatMul" {
  let w = @proto.TensorProto::from_f32(
    name="w",
    dims=[4L, 3L],
    data=Array::make(12, 0.5F),
  )
  let b = @proto.TensorProto::from_f32(name="b", dims=[3L], data=[
    0.1F, 0.2F, 0.3F,
  ])
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="g"),
    node: [
      @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["mm"]),
      @proto.NodeProto::new(op_type="Add", input=["mm", "b"], output=["add"]),
      @proto.NodeProto::new(op_type="Relu", input=["add"], output=["y"]),
    ],
    initializer: [w, b],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 4L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 3L])],
  }
  let report = @verify.verify_model(@proto.ModelProto::new(graph~))
  assert_eq(report.opset, 21L)
  assert_eq(report.node_count, 3)
  assert_eq(report.shapes["y"].dims, [2L, 3L])

  let bad_opset = @proto.ModelProto::new(graph~, opset_version=3L)
  let mut refused_opset = false
  let _ = @verify.verify_model(bad_opset) catch {
    @proto.Refused(_) => {
      refused_opset = true
      report
    }
  }
  assert_eq(refused_opset, true)

  let bad_graph : @proto.GraphProto = {
    ..graph,
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 5L])],
  }
  let mut refused_shape = false
  let _ = @verify.verify_model(@proto.ModelProto::new(graph=bad_graph)) catch {
    @proto.Refused(_) => {
      refused_shape = true
      report
    }
  }
  assert_eq(refused_shape, true)
}
