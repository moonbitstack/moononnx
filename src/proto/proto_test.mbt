// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "ModelProto encode/decode roundtrips tensors, attributes, and graph" {
  let w = @proto.TensorProto::from_f32(name="w", dims=[2L, 3L], data=[
    1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F,
  ])
  let node = @proto.NodeProto::new(
    op_type="Gemm",
    input=["x", "w"],
    output=["y"],
    name="fc",
    attribute=[
      @proto.AttributeProto::float("alpha", 1.0F),
      @proto.AttributeProto::int("transB", 1L),
    ],
  )
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="mlp"),
    node: [node],
    initializer: [w],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 2L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 3L])],
  }
  let model = @proto.ModelProto::new(graph~)
  let bytes = @proto.encode_model(model)
  let decoded = @proto.decode_model(bytes[:])
  assert_eq(decoded.ir_version, 10L)
  assert_eq(decoded.opset_import[0].version, 21L)
  let dg = decoded.graph.unwrap()
  assert_eq(dg.name, "mlp")
  assert_eq(dg.node[0].op_type, "Gemm")
  assert_eq(dg.initializer[0].to_f32_array(), [
    1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F,
  ])
}
