// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "optimize_egglog lifts Attention and Gelu patterns" {
  let g : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="lift"),
    node: [
      @proto.NodeProto::new(op_type="MatMul", input=["q", "k"], output=["qk"]),
      @proto.NodeProto::new(op_type="Softmax", input=["qk"], output=["p"]),
      @proto.NodeProto::new(op_type="MatMul", input=["p", "v"], output=["attn"]),
      @proto.NodeProto::new(op_type="Div", input=["attn", "s2"], output=["d"]),
      @proto.NodeProto::new(op_type="Erf", input=["d"], output=["e"]),
      @proto.NodeProto::new(op_type="Add", input=["e", "one"], output=["a1"]),
      @proto.NodeProto::new(op_type="Mul", input=["attn", "half"], output=["h"]),
      @proto.NodeProto::new(op_type="Mul", input=["h", "a1"], output=["y"]),
    ],
    input: [
      @proto.ValueInfoProto::tensor("q", @proto.Float, [2L, 4L]),
      @proto.ValueInfoProto::tensor("k", @proto.Float, [4L, 2L]),
      @proto.ValueInfoProto::tensor("v", @proto.Float, [2L, 4L]),
      @proto.ValueInfoProto::tensor("s2", @proto.Float, [1L]),
      @proto.ValueInfoProto::tensor("one", @proto.Float, [1L]),
      @proto.ValueInfoProto::tensor("half", @proto.Float, [1L]),
    ],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 4L])],
  }
  let (out, stats) = @pass.optimize_egglog(@proto.ModelProto::new(graph=g))
  assert_eq(stats.attention_lifted, 1)
  assert_eq(stats.gelu_lifted, 1)
  assert_eq(out.graph.unwrap().node.length(), 2)
  assert_eq(out.graph.unwrap().node[0].op_type, "Attention")
  assert_eq(out.graph.unwrap().node[1].op_type, "Gelu")
}

///|
test "upgrade_opset migrates legacy attributes to initializers" {
  let g : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="legacy"),
    node: [
      @proto.NodeProto::new(op_type="ReduceSum", input=["x"], output=["s"], attribute=[
        @proto.AttributeProto::ints("axes", [1L]),
      ]),
      @proto.NodeProto::new(op_type="Clip", input=["s"], output=["y"], attribute=[
        @proto.AttributeProto::float("min", 0.0F),
        @proto.AttributeProto::float("max", 6.0F),
      ]),
    ],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 1L])],
  }
  let up = @pass.upgrade_opset(
    @proto.ModelProto::new(graph=g, opset_version=13L),
    target_opset=21L,
  )
  assert_eq(up.opset_import[0].version, 21L)
  let ug = up.graph.unwrap()
  assert_eq(ug.node[0].input.length(), 2)
  assert_eq(ug.node[1].input.length(), 3)
  assert_eq(ug.initializer.length(), 3)
}
