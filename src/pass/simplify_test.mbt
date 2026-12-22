// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "simplify strips Identity/Dropout, fuses Conv+BN, and prunes dead nodes" {
  let w : @proto.TensorProto = {
    ..@proto.TensorProto::empty(),
    dims: [2L, 1L, 1L, 1L],
    data_type: @proto.Float,
    float_data: [1.0F, 2.0F],
    name: "w",
  }
  let gamma : @proto.TensorProto = {
    ..@proto.TensorProto::empty(),
    dims: [2L],
    data_type: @proto.Float,
    float_data: [2.0F, 3.0F],
    name: "gamma",
  }
  let beta : @proto.TensorProto = {
    ..@proto.TensorProto::empty(),
    dims: [2L],
    data_type: @proto.Float,
    float_data: [0.5F, -0.5F],
    name: "beta",
  }
  let mean : @proto.TensorProto = {
    ..@proto.TensorProto::empty(),
    dims: [2L],
    data_type: @proto.Float,
    float_data: [0.0F, 1.0F],
    name: "mean",
  }
  let var_ : @proto.TensorProto = {
    ..@proto.TensorProto::empty(),
    dims: [2L],
    data_type: @proto.Float,
    float_data: [1.0F, 4.0F],
    name: "var",
  }
  let gp : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="g"),
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [1L, 1L, 2L, 2L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [1L, 2L, 2L, 2L])],
    initializer: [w, gamma, beta, mean, var_],
    node: [
      @proto.NodeProto::new(op_type="Identity", input=["x"], output=["x1"]),
      @proto.NodeProto::new(op_type="Conv", input=["x1", "w"], output=["c"]),
      @proto.NodeProto::new(
        op_type="BatchNormalization",
        input=["c", "gamma", "beta", "mean", "var"],
        output=["bn"],
        attribute=[@proto.AttributeProto::float("epsilon", 0.0F)],
      ),
      @proto.NodeProto::new(op_type="Dropout", input=["bn"], output=["y"]),
      @proto.NodeProto::new(op_type="Relu", input=["x"], output=["dead"]),
    ],
  }
  let model = @proto.ModelProto::new(graph=gp, opset_version=21L)
  let simp = @pass.simplify(model)
  let sg = simp.graph.unwrap()
  assert_eq(sg.node.length(), 1)
  assert_eq(sg.node[0].op_type, "Conv")
  assert_eq(sg.node[0].output, ["bn"])
  assert_eq(sg.output[0].name, "bn")
  assert_eq(sg.initializer.length(), 2)
  let fw = sg.initializer[0].to_f32_array()
  let fb = sg.initializer[1].to_f32_array()
  // oc=0: scale=2/1=2 -> w=2.0, b=0.5
  assert_true((fw[0] - 2.0F).abs() < 1.0e-5F)
  assert_true((fb[0] - 0.5F).abs() < 1.0e-5F)
  // oc=1: scale=3/2=1.5 -> w=3.0, b=(0-1)*1.5 - 0.5 = -2.0
  assert_true((fw[1] - 3.0F).abs() < 1.0e-5F)
  assert_true((fb[1] + 2.0F).abs() < 1.0e-5F)
}
