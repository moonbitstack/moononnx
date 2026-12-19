// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "verify_model infers Gemm, Softmax, Transpose and Gather shapes" {
  let weight = @proto.TensorProto::from_f32(name="weight", dims=[2L, 3L], data=[
    1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,
  ])
  let bias = @proto.TensorProto::from_f32(name="bias", dims=[2L], data=[
    0.0F, 0.0F,
  ])
  let indices = @proto.TensorProto::from_i64(name="idx", dims=[2L], data=[
    0L, 1L,
  ])
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="shapes"),
    node: [
      @proto.NodeProto::new(
        op_type="Gemm",
        input=["x", "weight", "bias"],
        output=["fc"],
        attribute=[@proto.AttributeProto::int("transB", 1L)],
      ),
      @proto.NodeProto::new(op_type="Softmax", input=["fc"], output=["probs"], attribute=[
        @proto.AttributeProto::int("axis", -1L),
      ]),
      @proto.NodeProto::new(
        op_type="Transpose",
        input=["probs"],
        output=["t"],
        attribute=[@proto.AttributeProto::ints("perm", [1L, 0L])],
      ),
      @proto.NodeProto::new(op_type="Gather", input=["t", "idx"], output=["y"]),
    ],
    initializer: [weight, bias, indices],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
  }
  let report = @verify.verify_model(@proto.ModelProto::new(graph~))
  assert_eq(report.shapes["fc"].dims, [2L, 2L])
  assert_eq(report.shapes["probs"].dims, [2L, 2L])
  assert_eq(report.shapes["t"].dims, [2L, 2L])
  assert_eq(report.shapes["y"].dims, [2L, 2L])
  assert_eq(report.shapes["y"].dtype, @proto.Float)
  assert_eq(report.node_count, 4)
}

///|
test "verify_model respects a custom opset window and refuses bad graphs" {
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="window"),
    node: [@proto.NodeProto::new(op_type="Relu", input=["x"], output=["y"])],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 3L])],
  }
  let narrow : Result[@verify.VerifyReport, String] = Ok(
    @verify.verify_model(@proto.ModelProto::new(graph~), max_opset=18L),
  ) catch {
    e => Err(Show::to_string(e))
  }
  match narrow {
    Err(msg) => assert_eq(msg.contains("outside supported range [7, 18]"), true)
    Ok(_) => assert_eq(false, true)
  }

  let duplicate : @proto.GraphProto = {
    ..graph,
    node: [
      @proto.NodeProto::new(op_type="Relu", input=["x"], output=["y"]),
      @proto.NodeProto::new(op_type="Relu", input=["x"], output=["y"]),
    ],
  }
  let dup : Result[@verify.VerifyReport, String] = Ok(
    @verify.verify_model(@proto.ModelProto::new(graph=duplicate)),
  ) catch {
    e => Err(Show::to_string(e))
  }
  match dup {
    Err(msg) => assert_eq(msg.contains("duplicate SSA output"), true)
    Ok(_) => assert_eq(false, true)
  }

  let gemm_bad : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="gemm_bad"),
    node: [
      @proto.NodeProto::new(op_type="Gemm", input=["a", "b"], output=["y"], attribute=[
        @proto.AttributeProto::int("transA", 0L),
      ]),
    ],
    input: [
      @proto.ValueInfoProto::tensor("a", @proto.Float, [2L, 3L]),
      @proto.ValueInfoProto::tensor("b", @proto.Float, [4L, 2L]),
    ],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
  }
  let gemm : Result[@verify.VerifyReport, String] = Ok(
    @verify.verify_model(@proto.ModelProto::new(graph=gemm_bad)),
  ) catch {
    e => Err(Show::to_string(e))
  }
  match gemm {
    Err(msg) => assert_eq(msg.contains("Gemm inner dimension mismatch"), true)
    Ok(_) => assert_eq(false, true)
  }
}
