// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn f32_init(
  name : String,
  dims : Array[Int64],
  data : Array[Float],
) -> @proto.TensorProto {
  @proto.TensorProto::from_f32(name~, dims~, data~)
}

///|
fn linear_relu_model() -> @proto.ModelProto {
  let w = f32_init("w", [3L, 2L], [1.0F, 0.0F, 0.0F, 1.0F, 1.0F, -1.0F])
  let b = f32_init("b", [2L], [0.5F, -0.5F])
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="linear_relu"),
    node: [
      @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["mm"]),
      @proto.NodeProto::new(op_type="Add", input=["mm", "b"], output=["add"]),
      @proto.NodeProto::new(op_type="Relu", input=["add"], output=["y"]),
    ],
    initializer: [w, b],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
    value_info: [
      @proto.ValueInfoProto::tensor("mm", @proto.Float, [2L, 2L]),
      @proto.ValueInfoProto::tensor("add", @proto.Float, [2L, 2L]),
    ],
  }
  @proto.ModelProto::new(graph~, producer_name="moononnx")
}

///|
fn gemm_softmax_model() -> @proto.ModelProto {
  let w = f32_init("w", [2L, 3L], [1.0F, 0.0F, 0.5F, 0.0F, 1.0F, -0.5F])
  let b = f32_init("b", [2L], [0.25F, -0.25F])
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="gemm_softmax"),
    node: [
      @proto.NodeProto::new(
        op_type="Gemm",
        input=["x", "w", "b"],
        output=["fc"],
        name="fc",
        attribute=[
          @proto.AttributeProto::int("transB", 1L),
          @proto.AttributeProto::float("alpha", 1.0F),
        ],
      ),
      @proto.NodeProto::new(op_type="Softmax", input=["fc"], output=["y"], attribute=[
        @proto.AttributeProto::int("axis", -1L),
      ]),
    ],
    initializer: [w, b],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
    value_info: [@proto.ValueInfoProto::tensor("fc", @proto.Float, [2L, 2L])],
  }
  @proto.ModelProto::new(graph~, producer_name="moononnx")
}

///|
fn matmul_tanh_transpose_model() -> @proto.ModelProto {
  let w = f32_init("w", [3L, 2L], [0.5F, -0.5F, 1.0F, 0.25F, -0.25F, 0.75F])
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="matmul_tanh_transpose"),
    node: [
      @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["mm"]),
      @proto.NodeProto::new(op_type="Tanh", input=["mm"], output=["t"]),
      @proto.NodeProto::new(op_type="Transpose", input=["t"], output=["y"], attribute=[
        @proto.AttributeProto::ints("perm", [1L, 0L]),
      ]),
    ],
    initializer: [w],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
    value_info: [
      @proto.ValueInfoProto::tensor("mm", @proto.Float, [2L, 2L]),
      @proto.ValueInfoProto::tensor("t", @proto.Float, [2L, 2L]),
    ],
  }
  @proto.ModelProto::new(graph~, producer_name="moononnx")
}

///|
fn bad_matmul_model() -> @proto.ModelProto {
  let w = f32_init("w", [2L, 4L], [
    1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F,
  ])
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="bad_matmul"),
    node: [
      @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["y"]),
    ],
    initializer: [w],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 3L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 4L])],
  }
  @proto.ModelProto::new(graph~, producer_name="moononnx")
}

///|
fn sample_model(key : String) -> @proto.ModelProto? {
  match key {
    "linear_relu" => Some(linear_relu_model())
    "gemm_softmax" => Some(gemm_softmax_model())
    "matmul_tanh_transpose" => Some(matmul_tanh_transpose_model())
    "bad_matmul" => Some(bad_matmul_model())
    _ => None
  }
}
