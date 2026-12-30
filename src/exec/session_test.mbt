// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "partition_graph routes nodes across prioritized providers" {
  let g : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="p"),
    node: [
      @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["a"]),
      @proto.NodeProto::new(op_type="Relu", input=["a"], output=["b"]),
      @proto.NodeProto::new(op_type="Add", input=["b", "c"], output=["y"]),
    ],
  }
  let npu = @exec.GgmlProvider::new("WebNn", @cpu.Cpu::new(), supported_ops=[
    "MatMul",
  ])
  let cpu = @exec.GgmlProvider::cpu_simd()
  let parts = @exec.partition_graph(g, [npu, cpu])
  assert_eq(parts.length(), 2)
  assert_eq(parts[0].provider_name, "WebNn")
  assert_eq(parts[0].start_node, 0)
  assert_eq(parts[0].end_node, 1)
  assert_eq(parts[1].provider_name, "CpuSimd")
  assert_eq(parts[1].start_node, 1)
  assert_eq(parts[1].end_node, 3)
}

///|
test "InferenceSession runs model with IoBinding" {
  let g : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="relu"),
    node: [@proto.NodeProto::new(op_type="Relu", input=["x"], output=["y"])],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 2L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
  }
  let sess = @exec.InferenceSession::from_model(@proto.ModelProto::new(graph=g))
  let x = @tensor.Tensor::from_f32(
    ne=[2, 2],
    data=[-1.0F, 2.0F, -3.0F, 4.0F],
    name="x",
  )
  let binding = @exec.IoBinding::new()
  binding.bind_input("x", x)
  sess.run_bound(binding)
  let y = binding["y"].unwrap()
  assert_eq(y.to_f32(), [0.0F, 2.0F, 0.0F, 4.0F])
}
