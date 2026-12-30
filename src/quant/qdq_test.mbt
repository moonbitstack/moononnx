// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "CalibrationCollector and QDQ roundtrip stay bounded" {
  let col = @quant.CalibrationCollector::new(method_=@quant.MinMax)
  col.observe("x", [-1.0F, 0.0F, 0.5F, 1.0F])
  let params = col.finalize()
  let qp = params.get("x").unwrap()
  let rt = @quant.qdq_roundtrip_f32(0.5F, qp)
  assert_true((rt - 0.5F).abs() < 0.02F)

  let ent_col = @quant.CalibrationCollector::new(method_=@quant.Entropy)
  ent_col.observe(
    "x",
    Array::makei(128, fn(i) { Float::from_int(i - 64) / 32.0F }),
  )
  assert_true(ent_col.finalize().get("x").unwrap().scale > 0.0F)
}

///|
test "quantize_dynamic and quantize_static rewrite MatMul" {
  let w = @proto.TensorProto::from_f32(name="w", dims=[2L, 2L], data=[
    1.0F,
    -0.5F,
    0.25F,
    0.75F,
  ])
  let g : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="q"),
    node: [
      @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["y"]),
    ],
    initializer: [w],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [1L, 2L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [1L, 2L])],
  }
  let model = @proto.ModelProto::new(graph=g)
  let dyn_m = @quant.quantize_dynamic(model)
  assert_eq(dyn_m.graph.unwrap().node[0].op_type, "DynamicQuantizeLinear")
  assert_eq(dyn_m.graph.unwrap().node[1].op_type, "MatMulInteger")

  let calib = Map([("x", @quant.compute_qdq_params([-1.0F, 1.0F]))])
  let st_m = @quant.quantize_static(model, calib)
  assert_eq(st_m.graph.unwrap().node[0].op_type, "QuantizeLinear")
  assert_eq(st_m.graph.unwrap().node[1].op_type, "DequantizeLinear")
  assert_eq(st_m.graph.unwrap().node[2].op_type, "DequantizeLinear")
  assert_eq(st_m.graph.unwrap().node[3].op_type, "MatMul")
}
