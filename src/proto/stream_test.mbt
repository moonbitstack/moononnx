// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
struct BytesSource {
  data : Bytes
}

///|
impl @slice.ByteSource for BytesSource with fn length(self) {
  self.data.length().to_int64()
}

///|
impl @slice.ByteSource for BytesSource with fn read_at(self, offset, dst) {
  let start = offset.to_int()
  if start >= self.data.length() {
    return 0
  }
  let avail = self.data.length() - start
  let n = if dst.length() < avail { dst.length() } else { avail }
  for i in 0..<n {
    dst.set(i, self.data[start + i])
  }
  n
}

///|
test "IR v10 data types and FunctionProto roundtrip" {
  let codes = [
    @proto.Float8E4M3Fn,
    @proto.Float8E4M3FnUZ,
    @proto.Float8E5M2,
    @proto.Float8E5M2FnUZ,
    @proto.Uint4,
    @proto.Int4,
    @proto.Float4E2M1,
  ]
  for dt in codes {
    assert_eq(@proto.DataType::of(dt.code()), dt)
    assert_eq(dt.elem_bytes(), 1)
  }
  let f : @proto.FunctionProto = {
    ..@proto.FunctionProto::empty(name="my_act"),
    input: ["x"],
    output: ["y"],
    node: [@proto.NodeProto::new(op_type="Relu", input=["x"], output=["y"])],
  }
  let model : @proto.ModelProto = {
    ..@proto.ModelProto::new(graph=@proto.GraphProto::empty(name="fn_test")),
    functions: [f],
  }
  let dec = @proto.decode_model(@proto.encode_model(model)[:])
  assert_eq(dec.functions.length(), 1)
  assert_eq(dec.functions[0].name, "my_act")
}

///|
test "decode_model_source records lazy spans and reads them back" {
  let w = @proto.TensorProto::from_f32(name="big_w", dims=[4L], data=[
    1.0F, 2.0F, 3.0F, 4.0F,
  ])
  let g : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="lazy"),
    initializer: [w],
  }
  let wire = @proto.encode_model(@proto.ModelProto::new(graph=g))
  let src : BytesSource = { data: wire, }
  let lazy_m = @proto.decode_model_source(src, inline_threshold=4L)
  assert_eq(lazy_m.spans.contains("big_w"), true)
  let span = lazy_m.spans.get("big_w").unwrap()
  assert_eq(span.length, 16L)
  let raw = @proto.read_lazy_tensor(src, span)
  assert_eq(raw, w.raw_data)
}

///|
test "DecodeLimits enforces max_nodes" {
  let g : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="many"),
    node: [
      @proto.NodeProto::new(op_type="Relu", input=["x"], output=["a"]),
      @proto.NodeProto::new(op_type="Relu", input=["a"], output=["y"]),
    ],
  }
  let wire = @proto.encode_model(@proto.ModelProto::new(graph=g))
  let lim = @proto.DecodeLimits::resolve(max_nodes=1)
  let mut failed = false
  let _ = @proto.decode_model(wire[:], limits=lim) catch {
    _ => {
      failed = true
      @proto.ModelProto::new(graph=@proto.GraphProto::empty())
    }
  }
  assert_true(failed)
}
