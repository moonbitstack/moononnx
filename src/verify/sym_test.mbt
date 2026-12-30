// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "symbolic shape inference propagates and validates dynamic dims" {
  let g : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="sym"),
    node: [
      @proto.NodeProto::new(op_type="MatMul", input=["x", "w"], output=["y"]),
    ],
    initializer: [
      @proto.TensorProto::from_f32(
        name="w",
        dims=[4L, 2L],
        data=Array::make(8, 1.0F),
      ),
    ],
    input: [
      @proto.ValueInfoProto::symbolic("x", @proto.Float, [
        @proto.Param("B"),
        @proto.Value(4L),
      ]),
    ],
    output: [
      @proto.ValueInfoProto::symbolic("y", @proto.Float, [
        @proto.Param("B"),
        @proto.Value(2L),
      ]),
    ],
  }
  let model = @proto.ModelProto::new(graph=g)
  let syms = @verify.infer_symbolic_shapes(model)
  assert_eq(syms.get("y").unwrap().dims, [@verify.Var("B"), @verify.Lit(2L)])
  let bindings = @verify.check_runtime_shapes(syms, Map([("x", [3L, 4L])]))
  assert_eq(bindings.get("B"), Some(3L))
  let mut bad = false
  let _ = @verify.check_runtime_shapes(syms, Map([("x", [3L, 5L])])) catch {
    _ => {
      bad = true
      Map([])
    }
  }
  assert_true(bad)
}

///|
test "verify_model rejects cyclic FunctionProto" {
  let f : @proto.FunctionProto = {
    ..@proto.FunctionProto::empty(name="self_rec"),
    input: ["x"],
    output: ["y"],
    node: [@proto.NodeProto::new(op_type="self_rec", input=["x"], output=["y"])],
  }
  let model : @proto.ModelProto = {
    ..@proto.ModelProto::new(graph=@proto.GraphProto::empty(name="cyc")),
    functions: [f],
  }
  let mut rejected = false
  let res : Result[@verify.VerifyReport, @proto.Refused] = Ok(
    @verify.verify_model(model),
  ) catch {
    e => Err(e)
  }
  match res {
    Err(_) => rejected = true
    Ok(_) => ()
  }
  assert_true(rejected)
}
