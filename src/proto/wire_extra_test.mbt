// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "ModelProto preserves metadata, attributes and integer tensor payloads" {
  let idx = @proto.TensorProto::from_i32(name="idx", dims=[2L, 2L], data=[
    1, 2, 3, 4,
  ])
  let positions = @proto.TensorProto::from_i64(name="pos", dims=[2L], data=[
    10L, -20L,
  ])
  let node = @proto.NodeProto::new(
    op_type="Gather",
    input=["x", "idx"],
    output=["y"],
    name="gather0",
    attribute=[
      @proto.AttributeProto::floats("scales", [1.0F, 2.5F]),
      @proto.AttributeProto::ints("axes", [0L, 2L]),
      @proto.AttributeProto::string("mode", "nearest"),
      @proto.AttributeProto::int("axis", 0L),
    ],
  )
  let graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="meta"),
    node: [node],
    initializer: [idx, positions],
    input: [@proto.ValueInfoProto::tensor("x", @proto.Float, [2L, 2L])],
    output: [@proto.ValueInfoProto::tensor("y", @proto.Float, [2L, 2L])],
    doc_string: "graph note",
  }
  let model : @proto.ModelProto = {
    ..@proto.ModelProto::new(graph~, opset_version=18L),
    producer_version: "test",
    doc_string: "model note",
    metadata_props: [{ key: "author", value: "moononnx", }],
  }
  let wire = @proto.encode_model(model)
  let decoded = @proto.decode_model(wire[:])
  assert_eq(decoded.graph.unwrap().node.length(), 1)
  assert_eq(decoded.opset_import[0].version, 18L)
  assert_eq(decoded.metadata_props.length(), 1)
  assert_eq(decoded.metadata_props[0].value, "moononnx")
  assert_eq(decoded.doc_string, "model note")
  let attrs = decoded.graph.unwrap().node[0].attribute
  assert_eq(attrs.length(), 4)
  assert_eq(attrs[0].floats, [1.0F, 2.5F])
  assert_eq(attrs[1].ints, [0L, 2L])
  assert_eq(attrs[2].attr_type, @proto.Str)
  assert_eq(attrs[3].i, 0L)
  let inits = decoded.graph.unwrap().initializer
  assert_eq(inits[0].to_i32_array(), [1, 2, 3, 4])
  assert_eq(inits[1].to_i64_array(), [10L, -20L])
  assert_eq(inits[0].n_elements(), 4L)
  assert_eq(@proto.TensorProto::empty().n_elements(), 0L)
}

///|
test "decode_model refuses truncated wire bytes, wrong tensor conversion and depth overflow" {
  let tensor = @proto.TensorProto::from_i32(name="n", dims=[2L], data=[7, 8])
  let converted : Result[Array[Float], String] = Ok(tensor.to_f32_array()) catch {
    e => Err(Show::to_string(e))
  }
  match converted {
    Err(msg) => assert_eq(msg.contains("expected FLOAT"), true)
    Ok(_) => assert_eq(false, true)
  }

  let wire = @proto.encode_model(
    @proto.ModelProto::new(graph=@proto.GraphProto::empty(name="truncated")),
  )
  let truncated : Result[@proto.ModelProto, String] = Ok(
    @proto.decode_model(wire[:wire.length() - 3]),
  ) catch {
    e => Err(Show::to_string(e))
  }
  match truncated {
    Err(_) => assert_eq(true, true)
    Ok(_) => assert_eq(false, true)
  }

  let deep_graph : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name="deep"),
    node: [@proto.NodeProto::new(op_type="Relu", input=["x"], output=["y"])],
  }
  let deep_wire = @proto.encode_model(@proto.ModelProto::new(graph=deep_graph))
  let limited : Result[@proto.ModelProto, String] = Ok(
    @proto.decode_model(deep_wire[:], max_depth=1),
  ) catch {
    e => Err(Show::to_string(e))
  }
  match limited {
    Err(msg) => assert_eq(msg.contains("nesting depth"), true)
    Ok(_) => assert_eq(false, true)
  }
}
