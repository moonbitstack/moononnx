// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Everything the calibre page shows for one sample model, as JSON.
///
/// The page only picks a sample and an opset window; decoding, shape
/// inference, lowering to moonggml and the export back to ONNX all happen in
/// this library, so the page always reports what the package really does.
#export_name("probe")
pub fn probe(sample : String, min_opset : Int32, max_opset : Int32) -> String {
  let model = match sample_model(sample) {
    Some(model) => model
    None =>
      return Json({ "ok": Json(false), "reason": Json("unknown sample") }).stringify()
  }
  let wire = @proto.encode_model(model)
  let wire_len = wire.length()
  let decoded_res : Result[@proto.ModelProto, String] = Ok(
    @proto.decode_model(wire[:]),
  ) catch {
    e => Err(Show::to_string(e))
  }
  let decoded = match decoded_res {
    Ok(d) => d
    Err(msg) =>
      return Json({
        "ok": Json(false),
        "wire_len": Json(wire_len),
        "reason": Json("decode refused: " + msg),
      }).stringify()
  }
  let graph = decoded.graph.unwrap()
  let graph_json : Json = {
    "name": Json(graph.name),
    "opset": opset_json(decoded),
    "ir_version": Json(decoded.ir_version.to_int()),
    "producer": Json(decoded.producer_name),
    "node_count": Json(graph.node.length()),
    "nodes": nodes_json(graph.node),
    "initializers": initializers_json(graph.initializer),
    "inputs": values_json(graph.input),
    "outputs": values_json(graph.output),
  }
  let min64 = min_opset.to_int64()
  let max64 = max_opset.to_int64()
  let verify_res : Result[@verify.VerifyReport, String] = Ok(
    @verify.verify_model(decoded, min_opset=min64, max_opset=max64),
  ) catch {
    e => Err(Show::to_string(e))
  }
  match verify_res {
    Ok(report) => {
      let lowered_json = lower_json(decoded, min64, max64)
      let fields : Map[String, Json] = Map([])
      fields["ok"] = Json(true)
      fields["sample"] = Json(sample)
      fields["wire_len"] = Json(wire_len)
      fields["wire_hex"] = Json(hex_of(wire))
      fields["graph"] = graph_json
      fields["verify"] = verify_ok_json(report)
      fields["lower"] = lowered_json
      Json(fields).stringify()
    }
    Err(msg) => {
      let fields : Map[String, Json] = Map([])
      fields["ok"] = Json(true)
      fields["sample"] = Json(sample)
      fields["wire_len"] = Json(wire_len)
      fields["wire_hex"] = Json(hex_of(wire))
      fields["graph"] = graph_json
      fields["verify"] = Json({ "ok": Json(false), "error": Json(msg) })
      fields["lower"] = Json({ "ok": Json(false), "skipped": Json(true) })
      Json(fields).stringify()
    }
  }
}

///|
fn hex_of(bytes : Bytes) -> String {
  let digits = "0123456789abcdef".to_array()
  let out = StringBuilder()
  for i in 0..<bytes.length() {
    let b = bytes[i].to_int()
    out.write_char(digits[(b >> 4) & 0x0f])
    out.write_char(digits[b & 0x0f])
  }
  out.to_string()
}

///|
fn opset_json(model : @proto.ModelProto) -> Json {
  Json(
    model.opset_import.map(fn(op) {
      Json({
        "domain": Json(if op.domain == "" { "ai.onnx" } else { op.domain }),
        "version": Json(op.version.to_int()),
      })
    }),
  )
}

///|
fn dims_text(dims : Array[Int64]) -> String {
  let parts : Array[String] = []
  for d in dims {
    parts.push(d.to_string())
  }
  "[" + parts.join(", ") + "]"
}

///|
fn ggml_dims(ne : Array[Int32]) -> String {
  let parts : Array[String] = []
  for i in 0..<ne.length() {
    parts.push(ne[ne.length() - 1 - i].to_string())
  }
  "[" + parts.join(", ") + "]"
}

///|
fn attr_type_name(t : @proto.AttrType) -> String {
  match t {
    @proto.Undefined => "UNDEFINED"
    @proto.Float => "FLOAT"
    @proto.Int => "INT"
    @proto.Str => "STRING"
    @proto.Tensor => "TENSOR"
    @proto.Graph => "GRAPH"
    @proto.Floats => "FLOATS"
    @proto.Ints => "INTS"
    @proto.Strings => "STRINGS"
    @proto.Tensors => "TENSORS"
    @proto.Graphs => "GRAPHS"
  }
}

///|
fn attr_value(attr : @proto.AttributeProto) -> String {
  match attr.attr_type {
    @proto.Float => attr.f.to_string()
    @proto.Int => attr.i.to_string()
    @proto.Str => "string"
    @proto.Floats => "floats[" + attr.floats.length().to_string() + "]"
    @proto.Ints => {
      let parts : Array[String] = []
      for v in attr.ints {
        parts.push(v.to_string())
      }
      "[" + parts.join(", ") + "]"
    }
    @proto.Strings => "strings[" + attr.strings.length().to_string() + "]"
    other => attr_type_name(other)
  }
}

///|
fn nodes_json(nodes : Array[@proto.NodeProto]) -> Json {
  Json(
    nodes.map(fn(node) {
      let attrs : Array[Json] = []
      for attr in node.attribute {
        attrs.push(
          Json({ "name": Json(attr.name), "value": Json(attr_value(attr)) }),
        )
      }
      Json({
        "name": Json(node.name),
        "op": Json(node.op_type),
        "domain": Json(node.domain),
        "inputs": Json(node.input.map(fn(s) { Json(s) })),
        "outputs": Json(node.output.map(fn(s) { Json(s) })),
        "attrs": Json(attrs),
      })
    }),
  )
}

///|
fn initializers_json(initializers : Array[@proto.TensorProto]) -> Json {
  Json(
    initializers.map(fn(t) {
      Json({
        "name": Json(t.name),
        "dtype": Json(Show::to_string(t.data_type)),
        "dims": Json(dims_text(t.dims)),
        "n_elements": Json(t.n_elements().to_int()),
      })
    }),
  )
}

///|
fn values_json(values : Array[@proto.ValueInfoProto]) -> Json {
  Json(
    values.map(fn(v) {
      let (dtype, dims) = match v.type_ {
        Some(tp) =>
          match tp.tensor_type {
            Some(tt) => {
              let ds : Array[Int64] = []
              match tt.shape {
                Some(sh) =>
                  for d in sh.dim {
                    match d {
                      @proto.Value(n) => ds.push(n)
                      @proto.Param(_) => ds.push(-1L)
                    }
                  }
                None => ()
              }
              (Show::to_string(tt.elem_type), dims_text(ds))
            }
            None => ("UNDEFINED", "[]")
          }
        None => ("UNDEFINED", "[]")
      }
      Json({ "name": Json(v.name), "dtype": Json(dtype), "dims": Json(dims) })
    }),
  )
}

///|
fn verify_ok_json(report : @verify.VerifyReport) -> Json {
  let rows : Array[Json] = []
  for name, info in report.shapes {
    rows.push(
      Json({
        "name": Json(name),
        "dtype": Json(Show::to_string(info.dtype)),
        "dims": Json(dims_text(info.dims)),
      }),
    )
  }
  Json({
    "ok": Json(true),
    "opset": Json(report.opset.to_int()),
    "node_count": Json(report.node_count),
    "shapes": Json(rows),
  })
}

///|
fn tensor_label(t : @tensor.Tensor, fallback : String) -> String {
  let name = t.name()
  if name == "" {
    fallback
  } else {
    name
  }
}

///|
fn tensor_named(
  registry : Array[(@tensor.Tensor, String)],
  t : @tensor.Tensor,
  fallback : String,
) -> String {
  for pair in registry {
    if physical_equal(pair.0, t) {
      return pair.1
    }
  }
  let label = tensor_label(t, fallback)
  registry.push((t, label))
  label
}

///|
fn ggml_graph_json(graph : @graph.Graph) -> Json {
  let registry : Array[(@tensor.Tensor, String)] = []
  let inputs : Array[Json] = []
  for t in graph.inputs() {
    let label = tensor_named(registry, t, "input")
    inputs.push(Json(label + " " + ggml_dims(t.ne())))
  }
  let nodes : Array[Json] = []
  let mut idx = 0
  for step in graph.nodes() {
    let srcs = step.src()
    let src_names : Array[Json] = []
    for i, src in srcs {
      src_names.push(Json(tensor_named(registry, src, "s_" + i.to_string())))
    }
    let dst = step.dst()
    let dst_label = tensor_named(registry, dst, "v_" + idx.to_string())
    let entry : Json = {
      "op": Json(step.op().name()),
      "src": Json(src_names),
      "dst": Json({
        "name": Json(dst_label),
        "shape": Json(ggml_dims(dst.ne())),
        "dtype": Json(Show::to_string(dst.dtype())),
      }),
    }
    nodes.push(entry)
    idx = idx + 1
  }
  let outputs : Array[Json] = []
  for t in graph.outputs() {
    outputs.push(
      Json(tensor_named(registry, t, "output") + " " + ggml_dims(t.ne())),
    )
  }
  Json({
    "node_count": Json(graph.len()),
    "nodes": Json(nodes),
    "inputs": Json(inputs),
    "outputs": Json(outputs),
    "summary": Json(graph.summary()),
  })
}

///|
fn lower_json(
  model : @proto.ModelProto,
  min_opset : Int64,
  max_opset : Int64,
) -> Json {
  let lowered_res : Result[@lower.LoweredGraph, String] = Ok(
    @lower.to_ggml(model),
  ) catch {
    e => Err(Show::to_string(e))
  }
  let lowered = match lowered_res {
    Ok(l) => l
    Err(msg) => return Json({ "ok": Json(false), "error": Json(msg) })
  }
  let ggml = ggml_graph_json(lowered.graph)
  let exported_res : Result[@proto.ModelProto, String] = Ok(
    @lower.from_ggml(lowered.graph, name="roundtrip"),
  ) catch {
    e => Err(Show::to_string(e))
  }
  let exported = match exported_res {
    Ok(m) => m
    Err(msg) =>
      return Json({
        "ok": Json(false),
        "error": Json("from_ggml refused: " + msg),
      })
  }
  let back_graph = exported.graph.unwrap()
  let back_verify_res : Result[@verify.VerifyReport, String] = Ok(
    @verify.verify_model(exported, min_opset~, max_opset~),
  ) catch {
    e => Err(Show::to_string(e))
  }
  let back_verify = match back_verify_res {
    Ok(report) => verify_ok_json(report)
    Err(msg) => Json({ "ok": Json(false), "error": Json(msg) })
  }
  let back_wire = @proto.encode_model(exported)
  let back_wire_len = back_wire.length()
  let back_ops : Array[Json] = []
  for node in back_graph.node {
    back_ops.push(Json(node.op_type))
  }
  let model_fields : Map[String, Json] = Map([])
  model_fields["name"] = Json(back_graph.name)
  model_fields["ir_version"] = Json(exported.ir_version.to_int())
  model_fields["opset"] = opset_json(exported)
  model_fields["node_count"] = Json(back_graph.node.length())
  model_fields["nodes"] = nodes_json(back_graph.node)
  model_fields["inputs"] = values_json(back_graph.input)
  model_fields["outputs"] = values_json(back_graph.output)
  model_fields["ops"] = Json(back_ops)
  let back_fields : Map[String, Json] = Map([])
  back_fields["model"] = Json(model_fields)
  back_fields["verify"] = back_verify
  back_fields["wire_len"] = Json(back_wire_len)
  let again_res : Result[@lower.LoweredGraph, String] = Ok(
    @lower.to_ggml(exported),
  ) catch {
    e => Err(Show::to_string(e))
  }
  back_fields["relowered"] = match again_res {
    Ok(again) =>
      Json({
        "ok": Json(true),
        "node_count": Json(again.graph.len()),
        "ops": Json(
          again.graph.nodes().map(fn(step) { Json(step.op().name()) }),
        ),
      })
    Err(msg) => Json({ "ok": Json(false), "error": Json(msg) })
  }
  let fields : Map[String, Json] = Map([])
  let named_outputs : Array[Json] = []
  for name, t in lowered.outputs {
    named_outputs.push(
      Json({
        "name": Json(name),
        "shape": Json(ggml_dims(t.ne())),
        "dtype": Json(Show::to_string(t.dtype())),
      }),
    )
  }
  let named_inputs : Array[Json] = []
  for name, t in lowered.inputs {
    named_inputs.push(
      Json({
        "name": Json(name),
        "shape": Json(ggml_dims(t.ne())),
        "dtype": Json(Show::to_string(t.dtype())),
      }),
    )
  }
  let ggml_fields : Map[String, Json] = Map([])
  ggml_fields["node_count"] = Json(lowered.graph.len())
  ggml_fields["nodes"] = json_field(ggml, "nodes")
  ggml_fields["inputs"] = json_field(ggml, "inputs")
  ggml_fields["outputs"] = json_field(ggml, "outputs")
  ggml_fields["summary"] = Json(lowered.graph.summary())
  ggml_fields["named_inputs"] = Json(named_inputs)
  ggml_fields["named_outputs"] = Json(named_outputs)
  fields["ok"] = Json(true)
  fields["ggml"] = Json(ggml_fields)
  fields["back"] = Json(back_fields)
  Json(fields)
}

///|
fn json_field(value : Json, key : String) -> Json {
  let empty : Array[Json] = []
  match value {
    Object(fields) =>
      match fields.get(key) {
        Some(v) => v
        None => Json(empty)
      }
    _ => Json(empty)
  }
}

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
