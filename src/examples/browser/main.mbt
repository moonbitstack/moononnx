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
