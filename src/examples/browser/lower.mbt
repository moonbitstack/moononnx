// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
