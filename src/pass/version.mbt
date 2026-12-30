// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Upgrades legacy ONNX opset 11–17 graphs toward opset 18–22 by migrating
/// attribute-encoded parameters (`axes`, `split`, `pads`, `min`, `max`) into
/// constant input `TensorProto` initializers.
pub fn upgrade_opset(
  model : @proto.ModelProto,
  target_opset~ : Int64 = 21L,
) -> @proto.ModelProto raise @proto.Refused {
  if target_opset < 18L || target_opset > 24L {
    raise @proto.Refused(
      "upgrade_opset target \{target_opset} outside [18, 24]",
    )
  }
  let graph = match model.graph {
    Some(g) => g
    None => return model
  }
  let new_inits = graph.initializer.copy()
  let new_nodes : Array[@proto.NodeProto] = []
  let mut seq = 0

  for node in graph.node {
    let inputs = node.input.copy()
    let attrs : Array[@proto.AttributeProto] = []
    match node.op_type {
      "Squeeze"
      | "Unsqueeze"
      | "ReduceSum"
      | "ReduceMean"
      | "ReduceMax"
      | "ReduceMin" =>
        for a in node.attribute {
          if a.name == "axes" && inputs.length() == 1 {
            let t_name = "_up_axes_\{seq}"
            seq = seq + 1
            new_inits.push(
              @proto.TensorProto::from_i64(
                name=t_name,
                dims=[a.ints.length().to_int64()],
                data=a.ints.copy(),
              ),
            )
            inputs.push(t_name)
          } else {
            attrs.push(a)
          }
        }
      "Split" =>
        for a in node.attribute {
          if a.name == "split" && inputs.length() == 1 {
            let t_name = "_up_split_\{seq}"
            seq = seq + 1
            new_inits.push(
              @proto.TensorProto::from_i64(
                name=t_name,
                dims=[a.ints.length().to_int64()],
                data=a.ints.copy(),
              ),
            )
            inputs.push(t_name)
          } else {
            attrs.push(a)
          }
        }
      "Pad" =>
        for a in node.attribute {
          if a.name == "pads" && inputs.length() == 1 {
            let t_name = "_up_pads_\{seq}"
            seq = seq + 1
            new_inits.push(
              @proto.TensorProto::from_i64(
                name=t_name,
                dims=[a.ints.length().to_int64()],
                data=a.ints.copy(),
              ),
            )
            inputs.push(t_name)
          } else {
            attrs.push(a)
          }
        }
      "Clip" => {
        let mut lo : Float? = None
        let mut hi : Float? = None
        for a in node.attribute {
          if a.name == "min" {
            lo = Some(a.f)
          } else if a.name == "max" {
            hi = Some(a.f)
          } else {
            attrs.push(a)
          }
        }
        if inputs.length() == 1 && (lo is Some(_) || hi is Some(_)) {
          match lo {
            Some(v) => {
              let t_name = "_up_min_\{seq}"
              seq = seq + 1
              new_inits.push(
                @proto.TensorProto::from_f32(name=t_name, dims=[1L], data=[v]),
              )
              inputs.push(t_name)
            }
            None => inputs.push("")
          }
          match hi {
            Some(v) => {
              let t_name = "_up_max_\{seq}"
              seq = seq + 1
              new_inits.push(
                @proto.TensorProto::from_f32(name=t_name, dims=[1L], data=[v]),
              )
              inputs.push(t_name)
            }
            None => ()
          }
        }
      }
      _ =>
        for a in node.attribute {
          attrs.push(a)
        }
    }
    new_nodes.push({ ..node, input: inputs, attribute: attrs, })
  }

  let new_opsets : Array[@proto.OpsetId] = []
  let mut updated = false
  for op in model.opset_import {
    if op.domain == "" || op.domain == "ai.onnx" {
      new_opsets.push({ domain: op.domain, version: target_opset, })
      updated = true
    } else {
      new_opsets.push(op)
    }
  }
  if !updated {
    new_opsets.push({ domain: "", version: target_opset, })
  }
  {
    ..model,
    opset_import: new_opsets,
    graph: Some({ ..graph, node: new_nodes, initializer: new_inits, }),
  }
}
