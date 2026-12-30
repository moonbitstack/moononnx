// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Result of `verify_model`: effective ONNX opset, inferred shapes by value name, and node count.
pub struct VerifyReport {
  opset : Int64
  shapes : Map[String, ShapeInfo]
  node_count : Int32
}

///|
/// Looks up the inferred `ShapeInfo` for a tensor value name.
#alias("_[_]")
pub fn VerifyReport::shape(self : VerifyReport, name : String) -> ShapeInfo? {
  self.shapes.get(name)
}

///|
fn check_function_acyclic(
  funcs : Array[@proto.FunctionProto],
) -> Unit raise @proto.Refused {
  let func_map : Map[String, @proto.FunctionProto] = Map([])
  for f in funcs {
    if f.name == "" {
      raise @proto.Refused("FunctionProto name must not be empty")
    }
    if func_map.contains(f.name) {
      raise @proto.Refused("duplicate FunctionProto \"\{f.name}\"")
    }
    func_map[f.name] = f
  }
  let state : Map[String, Int32] = Map([]) // 1=visiting, 2=done
  fn dfs(name : String) -> Unit raise @proto.Refused {
    match state.get(name) {
      Some(2) => return
      Some(1) =>
        raise @proto.Refused(
          "recursive cycle detected in FunctionProto \"\{name}\"",
        )
      _ => ()
    }
    state[name] = 1
    match func_map.get(name) {
      Some(f) => {
        let local_vals : Map[String, Bool] = Map([])
        for inp in f.input {
          local_vals[inp] = true
        }
        for n in f.node {
          if func_map.contains(n.op_type) {
            dfs(n.op_type)
          }
          for inp in n.input {
            if inp != "" && !local_vals.contains(inp) {
              raise @proto.Refused(
                "FunctionProto \"\{f.name}\" node \"\{n.op_type}\" reads undefined value \"\{inp}\"",
              )
            }
          }
          for out in n.output {
            if out != "" {
              if local_vals.contains(out) {
                raise @proto.Refused(
                  "FunctionProto \"\{f.name}\" has duplicate SSA output \"\{out}\"",
                )
              }
              local_vals[out] = true
            }
          }
        }
      }
      None => ()
    }
    state[name] = 2
  }

  for f in funcs {
    dfs(f.name)
  }
}

///|
fn check_op_attrs(
  node : @proto.NodeProto,
  opset : Int64,
) -> Unit raise @proto.Refused {
  match node.op_type {
    "Cast" =>
      if node.attr("to") is None {
        raise @proto.Refused(
          "Cast node \"\{node.name}\" requires attribute \"to\"",
        )
      }
    "GroupNormalization" =>
      if opset >= 18L && node.attr("num_groups") is None {
        raise @proto.Refused(
          "GroupNormalization node \"\{node.name}\" requires attribute \"num_groups\"",
        )
      }
    "Einsum" =>
      if node.attr("equation") is None {
        raise @proto.Refused(
          "Einsum node \"\{node.name}\" requires attribute \"equation\"",
        )
      }
    "Attention" =>
      if node.input.length() < 3 {
        raise @proto.Refused(
          "Attention node \"\{node.name}\" requires at least 3 inputs (Q, K, V)",
        )
      }
    "RotaryEmbedding" =>
      if node.input.length() < 3 {
        raise @proto.Refused(
          "RotaryEmbedding node \"\{node.name}\" requires at least 3 inputs (X, cos, sin)",
        )
      }
    _ => ()
  }
}

///|
/// Verifies ONNX IR version, opset bounds, local functions, topological SSA order,
/// and tensor shapes/dtypes across the graph.
pub fn verify_model(
  model : @proto.ModelProto,
  min_opset~ : Int64 = 7L,
  max_opset~ : Int64 = 24L,
) -> VerifyReport raise @proto.Refused {
  if model.ir_version < 3L {
    raise @proto.Refused(
      "unsupported ONNX ir_version \{model.ir_version} (need >= 3)",
    )
  }
  let mut opset = 0L
  for op in model.opset_import {
    if op.domain == "" || op.domain == "ai.onnx" {
      opset = op.version
    }
  }
  if opset < min_opset || opset > max_opset {
    raise @proto.Refused(
      "ONNX opset \{opset} outside supported range [\{min_opset}, \{max_opset}]",
    )
  }
  if !model.functions.is_empty() {
    check_function_acyclic(model.functions)
  }
  let graph = match model.graph {
    Some(g) => g
    None => raise @proto.Refused("ModelProto has no graph")
  }
  let shapes : Map[String, ShapeInfo] = Map([])
  let initializers : Map[String, @proto.TensorProto] = Map([])
  for init in graph.initializer {
    initializers[init.name] = init
    shapes[init.name] = { dtype: init.data_type, dims: init.dims.copy(), }
  }
  for inp in graph.input {
    match extract_shape(inp) {
      Some(s) => shapes[inp.name] = s
      None =>
        if !shapes.contains(inp.name) {
          shapes[inp.name] = { dtype: @proto.Float, dims: [], }
        }
    }
  }
  for node in graph.node {
    check_op_attrs(node, opset)
    let out_shapes = infer_node_shapes(node, shapes, initializers)
    for i, out_name in node.output {
      if out_name == "" {
        continue
      }
      if shapes.contains(out_name) {
        raise @proto.Refused("duplicate SSA output name \"\{out_name}\"")
      }
      let s = if i < out_shapes.length() {
        out_shapes[i]
      } else {
        { dtype: @proto.Float, dims: [], }
      }
      shapes[out_name] = s
    }
  }
  for out in graph.output {
    if !shapes.contains(out.name) {
      raise @proto.Refused("graph output \"\{out.name}\" is never produced")
    }
  }
  { opset, shapes, node_count: graph.node.length(), }
}
