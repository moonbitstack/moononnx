// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Inferred element type and dimensions of one graph value; dynamic dimensions appear as `-1`.
#derive(Eq, @debug.Debug)
pub(all) struct ShapeInfo {
  dtype : @proto.DataType
  dims : Array[Int64]
}

///|
/// Result of `verify_model`: effective ONNX opset, inferred shapes by value name, and node count.
pub struct VerifyReport {
  opset : Int64
  shapes : Map[String, ShapeInfo]
  node_count : Int32
}

///|
fn extract_shape(vi : @proto.ValueInfoProto) -> ShapeInfo? {
  match vi.type_ {
    Some(tp) =>
      match tp.tensor_type {
        Some(tt) => {
          let dims : Array[Int64] = []
          match tt.shape {
            Some(sh) =>
              for d in sh.dim {
                match d {
                  @proto.Value(v) => dims.push(v)
                  @proto.Param(_) => dims.push(-1L)
                }
              }
            None => ()
          }
          Some({ dtype: tt.elem_type, dims, })
        }
        None => None
      }
    None => None
  }
}

///|
fn infer_node_shapes(
  node : @proto.NodeProto,
  shapes : Map[String, ShapeInfo],
  initializers : Map[String, @proto.TensorProto],
) -> Array[ShapeInfo] raise @proto.Refused {
  let in_shapes : Array[ShapeInfo] = []
  for name in node.input {
    if name == "" {
      continue
    }
    match shapes.get(name) {
      Some(s) => in_shapes.push(s)
      None =>
        raise @proto.Refused(
          "node \"\{node.op_type}\" reads unknown value \"\{name}\"",
        )
    }
  }
  match node.op_type {
    "MatMul" => {
      if in_shapes.length() != 2 {
        raise @proto.Refused("MatMul requires 2 inputs")
      }
      let a = in_shapes[0]
      let b = in_shapes[1]
      if a.dims.length() < 2 || b.dims.length() < 2 {
        raise @proto.Refused("MatMul inputs must be at least 2D")
      }
      let k_a = a.dims[a.dims.length() - 1]
      let k_b = b.dims[b.dims.length() - 2]
      if k_a > 0L && k_b > 0L && k_a != k_b {
        raise @proto.Refused(
          "MatMul inner dimension mismatch: \{k_a} != \{k_b}",
        )
      }
      let out_dims : Array[Int64] = []
      for i in 0..<(a.dims.length() - 1) {
        out_dims.push(a.dims[i])
      }
      out_dims.push(b.dims[b.dims.length() - 1])
      [{ dtype: a.dtype, dims: out_dims, }]
    }
    "Gemm" => {
      if in_shapes.length() < 2 || in_shapes.length() > 3 {
        raise @proto.Refused("Gemm requires 2 or 3 inputs")
      }
      let a = in_shapes[0]
      let b = in_shapes[1]
      if a.dims.length() != 2 || b.dims.length() != 2 {
        raise @proto.Refused("Gemm inputs A and B must be 2D")
      }
      let trans_a = match node.attr("transA") {
        Some(at) => at.i != 0L
        None => false
      }
      let trans_b = match node.attr("transB") {
        Some(at) => at.i != 0L
        None => false
      }
      let m = if trans_a { a.dims[1] } else { a.dims[0] }
      let k_a = if trans_a { a.dims[0] } else { a.dims[1] }
      let k_b = if trans_b { b.dims[1] } else { b.dims[0] }
      let n = if trans_b { b.dims[0] } else { b.dims[1] }
      if k_a > 0L && k_b > 0L && k_a != k_b {
        raise @proto.Refused("Gemm inner dimension mismatch: \{k_a} != \{k_b}")
      }
      [{ dtype: a.dtype, dims: [m, n], }]
    }
    "Add" | "Sub" | "Mul" | "Div" => {
      if in_shapes.length() != 2 {
        raise @proto.Refused("\{node.op_type} requires 2 inputs")
      }
      let a = in_shapes[0]
      let b = in_shapes[1]
      if a.dims.length() != b.dims.length() {
        // Allow 1D trailing broadcast if last dim matches
        if !(b.dims.length() == 1 &&
          a.dims.length() >= 1 &&
          b.dims[0] == a.dims[a.dims.length() - 1]) {
          raise @proto.Refused(
            "\{node.op_type} rank mismatch: \{a.dims.length()} vs \{b.dims.length()}",
          )
        }
      }
      [{ dtype: a.dtype, dims: a.dims.copy(), }]
    }
    "Relu"
    | "Exp"
    | "Log"
    | "Tanh"
    | "Neg"
    | "Sqrt"
    | "Sigmoid"
    | "Gelu"
    | "Silu"
    | "Softmax"
    | "LayerNormalization"
    | "RmsNormalization"
    | "Identity" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("\{node.op_type} requires at least 1 input")
      }
      [in_shapes[0]]
    }
    "Cast" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("Cast requires 1 input")
      }
      let to_dt = match node.attr("to") {
        Some(at) => @proto.DataType::of(at.i.to_int())
        None => in_shapes[0].dtype
      }
      [{ dtype: to_dt, dims: in_shapes[0].dims.copy(), }]
    }
    "Transpose" => {
      if in_shapes.length() != 1 {
        raise @proto.Refused("Transpose requires 1 input")
      }
      let a = in_shapes[0]
      let rank = a.dims.length()
      let perm = match node.attr("perm") {
        Some(at) => at.ints
        None => Array::makei(rank, fn(i) { (rank - 1 - i).to_int64() })
      }
      if perm.length() != rank {
        raise @proto.Refused(
          "Transpose perm length \{perm.length()} != rank \{rank}",
        )
      }
      let out_dims = Array::makei(rank, fn(i) { a.dims[perm[i].to_int()] })
      [{ dtype: a.dtype, dims: out_dims, }]
    }
    "Reshape" => {
      if node.input.length() != 2 {
        raise @proto.Refused("Reshape requires 2 inputs")
      }
      let a = in_shapes[0]
      let dims = match initializers.get(node.input[1]) {
        Some(t) => t.to_i64_array()
        None => []
      }
      [{ dtype: a.dtype, dims, }]
    }
    "ReduceSum" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("ReduceSum requires at least 1 input")
      }
      let a = in_shapes[0]
      let keepdims = match node.attr("keepdims") {
        Some(at) => at.i != 0L
        None => true
      }
      let axes = match node.attr("axes") {
        Some(at) => at.ints
        None =>
          if node.input.length() > 1 {
            match initializers.get(node.input[1]) {
              Some(t) => t.to_i64_array()
              None => [0L]
            }
          } else {
            [0L]
          }
      }
      let out_dims : Array[Int64] = []
      for i, d in a.dims {
        let mut is_red = false
        for ax in axes {
          let norm_ax = if ax < 0L {
            ax + a.dims.length().to_int64()
          } else {
            ax
          }
          if norm_ax == i.to_int64() {
            is_red = true
          }
        }
        if is_red {
          if keepdims {
            out_dims.push(1L)
          }
        } else {
          out_dims.push(d)
        }
      }
      if out_dims.is_empty() {
        out_dims.push(1L)
      }
      [{ dtype: a.dtype, dims: out_dims, }]
    }
    "ArgMax" => {
      if in_shapes.length() != 1 {
        raise @proto.Refused("ArgMax requires 1 input")
      }
      let a = in_shapes[0]
      let axis_raw = match node.attr("axis") {
        Some(at) => at.i
        None => 0L
      }
      let axis = if axis_raw < 0L {
        axis_raw + a.dims.length().to_int64()
      } else {
        axis_raw
      }
      let keepdims = match node.attr("keepdims") {
        Some(at) => at.i != 0L
        None => true
      }
      let out_dims : Array[Int64] = []
      for i, d in a.dims {
        if i.to_int64() == axis {
          if keepdims {
            out_dims.push(1L)
          }
        } else {
          out_dims.push(d)
        }
      }
      if out_dims.is_empty() {
        out_dims.push(1L)
      }
      [{ dtype: @proto.Int64, dims: out_dims, }]
    }
    "Gather" => {
      if in_shapes.length() != 2 {
        raise @proto.Refused("Gather requires 2 inputs")
      }
      let data = in_shapes[0]
      let idx = in_shapes[1]
      let out_dims = idx.dims.copy()
      for i in 1..<data.dims.length() {
        out_dims.push(data.dims[i])
      }
      [{ dtype: data.dtype, dims: out_dims, }]
    }
    _ =>
      // Custom/unknown ops carry first input shape by default if outputs == 1.
      Array::make(
        node.output.length(),
        if in_shapes.is_empty() {
          { dtype: @proto.Float, dims: [], }
        } else {
          in_shapes[0]
        },
      )
  }
}

///|
/// Verifies ONNX IR version, opset bounds, topological SSA order, and tensor
/// shapes/dtypes across the graph.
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
