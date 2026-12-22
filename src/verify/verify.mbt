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
      let raw = match initializers.get(node.input[1]) {
        Some(t) => t.to_i64_array()
        None => []
      }
      let dims : Array[Int64] = []
      let mut total_in = 1L
      let mut known_in = true
      for d in a.dims {
        if d <= 0L {
          known_in = false
        } else {
          total_in = total_in * d
        }
      }
      let mut neg_idx = -1
      let mut known_out = 1L
      for i, rd in raw {
        if rd == 0L {
          let copied = if i < a.dims.length() { a.dims[i] } else { -1L }
          dims.push(copied)
          if copied > 0L {
            known_out = known_out * copied
          } else {
            known_in = false
          }
        } else if rd == -1L {
          neg_idx = i
          dims.push(-1L)
        } else {
          dims.push(rd)
          known_out = known_out * rd
        }
      }
      if neg_idx >= 0 && known_in && known_out > 0L {
        dims[neg_idx] = total_in / known_out
      }
      [{ dtype: a.dtype, dims, }]
    }
    "Clamp"
    | "Where"
    | "Dropout"
    | "BatchNormalization"
    | "GroupNormalization"
    | "QuantizeLinear"
    | "DequantizeLinear"
    | "Scaler" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("\{node.op_type} requires at least 1 input")
      }
      let target = if node.op_type == "Where" && in_shapes.length() >= 2 {
        in_shapes[1]
      } else {
        in_shapes[0]
      }
      [{ dtype: target.dtype, dims: target.dims.copy(), }]
    }
    "GlobalAveragePool" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("GlobalAveragePool requires 1 input")
      }
      let a = in_shapes[0]
      let out_dims = a.dims.copy()
      for i in 2..<out_dims.length() {
        out_dims[i] = 1L
      }
      [{ dtype: a.dtype, dims: out_dims, }]
    }
    "Conv" | "MaxPool" | "AveragePool" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("\{node.op_type} requires at least 1 input")
      }
      let x = in_shapes[0]
      let out_dims = x.dims.copy()
      if node.op_type == "Conv" &&
        in_shapes.length() >= 2 &&
        in_shapes[1].dims.length() >= 1 &&
        out_dims.length() >= 2 {
        out_dims[1] = in_shapes[1].dims[0]
      }
      let strides = match node.attr("strides") {
        Some(at) => at.ints
        None => [1L, 1L]
      }
      let pads = match node.attr("pads") {
        Some(at) => at.ints
        None => [0L, 0L, 0L, 0L]
      }
      let ks = match node.attr("kernel_shape") {
        Some(at) => at.ints
        None =>
          if node.op_type == "Conv" &&
            in_shapes.length() >= 2 &&
            in_shapes[1].dims.length() >= 4 {
            [in_shapes[1].dims[2], in_shapes[1].dims[3]]
          } else {
            [1L, 1L]
          }
      }
      let spatial = out_dims.length() - 2
      if spatial >= 1 {
        for s in 0..<spatial {
          let in_d = x.dims[2 + s]
          if in_d > 0L {
            let st = if s < strides.length() { strides[s] } else { 1L }
            let k = if s < ks.length() { ks[s] } else { 1L }
            let p0 = if s < pads.length() { pads[s] } else { 0L }
            let p1 = if s + spatial < pads.length() {
              pads[s + spatial]
            } else {
              p0
            }
            out_dims[2 + s] = (in_d + p0 + p1 - k) / st + 1L
          }
        }
      }
      [{ dtype: x.dtype, dims: out_dims, }]
    }
    "Concat" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("Concat requires at least 1 input")
      }
      let first = in_shapes[0]
      let rank = first.dims.length()
      let ax_raw = match node.attr("axis") {
        Some(at) => at.i
        None => 0L
      }
      let ax = (if ax_raw < 0L { ax_raw + rank.to_int64() } else { ax_raw }).to_int()
      let out_dims = first.dims.copy()
      if ax >= 0 && ax < rank {
        let mut sum = 0L
        let mut all_pos = true
        for s in in_shapes {
          if ax < s.dims.length() && s.dims[ax] > 0L {
            sum = sum + s.dims[ax]
          } else {
            all_pos = false
          }
        }
        out_dims[ax] = if all_pos { sum } else { -1L }
      }
      [{ dtype: first.dtype, dims: out_dims, }]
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

///|
/// Runs `verify_model` and returns a copy of `model` with inferred tensor
/// shapes/dtypes populated in `graph.value_info`.
pub fn infer_shapes(
  model : @proto.ModelProto,
) -> @proto.ModelProto raise @proto.Refused {
  let report = verify_model(model)
  let graph = model.graph.unwrap()
  let value_info : Array[@proto.ValueInfoProto] = []
  let seen : Map[String, Bool] = Map([])
  for vi in graph.value_info {
    seen[vi.name] = true
    match report.shapes.get(vi.name) {
      Some(s) =>
        value_info.push(@proto.ValueInfoProto::tensor(vi.name, s.dtype, s.dims))
      None => value_info.push(vi)
    }
  }
  for inp in graph.input {
    seen[inp.name] = true
  }
  for out in graph.output {
    seen[out.name] = true
  }
  for init in graph.initializer {
    seen[init.name] = true
  }
  for entry in report.shapes {
    let (name, info) = entry
    if !seen.contains(name) {
      value_info.push(
        @proto.ValueInfoProto::tensor(name, info.dtype, info.dims),
      )
    }
  }
  { ..model, graph: Some({ ..graph, value_info, }), }
}
