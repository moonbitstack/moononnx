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
    | "RMSNormalization"
    | "RotaryEmbedding"
    | "Identity" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("\{node.op_type} requires at least 1 input")
      }
      [in_shapes[0]]
    }
    "Attention" => {
      if in_shapes.length() < 3 {
        raise @proto.Refused("Attention requires at least 3 inputs")
      }
      let q = in_shapes[0]
      let v = in_shapes[2]
      let out_dims = q.dims.copy()
      if out_dims.length() >= 2 && v.dims.length() >= 2 {
        out_dims[out_dims.length() - 1] = v.dims[v.dims.length() - 1]
      }
      [{ dtype: q.dtype, dims: out_dims, }]
    }
    "GridSample" => {
      if in_shapes.length() < 2 {
        raise @proto.Refused("GridSample requires 2 inputs")
      }
      let x = in_shapes[0]
      let grid = in_shapes[1]
      if x.dims.length() == 4 && grid.dims.length() == 4 {
        [
          {
            dtype: x.dtype,
            dims: [x.dims[0], x.dims[1], grid.dims[1], grid.dims[2]],
          },
        ]
      } else {
        [x]
      }
    }
    "Resize" => {
      if in_shapes.is_empty() {
        raise @proto.Refused("Resize requires at least 1 input")
      }
      let x = in_shapes[0]
      let out_dims = x.dims.copy()
      if node.input.length() >= 4 && node.input[3] != "" {
        match initializers.get(node.input[3]) {
          Some(sz) => {
            let arr = sz.to_i64_array() catch { _ => [] }
            if arr.length() == out_dims.length() {
              return [{ dtype: x.dtype, dims: arr, }]
            }
          }
          None => ()
        }
      }
      [{ dtype: x.dtype, dims: out_dims, }]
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
      [
        {
          dtype: a.dtype,
          dims: Array::makei(rank, fn(i) { a.dims[perm[i].to_int()] }),
        },
      ]
    }
    "Reshape" => infer_reshape(node, in_shapes, initializers)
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
    "Conv" | "MaxPool" | "AveragePool" => infer_conv_pool(node, in_shapes)
    "Concat" => infer_concat(node, in_shapes)
    "ReduceSum" | "ReduceMean" => infer_reduce(node, in_shapes, initializers)
    "ArgMax" => infer_argmax(node, in_shapes)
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
