// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn infer_reshape(
  node : @proto.NodeProto,
  in_shapes : Array[ShapeInfo],
  initializers : Map[String, @proto.TensorProto],
) -> Array[ShapeInfo] raise @proto.Refused {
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

///|
fn infer_conv_pool(
  node : @proto.NodeProto,
  in_shapes : Array[ShapeInfo],
) -> Array[ShapeInfo] raise @proto.Refused {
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

///|
fn infer_concat(
  node : @proto.NodeProto,
  in_shapes : Array[ShapeInfo],
) -> Array[ShapeInfo] raise @proto.Refused {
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

///|
fn infer_reduce(
  node : @proto.NodeProto,
  in_shapes : Array[ShapeInfo],
  initializers : Map[String, @proto.TensorProto],
) -> Array[ShapeInfo] raise @proto.Refused {
  if in_shapes.is_empty() {
    raise @proto.Refused("\{node.op_type} requires at least 1 input")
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
      let norm_ax = if ax < 0L { ax + a.dims.length().to_int64() } else { ax }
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

///|
fn infer_argmax(
  node : @proto.NodeProto,
  in_shapes : Array[ShapeInfo],
) -> Array[ShapeInfo] raise @proto.Refused {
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
