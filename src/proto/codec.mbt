// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn write_submsg(
  buf : @buffer.Buffer,
  field : Int32,
  write_fn : (@buffer.Buffer) -> Unit,
) -> Unit {
  let sub = Buffer()
  write_fn(sub)
  @wire.append_tag(buf, field, @wire.LengthDelimited)
  @wire.append_bytes(buf, sub.to_bytes()[:])
}

///|
fn encode_opset(buf : @buffer.Buffer, op : OpsetId) -> Unit {
  if op.domain != "" {
    @wire.append_tag(buf, 1, @wire.LengthDelimited)
    @wire.append_string(buf, op.domain)
  }
  if op.version != 0L {
    @wire.append_tag(buf, 2, @wire.Varint)
    @wire.append_varint(buf, op.version.reinterpret_as_uint64())
  }
}

///|
fn encode_string_pair(buf : @buffer.Buffer, pair : StringPair) -> Unit {
  if pair.key != "" {
    @wire.append_tag(buf, 1, @wire.LengthDelimited)
    @wire.append_string(buf, pair.key)
  }
  if pair.value != "" {
    @wire.append_tag(buf, 2, @wire.LengthDelimited)
    @wire.append_string(buf, pair.value)
  }
}

///|
fn encode_dim(buf : @buffer.Buffer, dim : Dim) -> Unit {
  match dim {
    Value(v) => {
      @wire.append_tag(buf, 1, @wire.Varint)
      @wire.append_varint(buf, v.reinterpret_as_uint64())
    }
    Param(p) => {
      @wire.append_tag(buf, 2, @wire.LengthDelimited)
      @wire.append_string(buf, p)
    }
  }
}

///|
fn encode_shape(buf : @buffer.Buffer, shape : TensorShapeProto) -> Unit {
  for d in shape.dim {
    write_submsg(buf, 1, fn(sub) { encode_dim(sub, d) })
  }
}

///|
fn encode_tensor_type(buf : @buffer.Buffer, tt : TensorTypeProto) -> Unit {
  if tt.elem_type != DataType::Undefined {
    @wire.append_tag(buf, 1, @wire.Varint)
    @wire.append_varint(
      buf,
      tt.elem_type.code().to_int64().reinterpret_as_uint64(),
    )
  }
  match tt.shape {
    Some(sh) => write_submsg(buf, 2, fn(sub) { encode_shape(sub, sh) })
    None => ()
  }
}

///|
fn encode_type_proto(buf : @buffer.Buffer, tp : TypeProto) -> Unit {
  match tp.tensor_type {
    Some(tt) => write_submsg(buf, 1, fn(sub) { encode_tensor_type(sub, tt) })
    None => ()
  }
}

///|
fn encode_value_info(buf : @buffer.Buffer, vi : ValueInfoProto) -> Unit {
  if vi.name != "" {
    @wire.append_tag(buf, 1, @wire.LengthDelimited)
    @wire.append_string(buf, vi.name)
  }
  match vi.type_ {
    Some(tp) => write_submsg(buf, 2, fn(sub) { encode_type_proto(sub, tp) })
    None => ()
  }
  if vi.doc_string != "" {
    @wire.append_tag(buf, 3, @wire.LengthDelimited)
    @wire.append_string(buf, vi.doc_string)
  }
}

///|
fn encode_tensor_proto(buf : @buffer.Buffer, t : TensorProto) -> Unit {
  if !t.dims.is_empty() {
    let sub = Buffer()
    for d in t.dims {
      @wire.append_varint(sub, d.reinterpret_as_uint64())
    }
    @wire.append_tag(buf, 1, @wire.LengthDelimited)
    @wire.append_bytes(buf, sub.to_bytes()[:])
  }
  if t.data_type != DataType::Undefined {
    @wire.append_tag(buf, 2, @wire.Varint)
    @wire.append_varint(
      buf,
      t.data_type.code().to_int64().reinterpret_as_uint64(),
    )
  }
  if !t.float_data.is_empty() {
    let sub = Buffer()
    for f in t.float_data {
      @wire.append_fixed32(sub, f.reinterpret_as_uint())
    }
    @wire.append_tag(buf, 4, @wire.LengthDelimited)
    @wire.append_bytes(buf, sub.to_bytes()[:])
  }
  if !t.int32_data.is_empty() {
    let sub = Buffer()
    for v in t.int32_data {
      @wire.append_varint(sub, v.to_int64().reinterpret_as_uint64())
    }
    @wire.append_tag(buf, 5, @wire.LengthDelimited)
    @wire.append_bytes(buf, sub.to_bytes()[:])
  }
  if !t.int64_data.is_empty() {
    let sub = Buffer()
    for v in t.int64_data {
      @wire.append_varint(sub, v.reinterpret_as_uint64())
    }
    @wire.append_tag(buf, 7, @wire.LengthDelimited)
    @wire.append_bytes(buf, sub.to_bytes()[:])
  }
  if t.name != "" {
    @wire.append_tag(buf, 8, @wire.LengthDelimited)
    @wire.append_string(buf, t.name)
  }
  if !t.raw_data.is_empty() {
    @wire.append_tag(buf, 9, @wire.LengthDelimited)
    @wire.append_bytes(buf, t.raw_data[:])
  }
  if !t.double_data.is_empty() {
    let sub = Buffer()
    for d in t.double_data {
      @wire.append_fixed64(sub, d.reinterpret_as_uint64())
    }
    @wire.append_tag(buf, 10, @wire.LengthDelimited)
    @wire.append_bytes(buf, sub.to_bytes()[:])
  }
  if t.doc_string != "" {
    @wire.append_tag(buf, 12, @wire.LengthDelimited)
    @wire.append_string(buf, t.doc_string)
  }
}

///|
fn encode_attr(buf : @buffer.Buffer, a : AttributeProto) -> Unit {
  if a.name != "" {
    @wire.append_tag(buf, 1, @wire.LengthDelimited)
    @wire.append_string(buf, a.name)
  }
  if a.attr_type == Float || a.f != 0.0F {
    @wire.append_tag(buf, 2, @wire.Fixed32)
    @wire.append_fixed32(buf, a.f.reinterpret_as_uint())
  }
  if a.attr_type == Int || a.i != 0L {
    @wire.append_tag(buf, 3, @wire.Varint)
    @wire.append_varint(buf, a.i.reinterpret_as_uint64())
  }
  if !a.s.is_empty() {
    @wire.append_tag(buf, 4, @wire.LengthDelimited)
    @wire.append_bytes(buf, a.s[:])
  }
  match a.t {
    Some(t) => write_submsg(buf, 5, fn(sub) { encode_tensor_proto(sub, t) })
    None => ()
  }
  match a.g {
    Some(g) => write_submsg(buf, 6, fn(sub) { encode_graph(sub, g) })
    None => ()
  }
  if !a.floats.is_empty() {
    let sub = Buffer()
    for v in a.floats {
      @wire.append_fixed32(sub, v.reinterpret_as_uint())
    }
    @wire.append_tag(buf, 7, @wire.LengthDelimited)
    @wire.append_bytes(buf, sub.to_bytes()[:])
  }
  if !a.ints.is_empty() {
    let sub = Buffer()
    for v in a.ints {
      @wire.append_varint(sub, v.reinterpret_as_uint64())
    }
    @wire.append_tag(buf, 8, @wire.LengthDelimited)
    @wire.append_bytes(buf, sub.to_bytes()[:])
  }
  for s in a.strings {
    @wire.append_tag(buf, 9, @wire.LengthDelimited)
    @wire.append_bytes(buf, s[:])
  }
  if a.doc_string != "" {
    @wire.append_tag(buf, 13, @wire.LengthDelimited)
    @wire.append_string(buf, a.doc_string)
  }
  if a.attr_type != AttrType::Undefined {
    @wire.append_tag(buf, 20, @wire.Varint)
    @wire.append_varint(
      buf,
      a.attr_type.code().to_int64().reinterpret_as_uint64(),
    )
  }
}

///|
fn encode_node(buf : @buffer.Buffer, n : NodeProto) -> Unit {
  for inp in n.input {
    @wire.append_tag(buf, 1, @wire.LengthDelimited)
    @wire.append_string(buf, inp)
  }
  for out in n.output {
    @wire.append_tag(buf, 2, @wire.LengthDelimited)
    @wire.append_string(buf, out)
  }
  if n.name != "" {
    @wire.append_tag(buf, 3, @wire.LengthDelimited)
    @wire.append_string(buf, n.name)
  }
  if n.op_type != "" {
    @wire.append_tag(buf, 4, @wire.LengthDelimited)
    @wire.append_string(buf, n.op_type)
  }
  for attr in n.attribute {
    write_submsg(buf, 5, fn(sub) { encode_attr(sub, attr) })
  }
  if n.doc_string != "" {
    @wire.append_tag(buf, 6, @wire.LengthDelimited)
    @wire.append_string(buf, n.doc_string)
  }
  if n.domain != "" {
    @wire.append_tag(buf, 7, @wire.LengthDelimited)
    @wire.append_string(buf, n.domain)
  }
}

///|
fn encode_graph(buf : @buffer.Buffer, g : GraphProto) -> Unit {
  for n in g.node {
    write_submsg(buf, 1, fn(sub) { encode_node(sub, n) })
  }
  if g.name != "" {
    @wire.append_tag(buf, 2, @wire.LengthDelimited)
    @wire.append_string(buf, g.name)
  }
  for init in g.initializer {
    write_submsg(buf, 5, fn(sub) { encode_tensor_proto(sub, init) })
  }
  if g.doc_string != "" {
    @wire.append_tag(buf, 10, @wire.LengthDelimited)
    @wire.append_string(buf, g.doc_string)
  }
  for inp in g.input {
    write_submsg(buf, 11, fn(sub) { encode_value_info(sub, inp) })
  }
  for out in g.output {
    write_submsg(buf, 12, fn(sub) { encode_value_info(sub, out) })
  }
  for vi in g.value_info {
    write_submsg(buf, 13, fn(sub) { encode_value_info(sub, vi) })
  }
}

///|
/// Serializes an ONNX `ModelProto` into standard protobuf wire bytes.
pub fn encode_model(model : ModelProto) -> Bytes {
  let buf = Buffer()
  if model.ir_version != 0L {
    @wire.append_tag(buf, 1, @wire.Varint)
    @wire.append_varint(buf, model.ir_version.reinterpret_as_uint64())
  }
  if model.producer_name != "" {
    @wire.append_tag(buf, 2, @wire.LengthDelimited)
    @wire.append_string(buf, model.producer_name)
  }
  if model.producer_version != "" {
    @wire.append_tag(buf, 3, @wire.LengthDelimited)
    @wire.append_string(buf, model.producer_version)
  }
  if model.domain != "" {
    @wire.append_tag(buf, 4, @wire.LengthDelimited)
    @wire.append_string(buf, model.domain)
  }
  if model.model_version != 0L {
    @wire.append_tag(buf, 5, @wire.Varint)
    @wire.append_varint(buf, model.model_version.reinterpret_as_uint64())
  }
  if model.doc_string != "" {
    @wire.append_tag(buf, 6, @wire.LengthDelimited)
    @wire.append_string(buf, model.doc_string)
  }
  match model.graph {
    Some(g) => write_submsg(buf, 7, fn(sub) { encode_graph(sub, g) })
    None => ()
  }
  for op in model.opset_import {
    write_submsg(buf, 8, fn(sub) { encode_opset(sub, op) })
  }
  for kv in model.metadata_props {
    write_submsg(buf, 14, fn(sub) { encode_string_pair(sub, kv) })
  }
  buf.to_bytes()
}

///|
fn wire_err(err : @wire.Refused) -> Refused {
  Refused("protobuf wire error: \{Show::to_string(err)}")
}

///|
fn skip_wire_value(
  bytes : BytesView,
  wt : @wire.WireType,
  at~ : Int32,
  limit~ : Int32,
) -> Int32 raise Refused {
  match wt {
    @wire.Varint => {
      let (_, n) = @wire.consume_varint(bytes, at~, limit~) catch {
        e => raise wire_err(e)
      }
      n
    }
    @wire.Fixed64 => {
      let (_, n) = @wire.consume_fixed64(bytes, at~, limit~) catch {
        e => raise wire_err(e)
      }
      n
    }
    @wire.LengthDelimited => {
      let (_, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
        e => raise wire_err(e)
      }
      n
    }
    @wire.Fixed32 => {
      let (_, n) = @wire.consume_fixed32(bytes, at~, limit~) catch {
        e => raise wire_err(e)
      }
      n
    }
    _ => raise Refused("unsupported protobuf group wire type")
  }
}

///|
fn check_depth(depth : Int32, max_depth : Int32) -> Unit raise Refused {
  if depth > max_depth {
    raise Refused("ONNX protobuf nesting depth \{depth} exceeded \{max_depth}")
  }
}

///|
fn decode_opset(bytes : BytesView) -> OpsetId raise Refused {
  let mut domain = ""
  let mut version = 0L
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        domain = v
        at = n
      }
      2 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        version = v.reinterpret_as_int64()
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { domain, version, }
}

///|
fn decode_string_pair(bytes : BytesView) -> StringPair raise Refused {
  let mut key = ""
  let mut value = ""
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        key = v
        at = n
      }
      2 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        value = v
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { key, value, }
}

///|
fn decode_dim(bytes : BytesView) -> Dim raise Refused {
  let mut dim : Dim = Value(0L)
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        dim = Value(v.reinterpret_as_int64())
        at = n
      }
      2 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        dim = Param(v)
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  dim
}

///|
fn decode_shape(bytes : BytesView) -> TensorShapeProto raise Refused {
  let dim : Array[Dim] = []
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        dim.push(decode_dim(sub))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { dim, }
}

///|
fn decode_tensor_type(bytes : BytesView) -> TensorTypeProto raise Refused {
  let mut elem_type = DataType::Undefined
  let mut shape : TensorShapeProto? = None
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        elem_type = DataType::of(v.to_int())
        at = n
      }
      2 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        shape = Some(decode_shape(sub))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { elem_type, shape, }
}

///|
fn decode_type_proto(bytes : BytesView) -> TypeProto raise Refused {
  let mut tensor_type : TensorTypeProto? = None
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        tensor_type = Some(decode_tensor_type(sub))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { tensor_type, }
}

///|
fn decode_value_info(bytes : BytesView) -> ValueInfoProto raise Refused {
  let mut name = ""
  let mut type_ : TypeProto? = None
  let mut doc_string = ""
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        name = v
        at = n
      }
      2 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        type_ = Some(decode_type_proto(sub))
        at = n
      }
      3 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        doc_string = v
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { name, type_, doc_string, }
}

///|
fn decode_packed_varints(
  bytes : BytesView,
  out : Array[Int64],
) -> Unit raise Refused {
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    out.push(v.reinterpret_as_int64())
    at = n
  }
}

///|
fn decode_packed_i32s(
  bytes : BytesView,
  out : Array[Int32],
) -> Unit raise Refused {
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    out.push(v.to_int())
    at = n
  }
}

///|
fn decode_packed_f32s(
  bytes : BytesView,
  out : Array[Float],
) -> Unit raise Refused {
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (v, n) = @wire.consume_fixed32(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    out.push(Float::reinterpret_from_uint(v))
    at = n
  }
}

///|
fn decode_packed_f64s(
  bytes : BytesView,
  out : Array[Double],
) -> Unit raise Refused {
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (v, n) = @wire.consume_fixed64(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    out.push(v.reinterpret_as_double())
    at = n
  }
}

///|
fn decode_tensor_proto(bytes : BytesView) -> TensorProto raise Refused {
  let dims : Array[Int64] = []
  let mut data_type = DataType::Undefined
  let float_data : Array[Float] = []
  let int32_data : Array[Int32] = []
  let int64_data : Array[Int64] = []
  let double_data : Array[Double] = []
  let mut raw_data = b""
  let mut name = ""
  let mut doc_string = ""
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 =>
        if wt == @wire.LengthDelimited {
          let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          decode_packed_varints(sub, dims)
          at = n
        } else {
          let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          dims.push(v.reinterpret_as_int64())
          at = n
        }
      2 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        data_type = DataType::of(v.to_int())
        at = n
      }
      4 =>
        if wt == @wire.LengthDelimited {
          let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          decode_packed_f32s(sub, float_data)
          at = n
        } else {
          let (v, n) = @wire.consume_fixed32(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          float_data.push(Float::reinterpret_from_uint(v))
          at = n
        }
      5 =>
        if wt == @wire.LengthDelimited {
          let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          decode_packed_i32s(sub, int32_data)
          at = n
        } else {
          let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          int32_data.push(v.to_int())
          at = n
        }
      7 =>
        if wt == @wire.LengthDelimited {
          let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          decode_packed_varints(sub, int64_data)
          at = n
        } else {
          let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          int64_data.push(v.reinterpret_as_int64())
          at = n
        }
      8 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        name = v
        at = n
      }
      9 => {
        let (v, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        raw_data = v.to_owned()
        at = n
      }
      10 =>
        if wt == @wire.LengthDelimited {
          let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          decode_packed_f64s(sub, double_data)
          at = n
        } else {
          let (v, n) = @wire.consume_fixed64(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          double_data.push(v.reinterpret_as_double())
          at = n
        }
      12 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        doc_string = v
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  {
    dims,
    data_type,
    float_data,
    int32_data,
    int64_data,
    double_data,
    raw_data,
    name,
    doc_string,
  }
}

///|
fn decode_attr(
  bytes : BytesView,
  depth : Int32,
  max_depth : Int32,
) -> AttributeProto raise Refused {
  check_depth(depth, max_depth)
  let mut name = ""
  let mut attr_type = AttrType::Undefined
  let mut f = 0.0F
  let mut i = 0L
  let mut s = b""
  let mut t : TensorProto? = None
  let mut g : GraphProto? = None
  let floats : Array[Float] = []
  let ints : Array[Int64] = []
  let strings : Array[Bytes] = []
  let mut doc_string = ""
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        name = v
        at = n
      }
      2 => {
        let (v, n) = @wire.consume_fixed32(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        f = Float::reinterpret_from_uint(v)
        at = n
      }
      3 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        i = v.reinterpret_as_int64()
        at = n
      }
      4 => {
        let (v, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        s = v.to_owned()
        at = n
      }
      5 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        t = Some(decode_tensor_proto(sub))
        at = n
      }
      6 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        g = Some(decode_graph(sub, depth + 1, max_depth))
        at = n
      }
      7 =>
        if wt == @wire.LengthDelimited {
          let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          decode_packed_f32s(sub, floats)
          at = n
        } else {
          let (v, n) = @wire.consume_fixed32(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          floats.push(Float::reinterpret_from_uint(v))
          at = n
        }
      8 =>
        if wt == @wire.LengthDelimited {
          let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          decode_packed_varints(sub, ints)
          at = n
        } else {
          let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
            e => raise wire_err(e)
          }
          ints.push(v.reinterpret_as_int64())
          at = n
        }
      9 => {
        let (v, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        strings.push(v.to_owned())
        at = n
      }
      13 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        doc_string = v
        at = n
      }
      20 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        attr_type = AttrType::of(v.to_int())
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { name, attr_type, f, i, s, t, g, floats, ints, strings, doc_string, }
}

///|
fn decode_node(
  bytes : BytesView,
  depth : Int32,
  max_depth : Int32,
) -> NodeProto raise Refused {
  check_depth(depth, max_depth)
  let input : Array[String] = []
  let output : Array[String] = []
  let mut name = ""
  let mut op_type = ""
  let mut domain = ""
  let attribute : Array[AttributeProto] = []
  let mut doc_string = ""
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        input.push(v)
        at = n
      }
      2 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        output.push(v)
        at = n
      }
      3 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        name = v
        at = n
      }
      4 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        op_type = v
        at = n
      }
      5 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        attribute.push(decode_attr(sub, depth + 1, max_depth))
        at = n
      }
      6 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        doc_string = v
        at = n
      }
      7 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        domain = v
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { input, output, name, op_type, domain, attribute, doc_string, }
}

///|
fn decode_graph(
  bytes : BytesView,
  depth : Int32,
  max_depth : Int32,
) -> GraphProto raise Refused {
  check_depth(depth, max_depth)
  let node : Array[NodeProto] = []
  let mut name = ""
  let initializer : Array[TensorProto] = []
  let input : Array[ValueInfoProto] = []
  let output : Array[ValueInfoProto] = []
  let value_info : Array[ValueInfoProto] = []
  let mut doc_string = ""
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        node.push(decode_node(sub, depth + 1, max_depth))
        at = n
      }
      2 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        name = v
        at = n
      }
      5 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        initializer.push(decode_tensor_proto(sub))
        at = n
      }
      10 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        doc_string = v
        at = n
      }
      11 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        input.push(decode_value_info(sub))
        at = n
      }
      12 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        output.push(decode_value_info(sub))
        at = n
      }
      13 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        value_info.push(decode_value_info(sub))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { node, name, initializer, input, output, value_info, doc_string, }
}

///|
/// Decodes standard ONNX protobuf wire bytes into a `ModelProto`.
pub fn decode_model(
  bytes : BytesView,
  max_depth~ : Int32 = 32,
) -> ModelProto raise Refused {
  let mut ir_version = 0L
  let opset_import : Array[OpsetId] = []
  let mut producer_name = ""
  let mut producer_version = ""
  let mut domain = ""
  let mut model_version = 0L
  let mut doc_string = ""
  let mut graph : GraphProto? = None
  let metadata_props : Array[StringPair] = []
  let mut at = 0
  let limit = bytes.length()
  while at < limit {
    let (field, wt, next) = @wire.consume_tag(bytes, at~, limit~) catch {
      e => raise wire_err(e)
    }
    at = next
    match field {
      1 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        ir_version = v.reinterpret_as_int64()
        at = n
      }
      2 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        producer_name = v
        at = n
      }
      3 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        producer_version = v
        at = n
      }
      4 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        domain = v
        at = n
      }
      5 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        model_version = v.reinterpret_as_int64()
        at = n
      }
      6 => {
        let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        doc_string = v
        at = n
      }
      7 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        graph = Some(decode_graph(sub, 1, max_depth))
        at = n
      }
      8 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        opset_import.push(decode_opset(sub))
        at = n
      }
      14 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        metadata_props.push(decode_string_pair(sub))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  {
    ir_version,
    opset_import,
    producer_name,
    producer_version,
    domain,
    model_version,
    doc_string,
    graph,
    metadata_props,
  }
}
