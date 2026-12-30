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
fn encode_map_type(buf : @buffer.Buffer, mt : MapTypeProto) -> Unit {
  if mt.key_type != DataType::Undefined {
    @wire.append_tag(buf, 1, @wire.Varint)
    @wire.append_varint(
      buf,
      mt.key_type.code().to_int64().reinterpret_as_uint64(),
    )
  }
  match mt.value_type {
    Some(vt) => write_submsg(buf, 2, fn(sub) { encode_type_proto(sub, vt) })
    None => ()
  }
}

///|
fn encode_type_proto(buf : @buffer.Buffer, tp : TypeProto) -> Unit {
  match tp.tensor_type {
    Some(tt) => write_submsg(buf, 1, fn(sub) { encode_tensor_type(sub, tt) })
    None => ()
  }
  match tp.sequence_type {
    Some(elem) =>
      write_submsg(buf, 4, fn(sub) {
        write_submsg(sub, 1, fn(inner) { encode_type_proto(inner, elem) })
      })
    None => ()
  }
  match tp.map_type {
    Some(mt) => write_submsg(buf, 5, fn(sub) { encode_map_type(sub, mt) })
    None => ()
  }
  match tp.optional_type {
    Some(elem) =>
      write_submsg(buf, 9, fn(sub) {
        write_submsg(sub, 1, fn(inner) { encode_type_proto(inner, elem) })
      })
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
  for kv in t.external_data {
    write_submsg(buf, 13, fn(sub) { encode_string_pair(sub, kv) })
  }
  if t.data_location != 0 {
    @wire.append_tag(buf, 14, @wire.Varint)
    @wire.append_varint(buf, t.data_location.to_int64().reinterpret_as_uint64())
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
fn encode_function(buf : @buffer.Buffer, f : FunctionProto) -> Unit {
  if f.name != "" {
    @wire.append_tag(buf, 1, @wire.LengthDelimited)
    @wire.append_string(buf, f.name)
  }
  for inp in f.input {
    @wire.append_tag(buf, 4, @wire.LengthDelimited)
    @wire.append_string(buf, inp)
  }
  for out in f.output {
    @wire.append_tag(buf, 5, @wire.LengthDelimited)
    @wire.append_string(buf, out)
  }
  for a in f.attribute {
    @wire.append_tag(buf, 6, @wire.LengthDelimited)
    @wire.append_string(buf, a)
  }
  for n in f.node {
    write_submsg(buf, 7, fn(sub) { encode_node(sub, n) })
  }
  if f.doc_string != "" {
    @wire.append_tag(buf, 8, @wire.LengthDelimited)
    @wire.append_string(buf, f.doc_string)
  }
  for op in f.opset_import {
    write_submsg(buf, 9, fn(sub) { encode_opset(sub, op) })
  }
  if f.domain != "" {
    @wire.append_tag(buf, 10, @wire.LengthDelimited)
    @wire.append_string(buf, f.domain)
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
  for f in model.functions {
    write_submsg(buf, 25, fn(sub) { encode_function(sub, f) })
  }
  buf.to_bytes()
}
