// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// ONNX `AttributeProto.AttributeType` enum codes.
#derive(Eq, Compare, Hash, @debug.Debug)
pub(all) enum AttrType {
  Undefined
  Float
  Int
  Str
  Tensor
  Graph
  Floats
  Ints
  Strings
  Tensors
  Graphs
}

///|
/// Returns the ONNX `AttributeProto.AttributeType` numeric code for this attribute type.
pub fn AttrType::code(self : AttrType) -> Int32 {
  match self {
    Undefined => 0
    Float => 1
    Int => 2
    Str => 3
    Tensor => 4
    Graph => 5
    Floats => 6
    Ints => 7
    Strings => 8
    Tensors => 9
    Graphs => 10
  }
}

///|
/// Maps a wire attribute-type code to `AttrType`; unknown codes decode as `Undefined`.
pub fn AttrType::of(code : Int32) -> AttrType {
  match code {
    1 => Float
    2 => Int
    3 => Str
    4 => Tensor
    5 => Graph
    6 => Floats
    7 => Ints
    8 => Strings
    9 => Tensors
    10 => Graphs
    _ => Undefined
  }
}

///|
/// One operator attribute: its name and type plus the typed value field(s) for that type.
#derive(Eq, @debug.Debug)
pub(all) struct AttributeProto {
  name : String
  attr_type : AttrType
  f : Float
  i : Int64
  s : Bytes
  t : TensorProto?
  g : GraphProto?
  floats : Array[Float]
  ints : Array[Int64]
  strings : Array[Bytes]
  doc_string : String
}

///|
/// Creates an `Undefined` attribute carrying only its name.
pub fn AttributeProto::empty(name : String) -> AttributeProto {
  {
    name,
    attr_type: AttrType::Undefined,
    f: 0.0F,
    i: 0L,
    s: b"",
    t: None,
    g: None,
    floats: [],
    ints: [],
    strings: [],
    doc_string: "",
  }
}

///|
/// Creates a `FLOAT` attribute.
pub fn AttributeProto::float(name : String, value : Float) -> AttributeProto {
  { ..AttributeProto::empty(name), attr_type: Float, f: value, }
}

///|
/// Creates an `INT` attribute.
pub fn AttributeProto::int(name : String, value : Int64) -> AttributeProto {
  { ..AttributeProto::empty(name), attr_type: Int, i: value, }
}

///|
/// Creates a `STRING` attribute from UTF-8 text.
pub fn AttributeProto::string(name : String, value : String) -> AttributeProto {
  let buf = Buffer(capacity=value.length())
  buf.write_string_utf8(value)
  { ..AttributeProto::empty(name), attr_type: Str, s: buf.to_bytes(), }
}

///|
/// Creates an `INTS` attribute.
pub fn AttributeProto::ints(
  name : String,
  values : Array[Int64],
) -> AttributeProto {
  { ..AttributeProto::empty(name), attr_type: Ints, ints: values.copy(), }
}

///|
/// Creates a `FLOATS` attribute.
pub fn AttributeProto::floats(
  name : String,
  values : Array[Float],
) -> AttributeProto {
  { ..AttributeProto::empty(name), attr_type: Floats, floats: values.copy(), }
}

///|
/// Creates a `TENSOR` attribute holding a `TensorProto`.
pub fn AttributeProto::tensor(
  name : String,
  value : TensorProto,
) -> AttributeProto {
  { ..AttributeProto::empty(name), attr_type: Tensor, t: Some(value), }
}

///|
/// Creates a `GRAPH` attribute holding a subgraph `GraphProto`.
pub fn AttributeProto::graph(
  name : String,
  value : GraphProto,
) -> AttributeProto {
  { ..AttributeProto::empty(name), attr_type: Graph, g: Some(value), }
}
