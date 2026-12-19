// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// ONNX `TensorProto.DataType` enum codes.
#derive(Eq, @debug.Debug)
pub(all) enum DataType {
  Undefined
  Float
  Uint8
  Int8
  Uint16
  Int16
  Int32
  Int64
  Str
  Bool
  Float16
  Double
  Uint32
  Uint64
  BFloat16
  Float8E4M3Fn
  Float8E5M2
}

///|
/// Returns the ONNX `TensorProto.DataType` numeric code.
pub fn DataType::code(self : DataType) -> Int32 {
  match self {
    Undefined => 0
    Float => 1
    Uint8 => 2
    Int8 => 3
    Uint16 => 4
    Int16 => 5
    Int32 => 6
    Int64 => 7
    Str => 8
    Bool => 9
    Float16 => 10
    Double => 11
    Uint32 => 12
    Uint64 => 13
    BFloat16 => 16
    Float8E4M3Fn => 17
    Float8E5M2 => 19
  }
}

///|
/// Maps a `TensorProto.DataType` code to `DataType`; unknown codes are refused.
pub fn DataType::of(code : Int32) -> DataType raise Refused {
  match code {
    0 => Undefined
    1 => Float
    2 => Uint8
    3 => Int8
    4 => Uint16
    5 => Int16
    6 => Int32
    7 => Int64
    8 => Str
    9 => Bool
    10 => Float16
    11 => Double
    12 => Uint32
    13 => Uint64
    16 => BFloat16
    17 => Float8E4M3Fn
    19 => Float8E5M2
    _ => raise Refused("unsupported ONNX TensorProto.DataType code \{code}")
  }
}

///|
/// Returns the storage width of one element in bytes; `Undefined` and `Str` report 0.
pub fn DataType::elem_bytes(self : DataType) -> Int32 {
  match self {
    Undefined | Str => 0
    Uint8 | Int8 | Bool | Float8E4M3Fn | Float8E5M2 => 1
    Uint16 | Int16 | Float16 | BFloat16 => 2
    Float | Int32 | Uint32 => 4
    Int64 | Uint64 | Double => 8
  }
}

///|
pub impl Show for DataType with fn output(self, logger) {
  let s = match self {
    Undefined => "UNDEFINED"
    Float => "FLOAT"
    Uint8 => "UINT8"
    Int8 => "INT8"
    Uint16 => "UINT16"
    Int16 => "INT16"
    Int32 => "INT32"
    Int64 => "INT64"
    Str => "STRING"
    Bool => "BOOL"
    Float16 => "FLOAT16"
    Double => "DOUBLE"
    Uint32 => "UINT32"
    Uint64 => "UINT64"
    BFloat16 => "BFLOAT16"
    Float8E4M3Fn => "FLOAT8E4M3FN"
    Float8E5M2 => "FLOAT8E5M2"
  }
  logger.write_string(s)
}

///|
/// ONNX `AttributeProto.AttributeType` enum codes.
#derive(Eq, @debug.Debug)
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
/// A tensor dimension: either a fixed integer `Value` or a symbolic `Param` name.
#derive(Eq, @debug.Debug)
pub(all) enum Dim {
  Value(Int64)
  Param(String)
}

///|
/// The repeated dimensions of a tensor shape (`TensorShapeProto.dim`).
#derive(Eq, @debug.Debug)
pub(all) struct TensorShapeProto {
  dim : Array[Dim]
}

///|
/// Element type and optional shape of a tensor type.
#derive(Eq, @debug.Debug)
pub(all) struct TensorTypeProto {
  elem_type : DataType
  shape : TensorShapeProto?
}

///|
/// Wrapper for ONNX value types; only `tensor_type` is represented.
#derive(Eq, @debug.Debug)
pub(all) struct TypeProto {
  tensor_type : TensorTypeProto?
}

///|
/// Name, type and documentation of a graph input, output or intermediate value (`ValueInfoProto`).
#derive(Eq, @debug.Debug)
pub(all) struct ValueInfoProto {
  name : String
  type_ : TypeProto?
  doc_string : String
}

///|
/// Builds a tensor-typed value with a fixed integer dimension list.
pub fn ValueInfoProto::tensor(
  name : String,
  dtype : DataType,
  dims : Array[Int64],
) -> ValueInfoProto {
  let d = Array::makei(dims.length(), fn(i) { Value(dims[i]) })
  {
    name,
    type_: Some({
      tensor_type: Some({ elem_type: dtype, shape: Some({ dim: d, }), }),
    }),
    doc_string: "",
  }
}

///|
/// An ONNX tensor initializer or constant: dimensions, element type, and float, integer or raw payloads.
#derive(Eq, @debug.Debug)
pub(all) struct TensorProto {
  dims : Array[Int64]
  data_type : DataType
  float_data : Array[Float]
  int32_data : Array[Int32]
  int64_data : Array[Int64]
  double_data : Array[Double]
  raw_data : Bytes
  name : String
  doc_string : String
}

///|
/// Creates a tensor with no dimensions and `Undefined` element type.
pub fn TensorProto::empty() -> TensorProto {
  {
    dims: [],
    data_type: DataType::Undefined,
    float_data: [],
    int32_data: [],
    int64_data: [],
    double_data: [],
    raw_data: b"",
    name: "",
    doc_string: "",
  }
}

///|
/// Builds a `FLOAT` tensor from a flat `data` array in row-major order.
pub fn TensorProto::from_f32(
  name~ : String,
  dims~ : Array[Int64],
  data~ : Array[Float],
) -> TensorProto {
  let buf = Buffer(capacity=data.length() * 4)
  for v in data {
    @fixed.write_f32(buf, v, order=@fixed.Little)
  }
  {
    ..TensorProto::empty(),
    dims: dims.copy(),
    data_type: Float,
    raw_data: buf.to_bytes(),
    name,
  }
}

///|
/// Builds an `INT32` tensor from a flat `data` array.
pub fn TensorProto::from_i32(
  name~ : String,
  dims~ : Array[Int64],
  data~ : Array[Int32],
) -> TensorProto {
  let buf = Buffer(capacity=data.length() * 4)
  for v in data {
    @fixed.write_i32(buf, v, order=@fixed.Little)
  }
  {
    ..TensorProto::empty(),
    dims: dims.copy(),
    data_type: Int32,
    raw_data: buf.to_bytes(),
    name,
  }
}

///|
/// Builds an `INT64` tensor from a flat `data` array.
pub fn TensorProto::from_i64(
  name~ : String,
  dims~ : Array[Int64],
  data~ : Array[Int64],
) -> TensorProto {
  let buf = Buffer(capacity=data.length() * 8)
  for v in data {
    @fixed.write_i64(buf, v, order=@fixed.Little)
  }
  {
    ..TensorProto::empty(),
    dims: dims.copy(),
    data_type: Int64,
    raw_data: buf.to_bytes(),
    name,
  }
}

///|
/// Returns the product of `dims`, or 0 when `dims` is empty.
pub fn TensorProto::n_elements(self : TensorProto) -> Int64 {
  if self.dims.is_empty() {
    return 0L
  }
  let mut acc = 1L
  for d in self.dims {
    acc = acc * d
  }
  acc
}

///|
/// Reads the payload as floats from `float_data` or packed `raw_data`; refuses other element types.
pub fn TensorProto::to_f32_array(
  self : TensorProto,
) -> Array[Float] raise Refused {
  if self.data_type != Float {
    raise Refused(
      "TensorProto \"\{self.name}\" has dtype \{self.data_type}, expected FLOAT",
    )
  }
  if !self.float_data.is_empty() {
    return self.float_data.copy()
  }
  if self.raw_data.length() % 4 != 0 {
    raise Refused(
      "TensorProto \"\{self.name}\" raw_data length not multiple of 4",
    )
  }
  let count = self.raw_data.length() / 4
  let cur = @slice.Cursor::of(self.raw_data[:])
  let out = Array::make(count, 0.0F)
  for i in 0..<count {
    out[i] = cur.read_f32(order=@fixed.Little) catch {
      err => raise Refused(Show::to_string(err))
    }
  }
  out
}

///|
/// Reads the payload as 32-bit integers from `int32_data` or `raw_data`; refuses other element types.
pub fn TensorProto::to_i32_array(
  self : TensorProto,
) -> Array[Int32] raise Refused {
  if self.data_type != Int32 {
    raise Refused(
      "TensorProto \"\{self.name}\" has dtype \{self.data_type}, expected INT32",
    )
  }
  if !self.int32_data.is_empty() {
    return self.int32_data.copy()
  }
  if self.raw_data.length() % 4 != 0 {
    raise Refused(
      "TensorProto \"\{self.name}\" raw_data length not multiple of 4",
    )
  }
  let count = self.raw_data.length() / 4
  let cur = @slice.Cursor::of(self.raw_data[:])
  let out = Array::make(count, 0)
  for i in 0..<count {
    out[i] = cur.read_i32(order=@fixed.Little) catch {
      err => raise Refused(Show::to_string(err))
    }
  }
  out
}

///|
/// Reads the payload as 64-bit integers from `int64_data`, `int32_data` or `raw_data`; refuses other element types.
pub fn TensorProto::to_i64_array(
  self : TensorProto,
) -> Array[Int64] raise Refused {
  if self.data_type != Int64 {
    raise Refused(
      "TensorProto \"\{self.name}\" has dtype \{self.data_type}, expected INT64",
    )
  }
  if !self.int64_data.is_empty() {
    return self.int64_data.copy()
  }
  if self.raw_data.length() % 8 != 0 {
    raise Refused(
      "TensorProto \"\{self.name}\" raw_data length not multiple of 8",
    )
  }
  let count = self.raw_data.length() / 8
  let cur = @slice.Cursor::of(self.raw_data[:])
  let out = Array::make(count, 0L)
  for i in 0..<count {
    out[i] = cur.read_i64(order=@fixed.Little) catch {
      err => raise Refused(Show::to_string(err))
    }
  }
  out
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
/// One operator invocation: op type, domain, inputs, outputs, optional name and attributes.
#derive(Eq, @debug.Debug)
pub(all) struct NodeProto {
  input : Array[String]
  output : Array[String]
  name : String
  op_type : String
  domain : String
  attribute : Array[AttributeProto]
  doc_string : String
}

///|
/// Builds a node from its `op_type`, `input` and `output` names; `name`, `domain` and `attribute` default to empty.
pub fn NodeProto::new(
  op_type~ : String,
  input~ : Array[String],
  output~ : Array[String],
  name~ : String = "",
  domain~ : String = "",
  attribute~ : Array[AttributeProto] = [],
) -> NodeProto {
  { input, output, name, op_type, domain, attribute, doc_string: "", }
}

///|
/// Looks up an attribute by `key`; returns `None` when the node has no such attribute.
pub fn NodeProto::attr(self : NodeProto, key : String) -> AttributeProto? {
  for a in self.attribute {
    if a.name == key {
      return Some(a)
    }
  }
  None
}

///|
/// An ONNX graph: its nodes, initializers, inputs, outputs, value info and name.
#derive(Eq, @debug.Debug)
pub(all) struct GraphProto {
  node : Array[NodeProto]
  name : String
  initializer : Array[TensorProto]
  input : Array[ValueInfoProto]
  output : Array[ValueInfoProto]
  value_info : Array[ValueInfoProto]
  doc_string : String
}

///|
/// Creates an empty graph with an optional `name`.
pub fn GraphProto::empty(name~ : String = "") -> GraphProto {
  {
    node: [],
    name,
    initializer: [],
    input: [],
    output: [],
    value_info: [],
    doc_string: "",
  }
}

///|
/// Domain and version of one imported ONNX opset.
#derive(Eq, @debug.Debug)
pub(all) struct OpsetId {
  domain : String
  version : Int64
}

///|
/// A key/value metadata entry attached to a model (`StringStringEntryProto`).
#derive(Eq, @debug.Debug)
pub(all) struct StringPair {
  key : String
  value : String
}

///|
/// A complete ONNX model: IR version, imported opsets, producer metadata, the graph and metadata properties.
#derive(Eq, @debug.Debug)
pub(all) struct ModelProto {
  ir_version : Int64
  opset_import : Array[OpsetId]
  producer_name : String
  producer_version : String
  domain : String
  model_version : Int64
  doc_string : String
  graph : GraphProto?
  metadata_props : Array[StringPair]
}

///|
/// Builds a model around a required `graph`, defaulting to IR v10, an `ai.onnx` opset of 21, producer `moononnx` and its producer version.
pub fn ModelProto::new(
  graph~ : GraphProto,
  ir_version~ : Int64 = 10L,
  opset_version~ : Int64 = 21L,
  producer_name~ : String = "moononnx",
  producer_version~ : String = "0.0.1",
) -> ModelProto {
  {
    ir_version,
    opset_import: [{ domain: "", version: opset_version, }],
    producer_name,
    producer_version,
    domain: "",
    model_version: 1L,
    doc_string: "",
    graph: Some(graph),
    metadata_props: [],
  }
}
