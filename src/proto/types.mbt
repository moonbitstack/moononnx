// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
/// Map value type (`TypeProto.Map`).
#derive(Eq, @debug.Debug)
pub(all) struct MapTypeProto {
  key_type : DataType
  value_type : TypeProto?
}

///|
/// Wrapper for ONNX value types (`tensor_type`, `sequence_type`, `map_type`, `optional_type`).
#derive(Eq, @debug.Debug)
pub(all) struct TypeProto {
  tensor_type : TensorTypeProto?
  sequence_type : TypeProto?
  map_type : MapTypeProto?
  optional_type : TypeProto?
}

///|
/// Builds a tensor `TypeProto`.
pub fn TypeProto::tensor(tt : TensorTypeProto) -> TypeProto {
  {
    tensor_type: Some(tt),
    sequence_type: None,
    map_type: None,
    optional_type: None,
  }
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
    type_: Some(
      TypeProto::tensor({ elem_type: dtype, shape: Some({ dim: d, }), }),
    ),
    doc_string: "",
  }
}

///|
/// Builds a tensor-typed value with symbolic or static dimensions.
pub fn ValueInfoProto::symbolic(
  name : String,
  dtype : DataType,
  dims : Array[Dim],
) -> ValueInfoProto {
  {
    name,
    type_: Some(
      TypeProto::tensor({
        elem_type: dtype,
        shape: Some({ dim: dims.copy(), }),
      }),
    ),
    doc_string: "",
  }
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
/// Looks up an initializer tensor by name.
#alias("_[_]")
pub fn GraphProto::initializer_by_name(
  self : GraphProto,
  name : String,
) -> TensorProto? {
  for t in self.initializer {
    if t.name == name {
      return Some(t)
    }
  }
  None
}

///|
/// Iterates over graph nodes in topological order.
pub fn GraphProto::iter(self : GraphProto) -> Iter[NodeProto] {
  self.node.iter()
}

///|
/// Model-local ONNX function definition (`FunctionProto`, IR v8+).
#derive(Eq, @debug.Debug)
pub(all) struct FunctionProto {
  name : String
  input : Array[String]
  output : Array[String]
  attribute : Array[String]
  node : Array[NodeProto]
  opset_import : Array[OpsetId]
  domain : String
  doc_string : String
}

///|
/// Creates an empty `FunctionProto`.
pub fn FunctionProto::empty(name~ : String = "") -> FunctionProto {
  {
    name,
    input: [],
    output: [],
    attribute: [],
    node: [],
    opset_import: [],
    domain: "",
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
/// A complete ONNX model: IR version, imported opsets, producer metadata, graph, metadata properties and functions.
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
  functions : Array[FunctionProto]
}

///|
/// Builds a model around a required `graph`, defaulting to IR v10, an `ai.onnx` opset of 21, producer `moononnx` and its producer version.
pub fn ModelProto::new(
  graph~ : GraphProto,
  ir_version~ : Int64 = 10L,
  opset_version~ : Int64 = 21L,
  producer_name~ : String = "moononnx",
  producer_version~ : String = "0.1.7",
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
    functions: [],
  }
}
