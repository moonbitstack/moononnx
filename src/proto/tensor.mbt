// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// ONNX `TensorProto.DataType` enum codes (IR v10+).
#derive(Eq, Compare, Hash, @debug.Debug)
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
  Float8E4M3FnUZ
  Float8E5M2
  Float8E5M2FnUZ
  Uint4
  Int4
  Float4E2M1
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
    Float8E4M3FnUZ => 18
    Float8E5M2 => 19
    Float8E5M2FnUZ => 20
    Uint4 => 21
    Int4 => 22
    Float4E2M1 => 23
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
    18 => Float8E4M3FnUZ
    19 => Float8E5M2
    20 => Float8E5M2FnUZ
    21 => Uint4
    22 => Int4
    23 => Float4E2M1
    _ => raise Refused("unsupported ONNX TensorProto.DataType code \{code}")
  }
}

///|
/// Returns the storage width of one element in bytes; sub-byte types report 1, `Undefined` and `Str` report 0.
pub fn DataType::elem_bytes(self : DataType) -> Int32 {
  match self {
    Undefined | Str => 0
    Uint8
    | Int8
    | Bool
    | Float8E4M3Fn
    | Float8E4M3FnUZ
    | Float8E5M2
    | Float8E5M2FnUZ
    | Uint4
    | Int4
    | Float4E2M1 => 1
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
    Float8E4M3FnUZ => "FLOAT8E4M3FNUZ"
    Float8E5M2 => "FLOAT8E5M2"
    Float8E5M2FnUZ => "FLOAT8E5M2FNUZ"
    Uint4 => "UINT4"
    Int4 => "INT4"
    Float4E2M1 => "FLOAT4E2M1"
  }
  logger.write_string(s)
}

///|
/// An ONNX tensor initializer or constant: dimensions, element type, inline or external payloads.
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
  data_location : Int32
  external_data : Array[StringPair]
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
    data_location: 0,
    external_data: [],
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
/// Reads the payload as 64-bit integers from `int64_data` or `raw_data`; refuses other element types.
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
/// Extracts an `ExternalData` descriptor when `data_location == 1`.
pub fn TensorProto::external_descriptor(
  self : TensorProto,
) -> ExternalData? raise Refused {
  if self.data_location != 1 {
    return None
  }
  let mut location = ""
  let mut offset = 0L
  let mut length = 0L
  for pair in self.external_data {
    match pair.key {
      "location" => location = pair.value
      "offset" =>
        offset = parse_i64_decimal(pair.value) catch {
          _ => raise Refused("invalid external_data offset \"\{pair.value}\"")
        }
      "length" =>
        length = parse_i64_decimal(pair.value) catch {
          _ => raise Refused("invalid external_data length \"\{pair.value}\"")
        }
      _ => ()
    }
  }
  validate_external_location(location)
  Some({ location, offset, length, })
}

///|
fn parse_i64_decimal(s : String) -> Int64 raise Refused {
  if s == "" {
    raise Refused("empty integer")
  }
  let mut acc = 0L
  for ch in s {
    if ch < '0' || ch > '9' {
      raise Refused("non-digit in integer")
    }
    acc = acc * 10L + (ch.to_int() - '0'.to_int()).to_int64()
  }
  acc
}

///|
/// ONNX sparse tensor (`SparseTensorProto`).
#derive(Eq, @debug.Debug)
pub(all) struct SparseTensorProto {
  values : TensorProto?
  indices : TensorProto?
  dims : Array[Int64]
}
