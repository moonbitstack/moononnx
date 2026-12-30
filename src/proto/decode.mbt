// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Structural decode limits merged via `@moonknob.Merge` (`Preset < Config < Flat`).
#derive(Eq, @debug.Debug)
pub(all) struct DecodeLimits {
  max_depth : Int32
  max_nodes : Int32
  max_initializers : Int32
  max_string_bytes : Int32
}

///|
/// Default safe decode limits for ONNX protobuf parsing.
pub let decode_limits : DecodeLimits = {
  max_depth: 32,
  max_nodes: 100000,
  max_initializers: 100000,
  max_string_bytes: 16777216,
}

///|
/// Resolves `DecodeLimits` using `@moonknob.Merge` precedence.
pub fn DecodeLimits::resolve(
  config? : DecodeLimits,
  max_depth? : Int32,
  max_nodes? : Int32,
  max_initializers? : Int32,
  max_string_bytes? : Int32,
  wins~ : @moonknob.Wins = @moonknob.Extra,
) -> DecodeLimits {
  let m = @moonknob.Merge::new(wins)
  let base = match config {
    Some(c) => c
    None => decode_limits
  }
  {
    max_depth: m.pick("max_depth", base.max_depth, max_depth),
    max_nodes: m.pick("max_nodes", base.max_nodes, max_nodes),
    max_initializers: m.pick(
      "max_initializers",
      base.max_initializers,
      max_initializers,
    ),
    max_string_bytes: m.pick(
      "max_string_bytes",
      base.max_string_bytes,
      max_string_bytes,
    ),
  }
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
    @wire.Varint =>
      @wire.consume_varint(bytes, at~, limit~).1 catch {
        e => raise wire_err(e)
      }
    @wire.Fixed64 =>
      @wire.consume_fixed64(bytes, at~, limit~).1 catch {
        e => raise wire_err(e)
      }
    @wire.LengthDelimited =>
      @wire.consume_bytes(bytes, at~, limit~).1 catch {
        e => raise wire_err(e)
      }
    @wire.Fixed32 =>
      @wire.consume_fixed32(bytes, at~, limit~).1 catch {
        e => raise wire_err(e)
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
fn read_str(
  bytes : BytesView,
  at~ : Int32,
  limit~ : Int32,
  max_str : Int32,
) -> (String, Int32) raise Refused {
  let (v, n) = @wire.consume_string(bytes, at~, limit~) catch {
    e => raise wire_err(e)
  }
  if v.length() > max_str {
    raise Refused("ONNX string length \{v.length()} exceeded \{max_str}")
  }
  (v, n)
}

///|
fn decode_opset(bytes : BytesView, max_str : Int32) -> OpsetId raise Refused {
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
        let (v, n) = read_str(bytes, at~, limit~, max_str)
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
fn decode_string_pair(
  bytes : BytesView,
  max_str : Int32,
) -> StringPair raise Refused {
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
        let (v, n) = read_str(bytes, at~, limit~, max_str)
        key = v
        at = n
      }
      2 => {
        let (v, n) = read_str(bytes, at~, limit~, max_str)
        value = v
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { key, value, }
}

///|
fn decode_dim(bytes : BytesView, max_str : Int32) -> Dim raise Refused {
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
        let (v, n) = read_str(bytes, at~, limit~, max_str)
        dim = Param(v)
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  dim
}

///|
fn decode_shape(
  bytes : BytesView,
  max_str : Int32,
) -> TensorShapeProto raise Refused {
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
        dim.push(decode_dim(sub, max_str))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { dim, }
}

///|
fn decode_tensor_type(
  bytes : BytesView,
  max_str : Int32,
) -> TensorTypeProto raise Refused {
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
        shape = Some(decode_shape(sub, max_str))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { elem_type, shape, }
}

///|
fn decode_type_proto(
  bytes : BytesView,
  depth : Int32,
  limits : DecodeLimits,
) -> TypeProto raise Refused {
  check_depth(depth, limits.max_depth)
  let mut tensor_type : TensorTypeProto? = None
  let mut sequence_type : TypeProto? = None
  let mut map_type : MapTypeProto? = None
  let mut optional_type : TypeProto? = None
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
        tensor_type = Some(decode_tensor_type(sub, limits.max_string_bytes))
        at = n
      }
      4 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        sequence_type = decode_wrapped_type(sub, depth + 1, limits)
        at = n
      }
      5 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        map_type = Some(decode_map_type(sub, depth + 1, limits))
        at = n
      }
      9 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        optional_type = decode_wrapped_type(sub, depth + 1, limits)
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { tensor_type, sequence_type, map_type, optional_type, }
}

///|
fn decode_wrapped_type(
  bytes : BytesView,
  depth : Int32,
  limits : DecodeLimits,
) -> TypeProto? raise Refused {
  let mut elem : TypeProto? = None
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
        elem = Some(decode_type_proto(sub, depth, limits))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  elem
}

///|
fn decode_map_type(
  bytes : BytesView,
  depth : Int32,
  limits : DecodeLimits,
) -> MapTypeProto raise Refused {
  let mut key_type = DataType::Undefined
  let mut value_type : TypeProto? = None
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
        key_type = DataType::of(v.to_int())
        at = n
      }
      2 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        value_type = Some(decode_type_proto(sub, depth, limits))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { key_type, value_type, }
}

///|
fn decode_value_info(
  bytes : BytesView,
  limits : DecodeLimits,
) -> ValueInfoProto raise Refused {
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
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        name = v
        at = n
      }
      2 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        type_ = Some(decode_type_proto(sub, 1, limits))
        at = n
      }
      3 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        doc_string = v
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { name, type_, doc_string, }
}
