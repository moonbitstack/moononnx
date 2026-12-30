// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn decode_attr(
  bytes : BytesView,
  depth : Int32,
  limits : DecodeLimits,
) -> AttributeProto raise Refused {
  check_depth(depth, limits.max_depth)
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
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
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
        t = Some(decode_tensor_proto(sub, limits.max_string_bytes))
        at = n
      }
      6 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        g = Some(decode_graph(sub, depth + 1, limits))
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
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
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
  limits : DecodeLimits,
) -> NodeProto raise Refused {
  check_depth(depth, limits.max_depth)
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
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        input.push(v)
        at = n
      }
      2 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        output.push(v)
        at = n
      }
      3 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        name = v
        at = n
      }
      4 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        op_type = v
        at = n
      }
      5 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        attribute.push(decode_attr(sub, depth + 1, limits))
        at = n
      }
      6 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        doc_string = v
        at = n
      }
      7 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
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
  limits : DecodeLimits,
) -> GraphProto raise Refused {
  check_depth(depth, limits.max_depth)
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
        if node.length() >= limits.max_nodes {
          raise Refused("ONNX node count exceeded \{limits.max_nodes}")
        }
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        node.push(decode_node(sub, depth + 1, limits))
        at = n
      }
      2 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        name = v
        at = n
      }
      5 => {
        if initializer.length() >= limits.max_initializers {
          raise Refused(
            "ONNX initializer count exceeded \{limits.max_initializers}",
          )
        }
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        initializer.push(decode_tensor_proto(sub, limits.max_string_bytes))
        at = n
      }
      10 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        doc_string = v
        at = n
      }
      11 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        input.push(decode_value_info(sub, limits))
        at = n
      }
      12 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        output.push(decode_value_info(sub, limits))
        at = n
      }
      13 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        value_info.push(decode_value_info(sub, limits))
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { node, name, initializer, input, output, value_info, doc_string, }
}

///|
fn decode_function(
  bytes : BytesView,
  depth : Int32,
  limits : DecodeLimits,
) -> FunctionProto raise Refused {
  check_depth(depth, limits.max_depth)
  let mut name = ""
  let input : Array[String] = []
  let output : Array[String] = []
  let attribute : Array[String] = []
  let node : Array[NodeProto] = []
  let mut doc_string = ""
  let opset_import : Array[OpsetId] = []
  let mut domain = ""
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
      4 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        input.push(v)
        at = n
      }
      5 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        output.push(v)
        at = n
      }
      6 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        attribute.push(v)
        at = n
      }
      7 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        node.push(decode_node(sub, depth + 1, limits))
        at = n
      }
      8 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        doc_string = v
        at = n
      }
      9 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        opset_import.push(decode_opset(sub, limits.max_string_bytes))
        at = n
      }
      10 => {
        let (v, n) = read_str(bytes, at~, limit~, limits.max_string_bytes)
        domain = v
        at = n
      }
      _ => at = skip_wire_value(bytes, wt, at~, limit~)
    }
  }
  { name, input, output, attribute, node, opset_import, domain, doc_string, }
}
