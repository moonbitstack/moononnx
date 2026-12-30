// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn decode_packed_varints(
  bytes : BytesView,
  out : Array[Int64],
) -> Unit raise Refused {
  let mut at = 0
  while at < bytes.length() {
    let (v, n) = @wire.consume_varint(bytes, at~, limit=bytes.length()) catch {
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
  while at < bytes.length() {
    let (v, n) = @wire.consume_varint(bytes, at~, limit=bytes.length()) catch {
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
  while at < bytes.length() {
    let (v, n) = @wire.consume_fixed32(bytes, at~, limit=bytes.length()) catch {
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
  while at < bytes.length() {
    let (v, n) = @wire.consume_fixed64(bytes, at~, limit=bytes.length()) catch {
      e => raise wire_err(e)
    }
    out.push(v.reinterpret_as_double())
    at = n
  }
}

///|
fn decode_tensor_proto(
  bytes : BytesView,
  max_str : Int32,
) -> TensorProto raise Refused {
  let dims : Array[Int64] = []
  let mut data_type = DataType::Undefined
  let float_data : Array[Float] = []
  let int32_data : Array[Int32] = []
  let int64_data : Array[Int64] = []
  let double_data : Array[Double] = []
  let mut raw_data = b""
  let mut name = ""
  let mut doc_string = ""
  let mut data_location = 0
  let external_data : Array[StringPair] = []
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
        let (v, n) = read_str(bytes, at~, limit~, max_str)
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
        let (v, n) = read_str(bytes, at~, limit~, max_str)
        doc_string = v
        at = n
      }
      13 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        external_data.push(decode_string_pair(sub, max_str))
        at = n
      }
      14 => {
        let (v, n) = @wire.consume_varint(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        data_location = v.to_int()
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
    data_location,
    external_data,
  }
}
