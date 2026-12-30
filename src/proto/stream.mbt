// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Descriptor for a tensor initializer payload kept lazily inside a 64-bit `ByteSource`.
#derive(Eq, @debug.Debug)
pub(all) struct LazyTensorSpan {
  name : String
  dims : Array[Int64]
  data_type : DataType
  offset : Int64
  length : Int64
}

///|
/// Result of `decode_model_source`: metadata and graph topology in memory with
/// large `raw_data` payloads recorded as 64-bit source spans.
pub struct LazyModel {
  model : ModelProto
  spans : Map[String, LazyTensorSpan]
}

///|
/// Reads a lazy tensor span from `source` into owned bytes with 64-bit bounds checking.
pub fn read_lazy_tensor(
  source : &@slice.ByteSource,
  span : LazyTensorSpan,
) -> Bytes raise Refused {
  validate_external_range(span.offset, span.length, source.length())
  if span.length > 2147483647L {
    raise Refused(
      "lazy tensor \"\{span.name}\" length \{span.length} exceeds Bytes limit",
    )
  }
  let n = span.length.to_int()
  let buf = FixedArray::make(n, b'\x00')
  let mut got = 0
  while got < n {
    let view = @slice.MutByteSlice::of(buf).sub(got, end=n) catch {
      e => raise Refused(Show::to_string(e))
    }
    let read = source.read_at(span.offset + got.to_int64(), view) catch {
      e => raise Refused(Show::to_string(e))
    }
    if read <= 0 {
      raise Refused("unexpected EOF reading lazy tensor \"\{span.name}\"")
    }
    got = got + read
  }
  Bytes::from_array(buf)
}

///|
fn read_source_bytes(
  source : &@slice.ByteSource,
  offset : Int64,
  length : Int64,
) -> Bytes raise Refused {
  validate_external_range(offset, length, source.length())
  let n = length.to_int()
  let buf = FixedArray::make(n, b'\x00')
  let mut got = 0
  while got < n {
    let view = @slice.MutByteSlice::of(buf).sub(got, end=n) catch {
      e => raise Refused(Show::to_string(e))
    }
    let read = source.read_at(offset + got.to_int64(), view) catch {
      e => raise Refused(Show::to_string(e))
    }
    if read <= 0 {
      raise Refused("unexpected EOF reading protobuf stream")
    }
    got = got + read
  }
  Bytes::from_array(buf)
}

///|
fn read_source_varint(
  source : &@slice.ByteSource,
  offset : Int64,
  end : Int64,
) -> (UInt64, Int64) raise Refused {
  let mut acc = 0UL
  let mut shift = 0
  let mut pos = offset
  let one = FixedArray::make(1, b'\x00')
  while pos < end {
    if shift >= 64 {
      raise Refused("protobuf varint overflow")
    }
    let view = @slice.MutByteSlice::of(one)
    let read = source.read_at(pos, view) catch {
      e => raise Refused(Show::to_string(e))
    }
    if read != 1 {
      raise Refused("unexpected EOF reading varint")
    }
    let b = one[0].to_int()
    pos = pos + 1L
    acc = acc | ((b & 0x7f).to_uint64() << shift)
    if (b & 0x80) == 0 {
      return (acc, pos)
    }
    shift = shift + 7
  }
  raise Refused("truncated protobuf varint")
}

///|
/// Scans a 64-bit `ByteSource` for an ONNX `ModelProto`, keeping any initializer
/// `raw_data` larger than `inline_threshold` as a zero-copy `LazyTensorSpan`.
pub fn decode_model_source(
  source : &@slice.ByteSource,
  limits~ : DecodeLimits = decode_limits,
  inline_threshold~ : Int64 = 65536L,
) -> LazyModel raise Refused {
  let total = source.length()
  let spans : Map[String, LazyTensorSpan] = Map([])
  let model_bytes = Buffer()
  let mut pos = 0L
  while pos < total {
    let tag_start = pos
    let (tag, after_tag) = read_source_varint(source, pos, total)
    let field = (tag >> 3).to_int()
    let wt = (tag & 7UL).to_int()
    pos = after_tag
    if wt == 2 {
      let (len_u, body_start) = read_source_varint(source, pos, total)
      let len = len_u.reinterpret_as_int64()
      validate_external_range(body_start, len, total)
      if field == 7 {
        let g = decode_graph_source(
          source,
          body_start,
          body_start + len,
          limits,
          inline_threshold,
          spans,
        )
        write_submsg(model_bytes, 7, fn(sub) { encode_graph(sub, g) })
      } else {
        if len > 16777216L {
          raise Refused("top-level protobuf field \{field} exceeds limit")
        }
        let raw = read_source_bytes(
          source,
          tag_start,
          body_start + len - tag_start,
        )
        model_bytes.write_bytesview(raw[:])
      }
      pos = body_start + len
    } else if wt == 0 {
      let (_, next_pos) = read_source_varint(source, pos, total)
      let raw = read_source_bytes(source, tag_start, next_pos - tag_start)
      model_bytes.write_bytesview(raw[:])
      pos = next_pos
    } else if wt == 1 {
      let raw = read_source_bytes(source, tag_start, pos + 8L - tag_start)
      model_bytes.write_bytesview(raw[:])
      pos = pos + 8L
    } else if wt == 5 {
      let raw = read_source_bytes(source, tag_start, pos + 4L - tag_start)
      model_bytes.write_bytesview(raw[:])
      pos = pos + 4L
    } else {
      raise Refused("unsupported wire type \{wt} in ByteSource")
    }
  }
  let model = decode_model(model_bytes.to_bytes()[:], limits~)
  { model, spans, }
}

///|
fn decode_graph_source(
  source : &@slice.ByteSource,
  start : Int64,
  end : Int64,
  limits : DecodeLimits,
  inline_threshold : Int64,
  spans : Map[String, LazyTensorSpan],
) -> GraphProto raise Refused {
  let node : Array[NodeProto] = []
  let mut name = ""
  let initializer : Array[TensorProto] = []
  let input : Array[ValueInfoProto] = []
  let output : Array[ValueInfoProto] = []
  let value_info : Array[ValueInfoProto] = []
  let mut doc_string = ""
  let mut pos = start
  while pos < end {
    let (tag, after_tag) = read_source_varint(source, pos, end)
    let field = (tag >> 3).to_int()
    let wt = (tag & 7UL).to_int()
    pos = after_tag
    if wt == 2 {
      let (len_u, body_start) = read_source_varint(source, pos, end)
      let len = len_u.reinterpret_as_int64()
      validate_external_range(body_start, len, end)
      match field {
        1 => {
          if node.length() >= limits.max_nodes {
            raise Refused("ONNX node count exceeded \{limits.max_nodes}")
          }
          let sub = read_source_bytes(source, body_start, len)
          node.push(decode_node(sub[:], 2, limits))
        }
        2 => {
          let sub = read_source_bytes(source, body_start, len)
          name = @utf8.decode_lossy(sub[:])
        }
        5 => {
          if initializer.length() >= limits.max_initializers {
            raise Refused(
              "ONNX initializer count exceeded \{limits.max_initializers}",
            )
          }
          let tp = decode_tensor_source(
            source,
            body_start,
            body_start + len,
            limits.max_string_bytes,
            inline_threshold,
            spans,
          )
          initializer.push(tp)
        }
        10 => {
          let sub = read_source_bytes(source, body_start, len)
          doc_string = @utf8.decode_lossy(sub[:])
        }
        11 => {
          let sub = read_source_bytes(source, body_start, len)
          input.push(decode_value_info(sub[:], limits))
        }
        12 => {
          let sub = read_source_bytes(source, body_start, len)
          output.push(decode_value_info(sub[:], limits))
        }
        13 => {
          let sub = read_source_bytes(source, body_start, len)
          value_info.push(decode_value_info(sub[:], limits))
        }
        _ => ()
      }
      pos = body_start + len
    } else if wt == 0 {
      pos = read_source_varint(source, pos, end).1
    } else if wt == 1 {
      pos = pos + 8L
    } else if wt == 5 {
      pos = pos + 4L
    } else {
      raise Refused("unsupported wire type \{wt} in graph ByteSource")
    }
  }
  { node, name, initializer, input, output, value_info, doc_string, }
}

///|
fn decode_tensor_source(
  source : &@slice.ByteSource,
  start : Int64,
  end : Int64,
  max_str : Int32,
  inline_threshold : Int64,
  spans : Map[String, LazyTensorSpan],
) -> TensorProto raise Refused {
  let meta = Buffer()
  let mut pending_span : (Int64, Int64)? = None
  let mut pos = start
  while pos < end {
    let tag_start = pos
    let (tag, after_tag) = read_source_varint(source, pos, end)
    let field = (tag >> 3).to_int()
    let wt = (tag & 7UL).to_int()
    pos = after_tag
    if wt == 2 {
      let (len_u, body_start) = read_source_varint(source, pos, end)
      let len = len_u.reinterpret_as_int64()
      validate_external_range(body_start, len, end)
      if field == 9 && len > inline_threshold {
        pending_span = Some((body_start, len))
      } else {
        let raw = read_source_bytes(
          source,
          tag_start,
          body_start + len - tag_start,
        )
        meta.write_bytesview(raw[:])
      }
      pos = body_start + len
    } else if wt == 0 {
      let (_, next_pos) = read_source_varint(source, pos, end)
      meta.write_bytesview(
        read_source_bytes(source, tag_start, next_pos - tag_start)[:],
      )
      pos = next_pos
    } else if wt == 1 {
      meta.write_bytesview(
        read_source_bytes(source, tag_start, pos + 8L - tag_start)[:],
      )
      pos = pos + 8L
    } else if wt == 5 {
      meta.write_bytesview(
        read_source_bytes(source, tag_start, pos + 4L - tag_start)[:],
      )
      pos = pos + 4L
    } else {
      raise Refused("unsupported wire type \{wt} in tensor ByteSource")
    }
  }
  let tp = decode_tensor_proto(meta.to_bytes()[:], max_str)
  match pending_span {
    Some((off, len)) =>
      spans[tp.name] = {
        name: tp.name,
        dims: tp.dims.copy(),
        data_type: tp.data_type,
        offset: off,
        length: len,
      }
    None => ()
  }
  tp
}
