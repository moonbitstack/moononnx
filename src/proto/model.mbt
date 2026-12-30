// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Decodes standard ONNX protobuf wire bytes into a `ModelProto`, enforcing `DecodeLimits`.
pub fn decode_model(
  bytes : BytesView,
  max_depth~ : Int32 = 32,
  limits? : DecodeLimits,
) -> ModelProto raise Refused {
  let lim = match limits {
    Some(l) => DecodeLimits::resolve(config=l, max_depth~)
    None => DecodeLimits::resolve(max_depth~)
  }
  let mut ir_version = 0L
  let opset_import : Array[OpsetId] = []
  let mut producer_name = ""
  let mut producer_version = ""
  let mut domain = ""
  let mut model_version = 0L
  let mut doc_string = ""
  let mut graph : GraphProto? = None
  let metadata_props : Array[StringPair] = []
  let functions : Array[FunctionProto] = []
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
        let (v, n) = read_str(bytes, at~, limit~, lim.max_string_bytes)
        producer_name = v
        at = n
      }
      3 => {
        let (v, n) = read_str(bytes, at~, limit~, lim.max_string_bytes)
        producer_version = v
        at = n
      }
      4 => {
        let (v, n) = read_str(bytes, at~, limit~, lim.max_string_bytes)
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
        let (v, n) = read_str(bytes, at~, limit~, lim.max_string_bytes)
        doc_string = v
        at = n
      }
      7 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        graph = Some(decode_graph(sub, 1, lim))
        at = n
      }
      8 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        opset_import.push(decode_opset(sub, lim.max_string_bytes))
        at = n
      }
      14 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        metadata_props.push(decode_string_pair(sub, lim.max_string_bytes))
        at = n
      }
      25 => {
        let (sub, n) = @wire.consume_bytes(bytes, at~, limit~) catch {
          e => raise wire_err(e)
        }
        functions.push(decode_function(sub, 1, lim))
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
    functions,
  }
}
