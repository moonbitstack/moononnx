// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Configuration for model-level INT8 QDQ quantization merged via `@moonknob.Merge`.
#derive(Eq)
pub(all) struct QuantConfig {
  symmetric : Bool
  smooth_alpha : Double
  per_channel : Bool
  method_ : CalibMethod
}

///|
/// Default symmetric MinMax quantization configuration.
pub let quant_config : QuantConfig = {
  symmetric: true,
  smooth_alpha: 0.5,
  per_channel: false,
  method_: MinMax,
}

///|
/// Resolves `QuantConfig` using `@moonknob.Merge` precedence.
pub fn QuantConfig::resolve(
  config? : QuantConfig,
  symmetric? : Bool,
  smooth_alpha? : Double,
  per_channel? : Bool,
  method_? : CalibMethod,
  wins~ : @moonknob.Wins = @moonknob.Extra,
) -> QuantConfig {
  let m = @moonknob.Merge::new(wins)
  let base = match config {
    Some(c) => c
    None => quant_config
  }
  {
    symmetric: m.pick("symmetric", base.symmetric, symmetric),
    smooth_alpha: m.pick("smooth_alpha", base.smooth_alpha, smooth_alpha),
    per_channel: m.pick("per_channel", base.per_channel, per_channel),
    method_: m.pick("method_", base.method_, method_),
  }
}

///|
fn quantize_f32_to_i8_tensor(
  tp : @proto.TensorProto,
  qp : QuantParams,
  name : String,
) -> @proto.TensorProto raise @proto.Refused {
  let src = tp.to_f32_array()
  let buf = FixedArray::make(src.length(), b'\x00')
  let inv = if qp.scale == 0.0F { 1.0 } else { 1.0 / qp.scale.to_double() }
  for i, v in src {
    let q = (v.to_double() * inv).round().to_int() + qp.zero_point
    let cl = if q < qp.qmin {
      qp.qmin
    } else if q > qp.qmax {
      qp.qmax
    } else {
      q
    }
    buf[i] = (cl & 0xff).to_byte()
  }
  {
    ..@proto.TensorProto::empty(),
    dims: tp.dims.copy(),
    data_type: @proto.Int8,
    raw_data: Bytes::from_array(buf),
    name,
  }
}

///|
/// Quantizes a single floating-point value using `QuantParams` and dequantizes it back.
pub fn qdq_roundtrip_f32(x : Float, qp : QuantParams) -> Float {
  let inv = if qp.scale == 0.0F { 1.0 } else { 1.0 / qp.scale.to_double() }
  let q = (x.to_double() * inv).round().to_int() + qp.zero_point
  let cl = if q < qp.qmin { qp.qmin } else if q > qp.qmax { qp.qmax } else { q }
  Float::from_double((cl - qp.zero_point).to_double() * qp.scale.to_double())
}

///|
/// Applies dynamic weight-only INT8 quantization to `MatMul`/`Gemm` nodes,
/// inserting `DynamicQuantizeLinear` and `MatMulInteger` nodes.
pub fn quantize_dynamic(
  model : @proto.ModelProto,
  config~ : QuantConfig = quant_config,
) -> @proto.ModelProto raise @proto.Refused {
  let graph = match model.graph {
    Some(g) => g
    None => return model
  }
  let init_map : Map[String, @proto.TensorProto] = Map([])
  for init in graph.initializer {
    init_map[init.name] = init
  }
  let new_inits : Array[@proto.TensorProto] = []
  let replaced_inits : Map[String, Bool] = Map([])
  let new_nodes : Array[@proto.NodeProto] = []
  let mut seq = 0

  for node in graph.node {
    if (node.op_type == "MatMul" || node.op_type == "Gemm") &&
      node.input.length() >= 2 &&
      node.output.length() >= 1 {
      match init_map.get(node.input[1]) {
        Some(wt) =>
          if wt.data_type == @proto.Float {
            let vals = wt.to_f32_array()
            let qp = compute_qdq_params(
              vals[:],
              symmetric=config.symmetric,
              method_=config.method_,
            )
            let wq_name = "\{wt.name}_int8"
            new_inits.push(quantize_f32_to_i8_tensor(wt, qp, wq_name))
            replaced_inits[wt.name] = true
            let xq = "_dyn_xq_\{seq}"
            let xs = "_dyn_xs_\{seq}"
            let xzp = "_dyn_xzp_\{seq}"
            seq = seq + 1
            new_nodes.push(
              @proto.NodeProto::new(
                op_type="DynamicQuantizeLinear",
                input=[node.input[0]],
                output=[xq, xs, xzp],
              ),
            )
            new_nodes.push(
              @proto.NodeProto::new(
                op_type="MatMulInteger",
                input=[xq, wq_name],
                output=node.output.copy(),
                name=node.name,
              ),
            )
            continue
          }
        None => ()
      }
    }
    new_nodes.push(node)
  }
  for init in graph.initializer {
    if !replaced_inits.contains(init.name) {
      new_inits.push(init)
    }
  }
  {
    ..model,
    graph: Some({ ..graph, node: new_nodes, initializer: new_inits, }),
  }
}

///|
/// Applies static QDQ (QuantizeLinear–DequantizeLinear) rewriting using
/// calibrated activation `QuantParams`.
pub fn quantize_static(
  model : @proto.ModelProto,
  calib : Map[String, QuantParams],
  config~ : QuantConfig = quant_config,
) -> @proto.ModelProto raise @proto.Refused {
  let graph = match model.graph {
    Some(g) => g
    None => return model
  }
  let init_map : Map[String, @proto.TensorProto] = Map([])
  for init in graph.initializer {
    init_map[init.name] = init
  }
  let new_inits : Array[@proto.TensorProto] = []
  let replaced_inits : Map[String, Bool] = Map([])
  let new_nodes : Array[@proto.NodeProto] = []
  let mut seq = 0

  for node in graph.node {
    if (
        node.op_type == "MatMul" ||
        node.op_type == "Gemm" ||
        node.op_type == "Conv"
      ) &&
      node.input.length() >= 2 &&
      node.output.length() >= 1 {
      let x_name = node.input[0]
      let w_name = node.input[1]
      match init_map.get(w_name) {
        Some(wt) =>
          if wt.data_type == @proto.Float {
            let w_vals = wt.to_f32_array()
            let w_qp = compute_qdq_params(
              w_vals[:],
              symmetric=config.symmetric,
              method_=config.method_,
            )
            let x_qp = match calib.get(x_name) {
              Some(qp) => qp
              None => { scale: 1.0F, zero_point: 0, qmin: -127, qmax: 127, }
            }
            let x_sc = "_qdq_xs_\{seq}"
            let x_zp = "_qdq_xzp_\{seq}"
            let x_q = "_qdq_xq_\{seq}"
            let x_dq = "_qdq_xdq_\{seq}"
            let w_q = "\{w_name}_qdq_i8"
            let w_sc = "_qdq_ws_\{seq}"
            let w_zp = "_qdq_wzp_\{seq}"
            let w_dq = "_qdq_wdq_\{seq}"
            seq = seq + 1
            new_inits.push(quantize_f32_to_i8_tensor(wt, w_qp, w_q))
            replaced_inits[w_name] = true
            new_inits.push(
              @proto.TensorProto::from_f32(name=x_sc, dims=[1L], data=[
                x_qp.scale,
              ]),
            )
            new_inits.push(
              @proto.TensorProto::from_i32(name=x_zp, dims=[1L], data=[
                x_qp.zero_point,
              ]),
            )
            new_inits.push(
              @proto.TensorProto::from_f32(name=w_sc, dims=[1L], data=[
                w_qp.scale,
              ]),
            )
            new_inits.push(
              @proto.TensorProto::from_i32(name=w_zp, dims=[1L], data=[
                w_qp.zero_point,
              ]),
            )
            new_nodes.push(
              @proto.NodeProto::new(
                op_type="QuantizeLinear",
                input=[x_name, x_sc, x_zp],
                output=[x_q],
              ),
            )
            new_nodes.push(
              @proto.NodeProto::new(
                op_type="DequantizeLinear",
                input=[x_q, x_sc, x_zp],
                output=[x_dq],
              ),
            )
            new_nodes.push(
              @proto.NodeProto::new(
                op_type="DequantizeLinear",
                input=[w_q, w_sc, w_zp],
                output=[w_dq],
              ),
            )
            let inputs = node.input.copy()
            inputs[0] = x_dq
            inputs[1] = w_dq
            new_nodes.push({ ..node, input: inputs, })
            continue
          }
        None => ()
      }
    }
    new_nodes.push(node)
  }
  for init in graph.initializer {
    if !replaced_inits.contains(init.name) {
      new_inits.push(init)
    }
  }
  {
    ..model,
    graph: Some({ ..graph, node: new_nodes, initializer: new_inits, }),
  }
}
