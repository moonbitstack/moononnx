// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Inference-time ONNX graph simplification: removes `Identity`/`Dropout`,
// folds `Conv + BatchNormalization` into a single biased `Conv`, and performs
// dead-node elimination backwards from graph outputs.

///|
fn find_init(
  inits : Array[@proto.TensorProto],
  name : String,
) -> @proto.TensorProto? {
  for t in inits {
    if t.name == name {
      return Some(t)
    }
  }
  None
}

///|
fn fuse_conv_bn(
  conv : @proto.NodeProto,
  bn : @proto.NodeProto,
  inits : Array[@proto.TensorProto],
) -> (@proto.NodeProto, Array[@proto.TensorProto])? {
  if conv.input.length() < 2 || bn.input.length() < 5 {
    return None
  }
  let w_tp = match find_init(inits, conv.input[1]) {
    Some(t) => t
    None => return None
  }
  let gamma_tp = match find_init(inits, bn.input[1]) {
    Some(t) => t
    None => return None
  }
  let beta_tp = match find_init(inits, bn.input[2]) {
    Some(t) => t
    None => return None
  }
  let mean_tp = match find_init(inits, bn.input[3]) {
    Some(t) => t
    None => return None
  }
  let var_tp = match find_init(inits, bn.input[4]) {
    Some(t) => t
    None => return None
  }
  if w_tp.data_type != @proto.Float || w_tp.dims.length() < 2 {
    return None
  }
  let eps = match bn.attr("epsilon") {
    Some(at) => at.f.to_double()
    None => 1.0e-5
  }
  let w = w_tp.to_f32_array() catch { _ => return None }
  let gamma = gamma_tp.to_f32_array() catch { _ => return None }
  let beta = beta_tp.to_f32_array() catch { _ => return None }
  let mean = mean_tp.to_f32_array() catch { _ => return None }
  let var_ = var_tp.to_f32_array() catch { _ => return None }
  let c_out = w_tp.dims[0].to_int()
  if gamma.length() != c_out ||
    beta.length() != c_out ||
    mean.length() != c_out ||
    var_.length() != c_out {
    return None
  }
  let orig_bias : Array[Float] = if conv.input.length() >= 3 &&
    conv.input[2] != "" {
    match find_init(inits, conv.input[2]) {
      Some(bt) => bt.to_f32_array() catch { _ => return None }
      None => return None
    }
  } else {
    Array::make(c_out, 0.0F)
  }
  let inner = w.length() / c_out
  let new_w = Array::make(w.length(), 0.0F)
  let new_b = Array::make(c_out, 0.0F)
  for oc in 0..<c_out {
    let inv_std = 1.0 / (var_[oc].to_double() + eps).sqrt()
    let scale = gamma[oc].to_double() * inv_std
    for j in 0..<inner {
      new_w[oc * inner + j] = Float::from_double(
        w[oc * inner + j].to_double() * scale,
      )
    }
    let b_val = (orig_bias[oc].to_double() - mean[oc].to_double()) * scale +
      beta[oc].to_double()
    new_b[oc] = Float::from_double(b_val)
  }
  let w_name = "\{conv.input[1]}_fused_bn"
  let b_name = "\{conv.output[0]}_fused_bias"
  let new_w_tp : @proto.TensorProto = {
    ..@proto.TensorProto::empty(),
    dims: w_tp.dims.copy(),
    data_type: @proto.Float,
    float_data: new_w,
    name: w_name,
  }
  let new_b_tp : @proto.TensorProto = {
    ..@proto.TensorProto::empty(),
    dims: [c_out.to_int64()],
    data_type: @proto.Float,
    float_data: new_b,
    name: b_name,
  }
  let fused : @proto.NodeProto = {
    ..conv,
    input: [conv.input[0], w_name, b_name],
    output: bn.output.copy(),
  }
  Some((fused, [new_w_tp, new_b_tp]))
}

///|
/// Eliminates `Identity`/`Dropout` nodes, fuses adjacent `Conv + BatchNormalization`
/// pairs, and prunes dead nodes unreachable from `graph.output`.
pub fn simplify(model : @proto.ModelProto) -> @proto.ModelProto {
  let graph = match model.graph {
    Some(g) => g
    None => return model
  }
  let aliases : Map[String, String] = Map([])
  fn resolve(name : String) -> String {
    let mut cur = name
    for _ in 0..<64 {
      match aliases.get(cur) {
        Some(next) => if next == cur { break } else { cur = next }
        None => break
      }
    }
    cur
  }

  let kept : Array[@proto.NodeProto] = []
  let inits = graph.initializer.copy()

  for node in graph.node {
    let mapped_in = Array::makei(node.input.length(), fn(i) {
      let s = node.input[i]
      if s == "" {
        ""
      } else {
        resolve(s)
      }
    })
    let cur : @proto.NodeProto = { ..node, input: mapped_in, }
    if (cur.op_type == "Identity" || cur.op_type == "Dropout") &&
      !cur.input.is_empty() &&
      !cur.output.is_empty() {
      aliases[cur.output[0]] = cur.input[0]
      continue
    }
    // Check Conv + BatchNormalization fusion.
    if cur.op_type == "BatchNormalization" &&
      !kept.is_empty() &&
      !cur.input.is_empty() {
      let prev = kept[kept.length() - 1]
      if prev.op_type == "Conv" &&
        !prev.output.is_empty() &&
        prev.output[0] == cur.input[0] {
        // Ensure prev's output is only consumed by this BN node.
        let mut uses = 0
        for other in graph.node {
          for inp in other.input {
            if resolve(inp) == prev.output[0] {
              uses = uses + 1
            }
          }
        }
        if uses == 1 {
          match fuse_conv_bn(prev, cur, inits) {
            Some((fused, extra_inits)) => {
              let _ = kept.pop()
              for ei in extra_inits {
                inits.push(ei)
              }
              kept.push(fused)
              continue
            }
            None => ()
          }
        }
      }
    }
    kept.push(cur)
  }

  // Rewire graph outputs through aliases.
  let new_outputs : Array[@proto.ValueInfoProto] = Array::makei(
    graph.output.length(),
    fn(i) {
      let o = graph.output[i]
      { ..o, name: resolve(o.name), }
    },
  )

  // Dead-node elimination backwards from outputs.
  let live : Map[String, Bool] = Map([])
  for o in new_outputs {
    live[o.name] = true
  }
  let final_rev : Array[@proto.NodeProto] = []
  let mut idx = kept.length() - 1
  while idx >= 0 {
    let n = kept[idx]
    let mut needed = false
    for out in n.output {
      if live.contains(out) {
        needed = true
      }
    }
    if needed {
      for inp in n.input {
        if inp != "" {
          live[inp] = true
        }
      }
      final_rev.push(n)
    }
    idx = idx - 1
  }
  let final_nodes : Array[@proto.NodeProto] = []
  let mut j = final_rev.length() - 1
  while j >= 0 {
    final_nodes.push(final_rev[j])
    j = j - 1
  }
  // Keep only initializers still referenced by live nodes or outputs.
  let final_inits : Array[@proto.TensorProto] = []
  for init in inits {
    if live.contains(init.name) {
      final_inits.push(init)
    }
  }
  {
    ..model,
    graph: Some({
      ..graph,
      node: final_nodes,
      initializer: final_inits,
      output: new_outputs,
    }),
  }
}
