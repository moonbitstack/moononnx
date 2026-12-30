// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Open extension seam allowing third-party crates to lower custom ONNX
/// operators/domains into `moonggml` subgraphs.
pub(open) trait OpLowerer {
  fn supports(Self, op_type : String, domain : String) -> Bool
  fn lower(
    Self,
    node : @proto.NodeProto,
    inputs : Array[@tensor.Tensor],
    ctx : @graph.Ctx,
  ) -> Array[@tensor.Tensor] raise @proto.Refused
}

///|
/// The lowered `moonggml` graph together with the materialised input tensors and the named graph outputs.
pub struct LoweredGraph {
  graph : @graph.Graph
  inputs : Map[String, @tensor.Tensor]
  outputs : Map[String, @tensor.Tensor]
}

///|
fn ggml_err(err : @tensor.Refused) -> @proto.Refused {
  @proto.Refused("moonggml error: \{Show::to_string(err)}")
}

///|
fn reverse_i64_to_i32(dims : Array[Int64]) -> Array[Int32] {
  if dims.is_empty() {
    return [1]
  }
  let n = dims.length()
  Array::makei(n, fn(i) {
    let d = dims[n - 1 - i].to_int()
    if d < 1 {
      1
    } else {
      d
    }
  })
}

///|
fn reverse_i32_to_i64(ne : Array[Int32]) -> Array[Int64] {
  let n = ne.length()
  Array::makei(n, fn(i) { ne[n - 1 - i].to_int64() })
}

///|
fn tensor_proto_to_ggml(
  tp : @proto.TensorProto,
) -> @tensor.Tensor raise @proto.Refused {
  let ne = reverse_i64_to_i32(tp.dims)
  match tp.data_type {
    @proto.Float => {
      let data = tp.to_f32_array()
      @tensor.Tensor::from_f32(ne~, data~, name=tp.name) catch {
        e => raise ggml_err(e)
      }
    }
    @proto.Int32 => {
      let data = tp.to_i32_array()
      @tensor.Tensor::from_i32(ne~, data~, name=tp.name) catch {
        e => raise ggml_err(e)
      }
    }
    @proto.Int64 => {
      let i64s = tp.to_i64_array()
      let data = Array::makei(i64s.length(), fn(i) { i64s[i].to_int() })
      @tensor.Tensor::from_i32(ne~, data~, name=tp.name) catch {
        e => raise ggml_err(e)
      }
    }
    _ =>
      raise @proto.Refused(
        "unsupported ONNX initializer dtype \{tp.data_type} for \"\{tp.name}\"",
      )
  }
}

///|
fn broadcast_bias_for(
  ctx : @graph.Ctx,
  bias : @tensor.Tensor,
  target_ne : Array[Int32],
) -> @tensor.Tensor raise @proto.Refused {
  if bias.ne() == target_ne {
    return bias
  }
  let bv = bias.broadcast_view(ne=target_ne) catch { e => raise ggml_err(e) }
  let mat = bv.materialize() catch { e => raise ggml_err(e) }
  ctx.input(mat) catch {
    e => raise ggml_err(e)
  }
}

///|
fn lower_basic_op(
  node : @proto.NodeProto,
  srcs : Array[@tensor.Tensor],
  ctx : @graph.Ctx,
  init_protos : Map[String, @proto.TensorProto],
) -> @tensor.Tensor? raise @proto.Refused {
  let t : @tensor.Tensor = match node.op_type {
    "Add" => {
      let b = broadcast_bias_for(ctx, srcs[1], srcs[0].ne())
      ctx.add(srcs[0], b) catch {
        e => raise ggml_err(e)
      }
    }
    "Sub" => {
      let b = broadcast_bias_for(ctx, srcs[1], srcs[0].ne())
      ctx.sub(srcs[0], b) catch {
        e => raise ggml_err(e)
      }
    }
    "Mul" => {
      let b = broadcast_bias_for(ctx, srcs[1], srcs[0].ne())
      ctx.mul(srcs[0], b) catch {
        e => raise ggml_err(e)
      }
    }
    "Div" => {
      let b = broadcast_bias_for(ctx, srcs[1], srcs[0].ne())
      ctx.div(srcs[0], b) catch {
        e => raise ggml_err(e)
      }
    }
    "Transpose" => {
      let x = srcs[0]
      let r = x.ndim()
      let perm = match node.attr("perm") {
        Some(at) => at.ints
        None => Array::makei(r, fn(i) { (r - 1 - i).to_int64() })
      }
      if r == 2 && perm == [1L, 0L] {
        ctx.transpose(x) catch {
          e => raise ggml_err(e)
        }
      } else {
        let axes = Array::makei(r, fn(i) { r - 1 - perm[r - 1 - i].to_int() })
        ctx.permute(x, axes~) catch {
          e => raise ggml_err(e)
        }
      }
    }
    "Reshape" => {
      let shape_name = node.input[1]
      let tp = match init_protos.get(shape_name) {
        Some(t) => t
        None =>
          raise @proto.Refused(
            "Reshape target shape \"\{shape_name}\" must be a constant initializer",
          )
      }
      let ne = reverse_i64_to_i32(tp.to_i64_array())
      ctx.reshape(srcs[0], ne~) catch {
        e => raise ggml_err(e)
      }
    }
    "ReduceSum" => {
      let x = srcs[0]
      let r = x.ndim()
      let onnx_ax = match node.attr("axes") {
        Some(at) => at.ints[0].to_int()
        None =>
          if node.input.length() > 1 {
            match init_protos.get(node.input[1]) {
              Some(tp) => tp.to_i64_array()[0].to_int()
              None => 0
            }
          } else {
            0
          }
      }
      let norm_ax = if onnx_ax < 0 { onnx_ax + r } else { onnx_ax }
      let ggml_ax = r - 1 - norm_ax
      let summed = ctx.sum(x, axis=ggml_ax) catch { e => raise ggml_err(e) }
      let keepdims = match node.attr("keepdims") {
        Some(at) => at.i != 0L
        None => true
      }
      if keepdims || summed.ndim() <= 1 {
        summed
      } else {
        let squeezed : Array[Int32] = []
        for i, d in summed.ne() {
          if i != ggml_ax {
            squeezed.push(d)
          }
        }
        if squeezed.is_empty() {
          squeezed.push(1)
        }
        ctx.reshape(summed, ne=squeezed) catch {
          e => raise ggml_err(e)
        }
      }
    }
    "ArgMax" => {
      let x = srcs[0]
      let am = ctx.argmax(x) catch { e => raise ggml_err(e) }
      let keepdims = match node.attr("keepdims") {
        Some(at) => at.i != 0L
        None => true
      }
      if keepdims && x.ndim() == 2 {
        ctx.reshape(am, ne=[1, am.dim(0)]) catch {
          e => raise ggml_err(e)
        }
      } else {
        am
      }
    }
    "Gather" => ctx.get_rows(srcs[0], srcs[1]) catch { e => raise ggml_err(e) }
    "Clamp" => {
      let lo = match node.attr("min") {
        Some(at) => at.f
        None => -3.4028234e38F
      }
      let hi = match node.attr("max") {
        Some(at) => at.f
        None => 3.4028234e38F
      }
      ctx.clamp(srcs[0], lo~, hi~) catch {
        e => raise ggml_err(e)
      }
    }
    "Where" =>
      ctx.where_(srcs[0], srcs[1], srcs[2]) catch {
        e => raise ggml_err(e)
      }
    _ => return None
  }
  Some(t)
}

///|
/// Lowers a verified ONNX `ModelProto` into a `moonggml.Graph`.
pub fn to_ggml(
  model : @proto.ModelProto,
  runtime_inputs~ : Map[String, @tensor.Tensor] = Map([]),
  custom~ : Array[&OpLowerer] = [],
) -> LoweredGraph raise @proto.Refused {
  let _ = @verify.verify_model(model)
  let onx = model.graph.unwrap()
  let ctx = @graph.Ctx::new()
  let env : Map[String, @tensor.Tensor] = Map([])
  let init_protos : Map[String, @proto.TensorProto] = Map([])
  let inputs : Map[String, @tensor.Tensor] = Map([])
  let outputs : Map[String, @tensor.Tensor] = Map([])

  for init in onx.initializer {
    init_protos[init.name] = init
    let t = tensor_proto_to_ggml(init)
    env[init.name] = ctx.input(t) catch { e => raise ggml_err(e) }
  }

  for inp in onx.input {
    if env.contains(inp.name) {
      continue
    }
    let gt = match runtime_inputs.get(inp.name) {
      Some(provided) => ctx.input(provided) catch { e => raise ggml_err(e) }
      None => {
        let mut ne : Array[Int32] = [1]
        let mut dt = @tensor.F32
        match inp.type_ {
          Some(tp) =>
            match tp.tensor_type {
              Some(tt) => {
                dt = match tt.elem_type {
                  @proto.Int32 | @proto.Int64 => @tensor.I32
                  _ => @tensor.F32
                }
                match tt.shape {
                  Some(sh) => {
                    let dims : Array[Int64] = []
                    for d in sh.dim {
                      match d {
                        @proto.Value(v) => dims.push(v)
                        @proto.Param(_) => dims.push(1L)
                      }
                    }
                    ne = reverse_i64_to_i32(dims)
                  }
                  None => ()
                }
              }
              None => ()
            }
          None => ()
        }
        ctx.zeros(dtype=dt, ne~, name=inp.name) catch {
          e => raise ggml_err(e)
        }
      }
    }
    env[inp.name] = gt
    inputs[inp.name] = gt
  }

  for node in onx.node {
    let srcs : Array[@tensor.Tensor] = []
    for name in node.input {
      if name == "" {
        continue
      }
      match env.get(name) {
        Some(t) => srcs.push(t)
        None => raise @proto.Refused("missing lowered tensor \"\{name}\"")
      }
    }
    let mut handled_custom = false
    for lowerer in custom {
      if lowerer.supports(node.op_type, node.domain) {
        let res = lowerer.lower(node, srcs, ctx)
        for i, out_name in node.output {
          if out_name != "" && i < res.length() {
            env[out_name] = res[i]
          }
        }
        handled_custom = true
        break
      }
    }
    if handled_custom {
      continue
    }
    let out_t = match lower_basic_op(node, srcs, ctx, init_protos) {
      Some(t) => t
      None =>
        match lower_nn_op(node, srcs, ctx) {
          Some(t) => t
          None =>
            match lower_quant_op(node, srcs, ctx) {
              Some(t) => t
              None =>
                match lower_ctrl_op(node, srcs, ctx) {
                  Some(t) => t
                  None =>
                    match lower_ml_op(node, srcs, ctx) {
                      Some(t) => t
                      None =>
                        raise @proto.Refused(
                          "unsupported ONNX op \"\{node.op_type}\" (register an OpLowerer)",
                        )
                    }
                }
            }
        }
    }
    if !node.output.is_empty() && node.output[0] != "" {
      env[node.output[0]] = out_t
    }
  }

  for out in onx.output {
    match env.get(out.name) {
      Some(t) => outputs[out.name] = ctx.output(t)
      None => raise @proto.Refused("missing graph output \"\{out.name}\"")
    }
  }
  { graph: ctx.graph(), inputs, outputs, }
}
