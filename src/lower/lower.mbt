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
    let gt = ctx.input(t) catch { e => raise ggml_err(e) }
    env[init.name] = gt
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

    let out_t : @tensor.Tensor = match node.op_type {
      "MatMul" => {
        let a = srcs[0]
        let b = srcs[1]
        let bt = ctx.transpose(b) catch { e => raise ggml_err(e) }
        ctx.mul_mat(bt, a) catch {
          e => raise ggml_err(e)
        }
      }
      "Gemm" => {
        let a0 = srcs[0]
        let b0 = srcs[1]
        let trans_a = match node.attr("transA") {
          Some(at) => at.i != 0L
          None => false
        }
        let trans_b = match node.attr("transB") {
          Some(at) => at.i != 0L
          None => false
        }
        let alpha = match node.attr("alpha") {
          Some(at) => at.f
          None => 1.0F
        }
        let beta = match node.attr("beta") {
          Some(at) => at.f
          None => 1.0F
        }
        let a = if trans_a {
          ctx.transpose(a0) catch {
            e => raise ggml_err(e)
          }
        } else {
          a0
        }
        let b = if trans_b {
          b0
        } else {
          ctx.transpose(b0) catch {
            e => raise ggml_err(e)
          }
        }
        let mut mm = ctx.mul_mat(b, a) catch { e => raise ggml_err(e) }
        if (alpha - 1.0F).abs() > 1.0e-7F {
          mm = ctx.scale(mm, scale=alpha) catch { e => raise ggml_err(e) }
        }
        if srcs.length() >= 3 {
          let c_bc = broadcast_bias_for(ctx, srcs[2], mm.ne())
          let c_scaled = if (beta - 1.0F).abs() > 1.0e-7F {
            ctx.scale(c_bc, scale=beta) catch {
              e => raise ggml_err(e)
            }
          } else {
            c_bc
          }
          mm = ctx.add(mm, c_scaled) catch { e => raise ggml_err(e) }
        }
        mm
      }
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
      "Relu" => ctx.relu(srcs[0]) catch { e => raise ggml_err(e) }
      "Exp" => ctx.exp(srcs[0]) catch { e => raise ggml_err(e) }
      "Log" => ctx.log(srcs[0]) catch { e => raise ggml_err(e) }
      "Tanh" => ctx.tanh(srcs[0]) catch { e => raise ggml_err(e) }
      "Neg" => ctx.neg(srcs[0]) catch { e => raise ggml_err(e) }
      "Sqrt" => ctx.sqrt(srcs[0]) catch { e => raise ggml_err(e) }
      "Gelu" => ctx.gelu(srcs[0]) catch { e => raise ggml_err(e) }
      "Silu" => ctx.silu(srcs[0]) catch { e => raise ggml_err(e) }
      "Softmax" => ctx.soft_max(srcs[0]) catch { e => raise ggml_err(e) }
      "LayerNormalization" => {
        let eps = match node.attr("epsilon") {
          Some(at) => at.f
          None => 1.0e-5F
        }
        let mut y = ctx.norm(srcs[0], eps~) catch { e => raise ggml_err(e) }
        if srcs.length() >= 2 {
          let w = broadcast_bias_for(ctx, srcs[1], y.ne())
          y = ctx.mul(y, w) catch { e => raise ggml_err(e) }
        }
        if srcs.length() >= 3 {
          let b = broadcast_bias_for(ctx, srcs[2], y.ne())
          y = ctx.add(y, b) catch { e => raise ggml_err(e) }
        }
        y
      }
      "RmsNormalization" => {
        let eps = match node.attr("epsilon") {
          Some(at) => at.f
          None => 1.0e-5F
        }
        let mut y = ctx.rms_norm(srcs[0], eps~) catch { e => raise ggml_err(e) }
        if srcs.length() >= 2 {
          let w = broadcast_bias_for(ctx, srcs[1], y.ne())
          y = ctx.mul(y, w) catch { e => raise ggml_err(e) }
        }
        y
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
        let target_i64 = tp.to_i64_array()
        let ne = reverse_i64_to_i32(target_i64)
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
      "Gather" =>
        ctx.get_rows(srcs[0], srcs[1]) catch {
          e => raise ggml_err(e)
        }
      "Identity" | "Dropout" =>
        ctx.cpy(srcs[0]) catch {
          e => raise ggml_err(e)
        }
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
      "GroupNormalization" => {
        let groups = match node.attr("num_groups") {
          Some(at) => at.i.to_int()
          None => 1
        }
        let eps = match node.attr("epsilon") {
          Some(at) => at.f
          None => 1.0e-5F
        }
        ctx.group_norm(srcs[0], groups~, eps~) catch {
          e => raise ggml_err(e)
        }
      }
      "Conv" => {
        let stride = match node.attr("strides") {
          Some(at) => if at.ints.is_empty() { 1 } else { at.ints[0].to_int() }
          None => 1
        }
        let pad = match node.attr("pads") {
          Some(at) => if at.ints.is_empty() { 0 } else { at.ints[0].to_int() }
          None => 0
        }
        let dilation = match node.attr("dilations") {
          Some(at) => if at.ints.is_empty() { 1 } else { at.ints[0].to_int() }
          None => 1
        }
        let groups = match node.attr("group") {
          Some(at) => at.i.to_int()
          None => 1
        }
        let mut y = ctx.conv_2d(
          srcs[0],
          srcs[1],
          stride~,
          pad~,
          dilation~,
          groups~,
        ) catch {
          e => raise ggml_err(e)
        }
        if srcs.length() >= 3 {
          let b = broadcast_bias_for(ctx, srcs[2], y.ne())
          y = ctx.add(y, b) catch { e => raise ggml_err(e) }
        }
        y
      }
      "MaxPool" | "AveragePool" => {
        let kernel = match node.attr("kernel_shape") {
          Some(at) => if at.ints.is_empty() { 2 } else { at.ints[0].to_int() }
          None => 2
        }
        let stride = match node.attr("strides") {
          Some(at) =>
            if at.ints.is_empty() {
              kernel
            } else {
              at.ints[0].to_int()
            }
          None => kernel
        }
        let pad = match node.attr("pads") {
          Some(at) => if at.ints.is_empty() { 0 } else { at.ints[0].to_int() }
          None => 0
        }
        ctx.pool_2d(
          srcs[0],
          kernel~,
          stride~,
          pad~,
          is_max=node.op_type == "MaxPool",
        ) catch {
          e => raise ggml_err(e)
        }
      }
      "GlobalAveragePool" => {
        let k = srcs[0].dim(0)
        ctx.pool_2d(srcs[0], kernel=k, stride=1, pad=0, is_max=false) catch {
          e => raise ggml_err(e)
        }
      }
      "QuantizeLinear" | "DequantizeLinear" => {
        // Affine scale/zero-point pass-through for F32 graphs.
        let x = srcs[0]
        let s = if srcs.length() >= 2 {
          broadcast_bias_for(ctx, srcs[1], x.ne())
        } else {
          x
        }
        if node.op_type == "QuantizeLinear" && srcs.length() >= 2 {
          let y = ctx.div(x, s) catch { e => raise ggml_err(e) }
          if srcs.length() >= 3 {
            let zp = broadcast_bias_for(ctx, srcs[2], y.ne())
            ctx.add(y, zp) catch {
              e => raise ggml_err(e)
            }
          } else {
            y
          }
        } else if srcs.length() >= 2 {
          let shifted = if srcs.length() >= 3 {
            let zp = broadcast_bias_for(ctx, srcs[2], x.ne())
            ctx.sub(x, zp) catch {
              e => raise ggml_err(e)
            }
          } else {
            x
          }
          ctx.mul(shifted, s) catch {
            e => raise ggml_err(e)
          }
        } else {
          ctx.cpy(x) catch {
            e => raise ggml_err(e)
          }
        }
      }
      "Scaler" => {
        let x = srcs[0]
        let mut y = x
        match node.attr("offset") {
          Some(at) =>
            if !at.floats.is_empty() {
              let off_t = @tensor.Tensor::from_f32(
                ne=[at.floats.length()],
                data=at.floats.copy(),
              ) catch {
                e => raise ggml_err(e)
              }
              let off_in = ctx.input(off_t) catch { e => raise ggml_err(e) }
              let ob = broadcast_bias_for(ctx, off_in, y.ne())
              y = ctx.sub(y, ob) catch { e => raise ggml_err(e) }
            }
          None => ()
        }
        match node.attr("scale") {
          Some(at) =>
            if !at.floats.is_empty() {
              let sc_t = @tensor.Tensor::from_f32(
                ne=[at.floats.length()],
                data=at.floats.copy(),
              ) catch {
                e => raise ggml_err(e)
              }
              let sc_in = ctx.input(sc_t) catch { e => raise ggml_err(e) }
              let sb = broadcast_bias_for(ctx, sc_in, y.ne())
              y = ctx.mul(y, sb) catch { e => raise ggml_err(e) }
            }
          None => ()
        }
        y
      }
      "LinearRegressor" => {
        let x = srcs[0]
        let coef = match node.attr("coefficients") {
          Some(at) => at.floats.copy()
          None => raise @proto.Refused("LinearRegressor missing coefficients")
        }
        let k = x.dim(0)
        let m = coef.length() / k
        let wt = @tensor.Tensor::from_f32(ne=[k, m], data=coef) catch {
          e => raise ggml_err(e)
        }
        let wi = ctx.input(wt) catch { e => raise ggml_err(e) }
        let mut y = ctx.mul_mat(wi, x) catch { e => raise ggml_err(e) }
        match node.attr("intercepts") {
          Some(at) =>
            if !at.floats.is_empty() {
              let bt = @tensor.Tensor::from_f32(
                ne=[at.floats.length()],
                data=at.floats.copy(),
              ) catch {
                e => raise ggml_err(e)
              }
              let bi = ctx.input(bt) catch { e => raise ggml_err(e) }
              let bb = broadcast_bias_for(ctx, bi, y.ne())
              y = ctx.add(y, bb) catch { e => raise ggml_err(e) }
            }
          None => ()
        }
        y
      }
      _ =>
        raise @proto.Refused(
          "unsupported ONNX op \"\{node.op_type}\" (register an OpLowerer)",
        )
    }
    if !node.output.is_empty() && node.output[0] != "" {
      env[node.output[0]] = out_t
    }
  }

  for out in onx.output {
    match env.get(out.name) {
      Some(t) => {
        let ot = ctx.output(t)
        outputs[out.name] = ot
      }
      None => raise @proto.Refused("missing graph output \"\{out.name}\"")
    }
  }

  { graph: ctx.graph(), inputs, outputs, }
}

///|
fn ggml_dtype_to_onnx(dt : @tensor.Dtype) -> @proto.DataType {
  match dt {
    @tensor.I32 => @proto.Int32
    @tensor.F16 => @proto.Float16
    @tensor.BF16 => @proto.BFloat16
    _ => @proto.Float
  }
}

///|
/// Exports a `moonggml.Graph` back into a standard ONNX `ModelProto`.
pub fn from_ggml(
  graph : @graph.Graph,
  name~ : String = "moonggml_export",
  opset~ : Int64 = 21L,
) -> @proto.ModelProto raise @proto.Refused {
  let names : Array[(@tensor.Tensor, String)] = []
  fn name_of(t : @tensor.Tensor, fallback : String) -> String {
    for pair in names {
      if physical_equal(pair.0, t) {
        return pair.1
      }
    }
    let n = if t.name() != "" { t.name() } else { fallback }
    names.push((t, n))
    n
  }

  let inputs : Array[@proto.ValueInfoProto] = []
  for i, inp in graph.inputs() {
    let nm = name_of(inp, "input_\{i}")
    let dims = reverse_i32_to_i64(inp.ne())
    inputs.push(
      @proto.ValueInfoProto::tensor(nm, ggml_dtype_to_onnx(inp.dtype()), dims),
    )
  }

  let nodes : Array[@proto.NodeProto] = []
  let mut idx = 0
  for step in graph.nodes() {
    let srcs = step.src()
    let dst = step.dst()
    let out_name = name_of(dst, "v_\{idx}")
    idx = idx + 1
    let src_names = Array::makei(srcs.length(), fn(k) {
      name_of(srcs[k], "s_\{idx}_\{k}")
    })
    match step.op() {
      @graph.MulMat =>
        // ggml mul_mat(a[k, m], b[k, n]) -> [m, n] == Gemm(B_row, A_row, transB=1)
        nodes.push(
          @proto.NodeProto::new(
            op_type="Gemm",
            input=[src_names[1], src_names[0]],
            output=[out_name],
            attribute=[@proto.AttributeProto::int("transB", 1L)],
          ),
        )
      @graph.Add =>
        nodes.push(
          @proto.NodeProto::new(op_type="Add", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Sub =>
        nodes.push(
          @proto.NodeProto::new(op_type="Sub", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Mul =>
        nodes.push(
          @proto.NodeProto::new(op_type="Mul", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Div =>
        nodes.push(
          @proto.NodeProto::new(op_type="Div", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Relu =>
        nodes.push(
          @proto.NodeProto::new(op_type="Relu", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Exp =>
        nodes.push(
          @proto.NodeProto::new(op_type="Exp", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Log =>
        nodes.push(
          @proto.NodeProto::new(op_type="Log", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Tanh =>
        nodes.push(
          @proto.NodeProto::new(op_type="Tanh", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Neg =>
        nodes.push(
          @proto.NodeProto::new(op_type="Neg", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Sqrt =>
        nodes.push(
          @proto.NodeProto::new(op_type="Sqrt", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Silu =>
        nodes.push(
          @proto.NodeProto::new(op_type="Silu", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Gelu =>
        nodes.push(
          @proto.NodeProto::new(op_type="Gelu", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.SoftMax(_) =>
        nodes.push(
          @proto.NodeProto::new(
            op_type="Softmax",
            input=[src_names[0]],
            output=[out_name],
            attribute=[@proto.AttributeProto::int("axis", -1L)],
          ),
        )
      @graph.Transpose =>
        nodes.push(
          @proto.NodeProto::new(op_type="Transpose", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.Cpy | @graph.Cont =>
        nodes.push(
          @proto.NodeProto::new(op_type="Identity", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.ArgMax =>
        nodes.push(
          @proto.NodeProto::new(
            op_type="ArgMax",
            input=src_names,
            output=[out_name],
            attribute=[
              @proto.AttributeProto::int("axis", -1L),
              @proto.AttributeProto::int("keepdims", 0L),
            ],
          ),
        )
      @graph.GetRows =>
        nodes.push(
          @proto.NodeProto::new(
            op_type="Gather",
            input=src_names,
            output=[out_name],
            attribute=[@proto.AttributeProto::int("axis", 0L)],
          ),
        )
      @graph.Clamp(lo, hi) =>
        nodes.push(
          @proto.NodeProto::new(
            op_type="Clamp",
            input=src_names,
            output=[out_name],
            attribute=[
              @proto.AttributeProto::float("min", lo),
              @proto.AttributeProto::float("max", hi),
            ],
          ),
        )
      @graph.Where =>
        nodes.push(
          @proto.NodeProto::new(op_type="Where", input=src_names, output=[
            out_name,
          ]),
        )
      @graph.GroupNorm(groups, eps) =>
        nodes.push(
          @proto.NodeProto::new(
            op_type="GroupNormalization",
            input=src_names,
            output=[out_name],
            attribute=[
              @proto.AttributeProto::int("num_groups", groups.to_int64()),
              @proto.AttributeProto::float("epsilon", eps),
            ],
          ),
        )
      @graph.RmsNorm(eps) =>
        nodes.push(
          @proto.NodeProto::new(
            op_type="RmsNormalization",
            input=src_names,
            output=[out_name],
            attribute=[@proto.AttributeProto::float("epsilon", eps)],
          ),
        )
      @graph.Norm(eps) =>
        nodes.push(
          @proto.NodeProto::new(
            op_type="LayerNormalization",
            input=src_names,
            output=[out_name],
            attribute=[@proto.AttributeProto::float("epsilon", eps)],
          ),
        )
      other =>
        raise @proto.Refused(
          "from_ggml does not export moonggml op \"\{other.name()}\"",
        )
    }
  }

  let outputs : Array[@proto.ValueInfoProto] = []
  for i, out in graph.outputs() {
    let nm = name_of(out, "output_\{i}")
    let dims = reverse_i32_to_i64(out.ne())
    outputs.push(
      @proto.ValueInfoProto::tensor(nm, ggml_dtype_to_onnx(out.dtype()), dims),
    )
  }

  let gp : @proto.GraphProto = {
    ..@proto.GraphProto::empty(name~),
    node: nodes,
    input: inputs,
    output: outputs,
  }
  @proto.ModelProto::new(graph=gp, opset_version=opset)
}
