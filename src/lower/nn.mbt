// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn lower_nn_op(
  node : @proto.NodeProto,
  srcs : Array[@tensor.Tensor],
  ctx : @graph.Ctx,
) -> @tensor.Tensor? raise @proto.Refused {
  let t : @tensor.Tensor = match node.op_type {
    "MatMul" => {
      let bt = ctx.transpose(srcs[1]) catch { e => raise ggml_err(e) }
      ctx.mul_mat(bt, srcs[0]) catch {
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
    "RmsNormalization" | "RMSNormalization" => {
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
    "Attention" => {
      let scale = match node.attr("scale") {
        Some(at) => at.f
        None => {
          let d = srcs[0].dim(0)
          if d > 0 {
            1.0F / Float::from_double(d.to_double().sqrt())
          } else {
            1.0F
          }
        }
      }
      ctx.flash_attn(srcs[0], srcs[1], srcs[2], scale~) catch {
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
    _ => return None
  }
  Some(t)
}
