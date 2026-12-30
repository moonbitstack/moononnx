// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn lower_quant_op(
  node : @proto.NodeProto,
  srcs : Array[@tensor.Tensor],
  ctx : @graph.Ctx,
) -> @tensor.Tensor? raise @proto.Refused {
  let t : @tensor.Tensor = match node.op_type {
    "QuantizeLinear" => {
      let x = srcs[0]
      if srcs.length() >= 2 {
        let s = broadcast_bias_for(ctx, srcs[1], x.ne())
        let y = ctx.div(x, s) catch { e => raise ggml_err(e) }
        if srcs.length() >= 3 {
          let zp = broadcast_bias_for(ctx, srcs[2], y.ne())
          ctx.add(y, zp) catch {
            e => raise ggml_err(e)
          }
        } else {
          y
        }
      } else {
        ctx.cpy(x) catch {
          e => raise ggml_err(e)
        }
      }
    }
    "DequantizeLinear" => {
      let x = srcs[0]
      if srcs.length() >= 2 {
        let s = broadcast_bias_for(ctx, srcs[1], x.ne())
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
    "MatMulInteger" | "QLinearMatMul" => {
      let (a, b) = if node.op_type == "QLinearMatMul" && srcs.length() >= 4 {
        (srcs[0], srcs[3])
      } else {
        (srcs[0], srcs[1])
      }
      let bt = ctx.transpose(b) catch { e => raise ggml_err(e) }
      ctx.mul_mat(bt, a) catch {
        e => raise ggml_err(e)
      }
    }
    _ => return None
  }
  Some(t)
}
