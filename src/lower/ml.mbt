// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn lower_ml_op(
  node : @proto.NodeProto,
  srcs : Array[@tensor.Tensor],
  ctx : @graph.Ctx,
) -> @tensor.Tensor? raise @proto.Refused {
  let t : @tensor.Tensor = match node.op_type {
    "Scaler" => {
      let mut y = srcs[0]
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
    _ => return None
  }
  Some(t)
}
