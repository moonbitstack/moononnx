// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn lower_ctrl_op(
  node : @proto.NodeProto,
  srcs : Array[@tensor.Tensor],
  ctx : @graph.Ctx,
) -> @tensor.Tensor? raise @proto.Refused {
  let t : @tensor.Tensor = match node.op_type {
    "Identity" | "Dropout" => ctx.cpy(srcs[0]) catch { e => raise ggml_err(e) }
    _ => return None
  }
  Some(t)
}
