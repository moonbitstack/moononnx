// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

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
      @graph.FlashAttn(scale, _) =>
        nodes.push(
          @proto.NodeProto::new(
            op_type="Attention",
            input=src_names,
            output=[out_name],
            attribute=[@proto.AttributeProto::float("scale", scale)],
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
