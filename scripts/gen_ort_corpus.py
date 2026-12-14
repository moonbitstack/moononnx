# Copyright 2026 Leo Cheng
# SPDX-License-Identifier: Apache-2.0
"""Generate real ONNX models via onnx.helper + ONNX Runtime 1.20.1 reference outputs."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "lower" / "ort_corpus_test.mbt"


def run_ort(model, feeds):
    onnx.checker.check_model(model)
    raw = model.SerializeToString()
    sess = ort.InferenceSession(raw, providers=["CPUExecutionProvider"])
    outs = sess.run(None, feeds)
    return raw, outs[0]


def make_mlp_relu_softmax():
    x_val = np.array([[1.0, -0.5, 0.25, 2.0], [-1.0, 0.5, 1.5, -0.25]], dtype=np.float32)
    w_val = np.array(
        [[0.5, -0.2, 0.3], [0.1, 0.4, -0.5], [-0.3, 0.7, 0.2], [0.2, -0.1, 0.6]],
        dtype=np.float32,
    )
    b_val = np.array([0.1, -0.2, 0.05], dtype=np.float32)
    w_t = helper.make_tensor("w", TensorProto.FLOAT, [4, 3], w_val.flatten().tolist())
    b_t = helper.make_tensor("b", TensorProto.FLOAT, [3], b_val.flatten().tolist())
    g = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["mm"]),
            helper.make_node("Add", ["mm", "b"], ["add"]),
            helper.make_node("Relu", ["add"], ["act"]),
            helper.make_node("Softmax", ["act"], ["y"], axis=-1),
        ],
        "mlp_relu_softmax",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        initializer=[w_t, b_t],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])
    m.ir_version = 10
    raw, out = run_ort(m, {"x": x_val})
    return "mlp_relu_softmax", raw, x_val.flatten().tolist(), out.flatten().tolist(), [2, 4]


def make_gemm_bias_gelu():
    x_val = np.array([[0.5, 1.0, -0.5], [-1.0, 0.25, 0.75]], dtype=np.float32)
    w_val = np.array([[0.4, -0.3, 0.2], [0.1, 0.8, -0.5]], dtype=np.float32)  # [2, 3] with transB=1
    c_val = np.array([0.25, -0.1], dtype=np.float32)
    w_t = helper.make_tensor("w", TensorProto.FLOAT, [2, 3], w_val.flatten().tolist())
    c_t = helper.make_tensor("c", TensorProto.FLOAT, [2], c_val.flatten().tolist())
    g = helper.make_graph(
        [
            helper.make_node("Gemm", ["x", "w", "c"], ["gemm"], alpha=1.5, beta=0.5, transB=1),
            helper.make_node("Gelu", ["gemm"], ["y"], approximate="tanh"),
        ],
        "gemm_bias_gelu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        initializer=[w_t, c_t],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])
    m.ir_version = 10
    raw, out = run_ort(m, {"x": x_val})
    return "gemm_bias_gelu", raw, x_val.flatten().tolist(), out.flatten().tolist(), [2, 3]


def make_transpose_reduce_sum():
    x_val = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    axes_t = helper.make_tensor("axes", TensorProto.INT64, [1], [1])
    g = helper.make_graph(
        [
            helper.make_node("Transpose", ["x"], ["xt"], perm=[1, 0]),
            helper.make_node("ReduceSum", ["xt", "axes"], ["y"], keepdims=1),
        ],
        "transpose_reduce_sum",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 1])],
        initializer=[axes_t],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])
    m.ir_version = 10
    raw, out = run_ort(m, {"x": x_val})
    return "transpose_reduce_sum", raw, x_val.flatten().tolist(), out.flatten().tolist(), [2, 3]


def make_layernorm_tanh():
    x_val = np.array([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 2.0, 4.0]], dtype=np.float32)
    sc_val = np.array([1.0, 0.5, 1.5, 2.0], dtype=np.float32)
    bi_val = np.array([0.1, -0.1, 0.2, 0.0], dtype=np.float32)
    sc_t = helper.make_tensor("sc", TensorProto.FLOAT, [4], sc_val.tolist())
    bi_t = helper.make_tensor("bi", TensorProto.FLOAT, [4], bi_val.tolist())
    g = helper.make_graph(
        [
            helper.make_node("LayerNormalization", ["x", "sc", "bi"], ["ln"], axis=-1, epsilon=1e-5),
            helper.make_node("Tanh", ["ln"], ["y"]),
        ],
        "layernorm_tanh",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])],
        initializer=[sc_t, bi_t],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 21)])
    m.ir_version = 10
    raw, out = run_ort(m, {"x": x_val})
    return "layernorm_tanh", raw, x_val.flatten().tolist(), out.flatten().tolist(), [2, 4]


def fmt_bytes(raw: bytes) -> str:
    return "[" + ", ".join(f"b'\\x{b:02x}'" for b in raw) + "]"


def fmt_floats(vals) -> str:
    parts = []
    for v in vals:
        s = repr(float(v))
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        parts.append(s + "F")
    return "[" + ", ".join(parts) + "]"


def main():
    cases = [
        make_mlp_relu_softmax(),
        make_gemm_bias_gelu(),
        make_transpose_reduce_sum(),
        make_layernorm_tanh(),
    ]
    lines = [
        "// Copyright 2026 Leo Cheng",
        "// SPDX-License-Identifier: Apache-2.0",
        "// Generated by scripts/gen_ort_corpus.py against onnx 1.22.0 + onnxruntime 1.20.1.",
        "",
        "///|",
        "fn check_ort_case(",
        "  raw : Array[Byte],",
        "  x_dims : Array[Int32],",
        "  x_vals : Array[Float],",
        "  want : Array[Float],",
        ") -> Unit raise {",
        "  let model = @proto.decode_model(Bytes::from_array(raw)[:])",
        "  let rev_ne = Array::makei(x_dims.length(), fn(i) { x_dims[x_dims.length() - 1 - i] })",
        "  let x_t = @tensor.Tensor::from_f32(ne=rev_ne, data=x_vals, name=\"x\")",
        "  let inputs : Map[String, @tensor.Tensor] = Map([(\"x\", x_t)])",
        "  let lowered = @lower.to_ggml(model, runtime_inputs=inputs)",
        "  let backend : &@backend.Backend = @cpu.cpu",
        "  let sched = @sched.Sched::fresh(backends=[backend])",
        "  sched.compute(graph=lowered.graph)",
        "  let out_t = lowered.outputs[\"y\"]",
        "  let got = out_t.to_f32()",
        "  assert_eq(got.length(), want.length())",
        "  for i in 0..<want.length() {",
        "    assert_true((got[i] - want[i]).abs() < 1.0e-4F)",
        "  }",
        "}",
        "",
    ]
    for name, raw, x_vals, out_vals, x_dims in cases:
        lines.append("///|")
        lines.append(f'test "ONNX Runtime 1.20.1 parity: {name}" {{')
        lines.append(f"  let raw : Array[Byte] = {fmt_bytes(raw)}")
        lines.append(f"  let x_dims : Array[Int32] = {x_dims}")
        lines.append(f"  let x_vals : Array[Float] = {fmt_floats(x_vals)}")
        lines.append(f"  let want : Array[Float] = {fmt_floats(out_vals)}")
        lines.append("  check_ort_case(raw, x_dims, x_vals, want)")
        lines.append("}")
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(cases)} ORT cases)")


if __name__ == "__main__":
    main()
