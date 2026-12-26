name = "moonbitstack/moononnx"

version = "0.1.7"

readme = "README.md"

repository = "https://github.com/moonbitstack/moononnx"

license = "Apache-2.0"

keywords = [
  "onnx",
  "protobuf",
  "onnx-simplifier",
  "shape-inference",
  "external-data",
  "quantization",
  "ml",
  "ai",
  "graph",
  "inference",
  "ggml",
]

description = "Bidirectional ONNX ModelProto codec, Opset and shape verifier, and lossless lowering to/from moonggml graphs for MoonBit."

source = "src"

import {
  "moonbitstack/moonglob@0.3.0",
  "moonbitstack/moonproto@0.4.4",
  "moonbitstack/moonggml@0.1.7",
  "moonbitstack/moonvar@0.5.0",
}
