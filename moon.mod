name = "moonbitstack/moononnx"

version = "0.0.1"

readme = "README.md"

repository = "https://github.com/moonbitstack/moononnx"

license = "Apache-2.0"

keywords = [
  "onnx",
  "protobuf",
  "ml",
  "ai",
  "graph",
  "inference",
  "ggml",
  "moonbit",
]

description = "Bidirectional ONNX ModelProto codec, Opset and shape verifier, and lossless lowering to/from moonggml graphs for MoonBit."

source = "src"

import {
  "moonbitstack/moonproto@0.2.2",
  "moonbitstack/moonggml@0.1.1",
  "moonbitstack/moonvar@0.3.3",
}
