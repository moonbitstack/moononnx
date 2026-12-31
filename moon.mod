name = "moonbitstack/moononnx"

version = "0.3.0"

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
  "moonbitstack/moonglob@0.4.1",
  "moonbitstack/moonproto@0.5.1",
  "moonbitstack/moonggml@0.3.0",
  "moonbitstack/moonvar@0.6.0",
  "moonbitstack/moonknob@0.5.1",
  "moonbitstack/moonward@0.5.1",
  "moonbitstack/moonstl@0.8.1",
}
