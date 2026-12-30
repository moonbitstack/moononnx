// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
pub using @proto {
  type DataType,
  type AttrType,
  type Dim,
  type TensorShapeProto,
  type TensorTypeProto,
  type MapTypeProto,
  type TypeProto,
  type ValueInfoProto,
  type TensorProto,
  type SparseTensorProto,
  type AttributeProto,
  type NodeProto,
  type GraphProto,
  type FunctionProto,
  type OpsetId,
  type StringPair,
  type ModelProto,
  type DecodeLimits,
  type LazyTensorSpan,
  type LazyModel,
  type ExternalData,
  trait ExternalResolver,
  type Refused,
  type Exceeded,
  type Broken,
  decode_model,
  encode_model,
  decode_model_source,
  read_lazy_tensor,
}

///|
pub using @verify {
  type ShapeInfo,
  type VerifyReport,
  type SymExpr,
  type SymShape,
  verify_model,
  infer_shapes,
  infer_symbolic_shapes,
  check_runtime_shapes,
}

///|
pub using @pass {
  type OptimizeConfig,
  type LiftStats,
  simplify,
  optimize_egglog,
  upgrade_opset,
}

///|
pub using @lower {trait OpLowerer, type LoweredGraph, to_ggml, from_ggml}

///|
pub using @quant {
  type CalibMethod,
  type QuantParams,
  type CalibrationCollector,
  type QuantConfig,
  compute_qdq_params,
  qdq_roundtrip_f32,
  quantize_dynamic,
  quantize_static,
}

///|
pub using @exec {
  trait ExecutionProvider,
  type GgmlProvider,
  type SubGraphPartition,
  type SessionConfig,
  type IoBinding,
  type InferenceSession,
  partition_graph,
}
